"""Counterfactual short replays from one common pre-inversion state."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
import warp as wp

from avocado_audit import make_stroke
from launch_response import restore


def run(source, output):
    original = json.loads((source / "summary.json").read_text())
    dt = original["dt_us"] * 1e-6
    first = original["first_step"]
    if first is None:
        raise ValueError("Expected an inverted reference replay")
    cp = sorted(
        (int(p.stem.split("-")[-1]), p) for p in source.glob("checkpoint-*.npz")
    )
    tick, path = max(entry for entry in cp if entry[0] <= first - round(0.005 / dt))
    with np.load(path) as archive:
        c = dict(archive)
    end = min(round(0.824 / dt), first + round(0.010 / dt))
    pid = original["particle"]
    s = make_stroke(original["dt_us"])
    m = s.model
    tool = trimesh.Trimesh(s.tool_mesh[0], s.tool_mesh[1], process=False)
    near = cKDTree(s.rest).query_ball_point(s.rest[pid], 3 * s.numerics["grid_m"])
    node_ids = np.unique(c["idx"][pid])
    share = np.flatnonzero(np.isin(c["idx"], node_ids).any(axis=1))
    branches = []
    output.mkdir(parents=True, exist_ok=True)
    refresh = s.pieces.refresh
    for name in (
        "standard",
        "repeat",
        "fixed_grid_assignment",
        "no_knife_force",
        "no_gravity",
        "hold_tool",
    ):
        restore(s, c)
        s.pieces.refresh = (
            (lambda t: None) if name == "fixed_grid_assignment" else refresh
        )
        s.pieces.split_steps.clear()
        m.run.material_contact = int(name != "no_knife_force")
        m.run.gravity = wp.vec3(0, 0 if name == "no_gravity" else -9.81, 0)
        m.p.last_reaction.zero_()
        if name == "hold_tool":
            p = s.origins[tick]
            q = s.quats[tick]
            count = end - tick + 1
            m.run.origins[tick : end + 1].assign(np.tile(p, (count, 1)))
            m.run.rotations[tick : end + 1].assign(np.tile(q, (count, 1)))
            m.run.omega[tick:end].zero_()
            action = m.run.action[tick:end].numpy()
            action[:, 1] = 0.0
            m.run.action[tick:end].assign(action)
        for k in (
            "force_impulse",
            "moment_impulse",
            "inside",
            "crossings",
            "tool_work",
        ):
            getattr(m.log, k)[tick:end].zero_()
        m.log.min_j[tick:end].fill_(10.0)
        with wp.ScopedCapture(device=m.device) as cap:
            for _ in range(8):
                m.substep()
        s.batch = cap.graph
        samples = []
        stops = np.unique(
            np.r_[
                tick,
                np.arange(tick + round(0.001 / dt), end, round(0.001 / dt)),
                first,
                end,
            ]
        )
        for t in stops:
            if t > s.tick:
                s.advance(t)
            x = m.p.x[pid : pid + 1].numpy()[0]
            f = m.p.F[pid : pid + 1].numpy()[0].astype(float)
            ti = tick if name == "hold_tool" else t
            local = Rotation.from_quat(s.quats[ti]).inv().apply(x - s.origins[ti])
            sdf = -tool.nearest.signed_distance(local[None])[0]
            knife = m.p.last_reaction.numpy() if t > tick else None
            pairs = m.history.h.pair_j.numpy() if t > tick else None
            samples.append(
                dict(
                    t_s=t * dt,
                    pos_mm=(x * 1000).tolist(),
                    J=np.linalg.det(f),
                    sigma=np.linalg.svd(f, compute_uv=False).tolist(),
                    center_knife_gap_mm=sdf * 1000,
                    shares_stencil_knife_contacts=int(
                        np.linalg.norm(knife[share], axis=1).astype(bool).sum()
                    )
                    if knife is not None
                    else None,
                    shares_stencil_pair_impulses=int(
                        np.linalg.norm(pairs[share], axis=1).astype(bool).sum()
                    )
                    if pairs is not None
                    else None,
                )
            )
        j = m.log.min_j[tick:end].numpy()
        invalid = np.flatnonzero((j <= 0) | ~np.isfinite(j))
        result = dict(
            name=name,
            split_ticks=list(map(int, s.pieces.split_steps)),
            end_component_count=int(
                s.graph.components(s.graph.edges[s.broken.numpy() == 0])[0]
            ),
            start_s=tick * dt,
            end_s=end * dt,
            first_bad_s=float((tick + invalid[0] + 1) * dt) if len(invalid) else None,
            min_global_J=float(j.min()),
            first_reference_time_global_J=float(j[first - tick - 1]),
            first_reference_time_particle_J=next(
                a["J"] for a in samples if a["t_s"] == first * dt
            ),
            net_knife_impulse_Ns=m.log.force_impulse[tick:end]
            .numpy()
            .sum(0, dtype=float)
            .tolist(),
            history=samples,
        )
        branches.append(result)
        print(
            name,
            result["first_bad_s"],
            result["first_reference_time_global_J"],
            flush=True,
        )
    prehistory = []
    for t, p in cp:
        with np.load(p) as ck:
            f = ck["F"][pid].astype(float)
            x = ck["x"][pid]
            inds = ck["idx"][pid]
            local = Rotation.from_quat(s.quats[t]).inv().apply(x - s.origins[t])
            depth = -tool.nearest.signed_distance(local[None])[0]
            prehistory.append(
                dict(
                    t_s=t * dt,
                    J=float(np.linalg.det(f)),
                    sigma=np.linalg.svd(f, compute_uv=False).tolist(),
                    center_knife_gap_mm=float(depth * 1000),
                    anchored_nodes=int(ck["anchor"][inds].sum()),
                    side=int(ck["side"][pid]),
                    broken_incident=int(
                        np.count_nonzero(
                            ck["broken"][np.any(s.graph.edges == pid, axis=1)]
                        )
                    ),
                )
            )
    result = dict(
        reference_particle=pid,
        checkpoint=path.name,
        neighborhood_within_3dx=len(near),
        shared_stencil_points=len(share),
        point_from_top_mm=float(
            (s.height(s.rest[pid, [0, 2]][None])[0] - s.rest[pid, 1]) * 1000
        ),
        rest_y_above_bottom_mm=float((s.rest[pid, 1] - s.rest[:, 1].min()) * 1000),
        prehistory=prehistory,
        controls=branches,
    )
    (output / "controls.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.source, a.output)
