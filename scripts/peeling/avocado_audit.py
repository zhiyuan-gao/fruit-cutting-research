"""Replay the nominal avocado stroke and locate first local inversion at an exact substep."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from peeling_env.physics import SingleStroke
from peeling_env.fruit import stroke_depth
from reference_cut import Particles, Protocol


@wp.kernel
def first_inversion(
    p: Particles,
    r: Protocol,
    when: wp.array(dtype=int),
    position: wp.array(dtype=wp.vec3),
    deformation: wp.array(dtype=wp.mat33),
    contact: wp.array(dtype=wp.vec2),
    state: wp.array(dtype=wp.vec2i),
):
    i = wp.tid()
    if when[i] == 0 and wp.determinant(p.F[i]) <= 0.0:
        when[i] = r.step[0] + 1
        position[i] = p.x[i]
        deformation[i] = p.F[i]
        contact[i] = wp.vec2(
            wp.length(p.last_reaction[i]), wp.length(p.history.pair_j[i])
        )
        state[i] = wp.vec2i(p.side[i], p.history.piece[i])


def make_stroke(dt_us):
    return SingleStroke(
        "avocado",
        0,
        stroke_depth("avocado", "shallow"),
        18,
        requested_step=dt_us * 1e-6,
    )


def save_checkpoint(s, path):
    m = s.model
    np.savez(
        path,
        tick=s.tick,
        piece=s.pieces.piece,
        idx=m.p.index.numpy(),
        anchor=m.g.anchor.numpy(),
        broken=s.broken.numpy(),
        last_engaged=m.run.last_engaged.numpy(),
        **{k: getattr(m.p, k).numpy() for k in ("x", "v", "F", "side", "work")},
        **m.history.snapshot(s.tick),
    )


def run(dt_us, folder, resume=None, prefix=None):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        raise FileExistsError(folder)
    s = make_stroke(dt_us)
    m = s.model
    if resume is not None:
        from launch_response import restore

        if prefix is None:
            raise ValueError("A checkpoint replay needs the original trace prefix")
        with np.load(resume) as data:
            restore(s, dict(data))
    initial_tick = s.tick
    n = len(s.skin)
    arrays = [
        wp.zeros(n, dtype=dtype, device=m.device)
        for dtype in (int, wp.vec3, wp.mat33, wp.vec2, wp.vec2i)
    ]
    source = m.link_pass

    def record():
        source()
        wp.launch(first_inversion, n, [m.p, m.run, *arrays], device=m.device)

    m.link_pass = record
    with wp.ScopedCapture(device=m.device) as capture:
        for _ in range(8):
            m.substep()
    s.batch = capture.graph
    checkpoints = {
        round(t / s.dt)
        for t in np.r_[0.24, 0.45, 0.50, 0.52, np.arange(0.54, 0.824, 0.01)]
    }
    if dt_us == 1:
        checkpoints.clear()
    period = round(0.002 / s.dt)
    stops = np.unique(
        np.r_[np.arange(period, s.phases[-1], period), s.phases, sorted(checkpoints)]
    )
    begin = perf_counter()
    for stop in stops[stops > initial_tick]:
        start = s.tick
        s.advance(int(stop))
        js = m.log.min_j[start : s.tick].numpy()
        if not np.isfinite(js).all():
            raise ValueError(f"Nonfinite determinant through step {s.tick}")
        if js.min() <= 0:
            break
        if s.tick in checkpoints:
            save_checkpoint(s, folder / f"checkpoint-{s.tick}.npz")
        if s.tick % round(0.050 / s.dt) == 0:
            print(
                f"t={s.tick * s.dt:.3f} s, minimum J in window={js.min():.5f}",
                flush=True,
            )
    when, pos, F, imp, side = [a.numpy() for a in arrays]
    ticks = when[when > 0]
    end = s.tick
    logs = {
        k: getattr(m.log, k)[:end].numpy()
        for k in (
            "min_j",
            "crossings",
            "inside",
            "min_center_gap",
            "force_impulse",
            "moment_impulse",
            "tool_work",
        )
    }
    if resume is not None:
        with np.load(prefix) as old:
            for key, values in logs.items():
                values[:initial_tick] = old[key][:initial_tick]
    np.savez_compressed(folder / "trace.npz", **logs)
    first = int(ticks.min()) if len(ticks) else None
    if (logs["min_j"] <= 0).any():
        assert first == np.flatnonzero(logs["min_j"] <= 0)[0] + 1
    result = dict(
        dt_us=dt_us,
        stop_s=s.tick * s.dt,
        first_step=first,
        particles=n,
        min_J=float(logs["min_j"].min()),
        elapsed_wall_s=perf_counter() - begin,
        max_simultaneous_pair_count=int(m.history.h.max_count.numpy()[0]),
        buffer_slots=m.history.h.partner.shape[2],
        split_ticks=list(map(int, s.pieces.split_steps)),
        replay_from_tick=initial_tick,
    )
    if first:
        ids = np.flatnonzero(when == first)
        j = ids[np.argmin(np.linalg.det(F[ids]))]
        labels = side[j]
        result.update(
            particle=int(j),
            first_s=first * s.dt,
            skin=bool(s.skin[j]),
            rest_mm=(s.rest[j] * 1000).tolist(),
            position_mm=(pos[j] * 1000).tolist(),
            J=float(np.linalg.det(F[j])),
            F=F[j].tolist(),
            stretches=np.linalg.svd(F[j], compute_uv=False).tolist(),
            knife_impulse_Ns=float(imp[j, 0]),
            pair_impulse_Ns=float(imp[j, 1]),
            side=int(labels[0]),
            component=int(labels[1]),
            first_particle_count=len(ids),
            tip_mm=(s.origins[first] * 1000).tolist(),
        )
    else:
        result["scores"] = s.scores()
    (folder / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result), flush=True)
    s.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dt_us", type=float, choices=(1, 2))
    p.add_argument("folder", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--prefix", type=Path)
    args = p.parse_args()
    run(args.dt_us, args.folder, args.resume, args.prefix)
