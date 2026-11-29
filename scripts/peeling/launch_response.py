"""Replay short, same-state contact controls immediately after a cucumber piece split."""

import argparse
import json

import numpy as np
from scipy.spatial import cKDTree
import warp as wp

from audit_launch import prepare, OUT
from reference_cut import (
    Particles,
    Protocol,
    Tool,
    pose_center,
    pose_rotation,
    rigid_velocity,
    signed_query,
)


@wp.kernel
def contact_state(
    p: Particles,
    r: Protocol,
    tool: Tool,
    ids: wp.array(dtype=int),
    samples: wp.array(dtype=wp.vec4),
):
    k = wp.tid()
    i = ids[k]
    center = pose_center(r, 0)
    rot = pose_rotation(r, 0)
    x = p.x[i]
    relative = p.v[i] - rigid_velocity(r, x - center)
    local = wp.quat_rotate_inv(rot, x - center)
    q = signed_query(tool, r, local, 3.0 * p.radius + r.dt * wp.length(relative))
    value = wp.vec4(0.02, 0.0, 0.0, 0.0)
    if q.result:
        surface = wp.mesh_eval_position(tool.mesh, q.face, q.u, q.v)
        d = wp.length(local - surface)
        n = wp.normalize(local - surface) * q.sign
        if d < 1.0e-9:
            n = wp.mesh_eval_face_normal(tool.mesh, q.face)
        n = wp.quat_rotate(rot, n)
        vtool = rigid_velocity(r, wp.quat_rotate(rot, surface))
        value = wp.vec4(
            d * q.sign - p.radius, wp.dot(p.v[i] - vtool, n), n[1], wp.length(vtool)
        )
    samples[k] = value


@wp.kernel
def read_impulses(
    p: Particles,
    r: Protocol,
    ids: wp.array(dtype=int),
    first: int,
    velocity: wp.array2d(dtype=wp.vec3),
    knife: wp.array2d(dtype=wp.vec3),
    pairs: wp.array2d(dtype=wp.vec3),
):
    k = wp.tid()
    i = ids[k]
    t = r.step[0] - first
    velocity[t, k] = p.v[i]
    knife[t, k] = -p.last_reaction[i]
    pairs[t, k] = p.history.pair_j[i]


def restore(s, c):
    m = s.model
    for k in ("x", "v", "F", "work", "side"):
        getattr(m.p, k).assign(c[k])
    m.p.index.assign(c["idx"])
    m.g.anchor.assign(c["anchor"])
    m.run.last_engaged.assign(c["last_engaged"])
    s.broken.assign(c["broken"])
    s.pieces.piece = c["piece"].copy()
    m.history.h.piece.assign(c["piece"])
    s.tick = int(c["tick"])
    m.run.step.assign(np.array([s.tick], dtype="i4"))
    m.history.restore(c)
    if s.tick % 2:
        for key in ("pair_count", "partner", "pair_u", "pair_n"):
            arr = getattr(m.history.h, key)
            wp.copy(arr[1], arr[0])


def new_pieces(c):
    labels, old = c["piece"], c["old_piece"]
    pieces = []
    for parent in np.unique(old):
        child, counts = np.unique(labels[old == parent], return_counts=True)
        pieces.extend(child[child != child[counts.argmax()]].tolist())
    return pieces


def overlap_at_activation(c, ids, rest, spacing, dx, dt):
    x, v, side = c["x"], c["v"], c["side"]
    radius = spacing + 2 * dt * np.linalg.norm(v, axis=1).max()
    tree = cKDTree(x)
    gaps = []
    for i, neighbors in zip(ids, tree.query_ball_point(x[ids], radius)):
        j = np.asarray(neighbors)
        newly_enabled = (c["old_piece"][i] == c["old_piece"][j]) & (
            c["piece"][i] != c["piece"][j]
        )
        already_contact = (side[i] * side[j] == 2) | (
            np.linalg.norm(rest[j] - rest[i], axis=1) > 2 * dx
        )
        j = j[newly_enabled & ~already_contact]
        if not len(j):
            continue
        distance = np.linalg.norm(x[i] - x[j], axis=1)
        gaps.extend((spacing - distance[distance < spacing]).tolist())
    return dict(
        new_overlapping_pairs=len(gaps),
        max_new_overlap_um=float(max(gaps, default=0.0) * 1e6),
    )


def run_case(episode, c, variant, folder, steps, prefix=""):
    env = prepare(episode)
    s = env.stroke
    restore(s, c)
    m = s.model
    labels = c["piece"]
    pieces = new_pieces(c)
    ids = np.flatnonzero(np.isin(labels, pieces))
    ids_gpu = wp.array(ids.astype(np.int32), dtype=int, device=m.device)
    buffers = [
        wp.empty((steps, len(ids)), dtype=wp.vec3, device=m.device) for _ in range(3)
    ]
    # Only the contact IDs are rolled back; private grid indices, knife trajectory,
    # positions, deformation, and pre-existing friction histories are identical.
    if variant == "old_contact_ids":
        m.history.h.piece.assign(c["old_piece"])
    elif variant == "no_knife":
        m.run.material_contact = 0
        m.p.last_reaction.zero_()
    contact = wp.empty(len(ids), dtype=wp.vec4, device=m.device)
    wp.launch(
        contact_state, len(ids), [m.p, m.run, m.tool, ids_gpu, contact], device=m.device
    )
    geometry = contact.numpy()
    first_tick = s.tick
    source = m.link_pass

    def record():
        source()
        wp.launch(
            read_impulses,
            len(ids),
            [m.p, m.run, ids_gpu, first_tick, *buffers],
            device=m.device,
        )

    m.link_pass = record
    try:
        with wp.ScopedCapture(device=m.device) as cap:
            for _ in range(8):
                m.substep()
        s.batch = cap.graph
        s.advance(first_tick + steps)
        velocity, knife, pairs = [buf.numpy().astype(float) for buf in buffers]
        masses = m.p.properties.numpy()[ids, 0].astype(float)
        out = []
        for label in pieces:
            mask = labels[ids] == label
            group = ids[mask]
            mass = sum(masses[mask])
            v0 = np.average(c["v"][group].astype(float), axis=0, weights=masses[mask])
            v = np.average(velocity[:, mask], axis=1, weights=masses[mask])
            vpair = pairs[:, mask].sum(1).cumsum(0) / mass
            vknife = knife[:, mask].sum(1).cumsum(0) / mass
            dv = v - v0
            elapsed = np.arange(1, steps + 1) * s.dt
            other = dv - vpair - vknife - elapsed[:, None] * [0, -9.81, 0]
            tag = f"{prefix}{int(c['tick'])}-{label}-{variant}"
            np.savetxt(
                folder / (tag + ".csv"),
                np.c_[elapsed * 1e6, v, dv, vpair, vknife, other],
                delimiter=",",
                fmt="%.9g",
                comments="",
                header="us,"
                + ",".join(
                    f"{k}_{i}_m_s"
                    for k in (
                        "velocity",
                        "delta_v",
                        "pair_J_over_M",
                        "knife_J_over_M",
                        "remaining_delta_v",
                    )
                    for i in "xyz"
                ),
            )
            out.append(
                dict(
                    tag=tag,
                    variant=variant,
                    tick=int(c["tick"]),
                    time_ms=1000 * first_tick * s.dt,
                    particles=len(group),
                    particle_id=int(group[0]) if len(group) == 1 else None,
                    mass_kg=mass,
                    steps=steps,
                    max_knife_overlap_um=float(
                        max(0.0, -geometry[mask, 0].min()) * 1e6
                    ),
                    knife_overlapping_centers=int(
                        (geometry[mask, 0] < -m.p.radius).sum()
                    ),
                    knife_overlapping_radii=int((geometry[mask, 0] < 0).sum()),
                    max_contact_knife_speed_m_s=float(geometry[mask, 3].max()),
                    initial_v_m_s=v0.tolist(),
                    final_v_m_s=v[-1].tolist(),
                    peak_up_v_m_s=float(v[:, 1].max()),
                    peak_speed_m_s=float(np.linalg.norm(v, axis=1).max()),
                    group_dy_mm=float(
                        np.average(
                            m.p.x.numpy()[group, 1] - c["x"][group, 1],
                            weights=masses[mask],
                        )
                        * 1000
                    ),
                    dv_y_m_s=float(dv[-1, 1]),
                    pair_y_m_s=float(vpair[-1, 1]),
                    knife_y_m_s=float(vknife[-1, 1]),
                    remaining_y_m_s=float(other[-1, 1]),
                    first_dv_y_m_s=float(dv[0, 1]),
                    first_pair_y_m_s=float(vpair[0, 1]),
                    first_knife_y_m_s=float(vknife[0, 1]),
                    **overlap_at_activation(
                        c, group, s.rest, s.spacing, 1.7 * s.spacing, s.dt
                    ),
                )
            )
        return out
    finally:
        env.close()


def main(episode, control=None, extended=False):
    folder = OUT / str(episode)
    files = [
        folder / name for name in json.loads((folder / "checkpoints.json").read_text())
    ]
    if not files:
        raise RuntimeError("Capture the split checkpoints first")
    results = []
    for i, path in enumerate(files):
        with np.load(path) as archive:
            c = dict(archive)
        # Keep the diagnostic inside one topology epoch of the original replay.
        steps = (
            min(128, int(files[i + 1].stem.split("-")[1]) - int(c["tick"]))
            if i + 1 < len(files)
            else 128
        )
        if extended and i != (len(files) - 1 if episode == 2 else 0):
            continue
        if extended:
            steps = 2048
        variants = (
            ("standard",) if extended else ("standard", "old_contact_ids", "no_knife")
        )
        for variant in (control,) if control else variants:
            results.extend(
                run_case(
                    episode, c, variant, folder, steps, "long-" if extended else ""
                )
            )
    dest = folder / (
        ("long-" if extended else "")
        + (f"response-{control}.json" if control else "response.json")
    )
    dest.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for r in results:
        print(
            r["tag"],
            r["particles"],
            r["new_overlapping_pairs"],
            round(r["max_new_overlap_um"], 2),
            "vy",
            round(r["initial_v_m_s"][1], 3),
            "->",
            round(r["final_v_m_s"][1], 3),
            "dv pair/knife/rest",
            *[round(r[k], 4) for k in ("pair_y_m_s", "knife_y_m_s", "remaining_y_m_s")],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=int, choices=[2, 3])
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    main(args.episode, extended=args.extended)
