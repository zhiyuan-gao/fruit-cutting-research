"""Trace the archived flying cucumber particle from approach through release in fresh runs."""

import argparse

import numpy as np
import warp as wp

from audit_launch import OUT, prepare
from launch_response import read_impulses


def trace(repeat):
    env = prepare(3)
    s = env.stroke
    model = s.model
    duration = 15000
    particle = 33278
    ids = wp.array([particle], dtype=int, device=model.device)
    buffers = [
        wp.empty((duration, 1), dtype=wp.vec3, device=model.device) for _ in range(3)
    ]
    source = model.link_pass

    def record():
        source()
        wp.launch(
            read_impulses,
            1,
            [model.p, model.run, ids, 0, *buffers],
            device=model.device,
        )

    model.link_pass = record
    events = []
    refresh = s.pieces.refresh

    def topology(tick):
        old = s.pieces.piece
        refresh(tick)
        labels = s.pieces.piece
        if old is not labels:
            events.append((tick, np.count_nonzero(labels == labels[particle])))

    s.pieces.refresh = topology
    try:
        with wp.ScopedCapture(device=model.device) as cap:
            for _ in range(8):
                model.substep()
        s.batch = cap.graph
        for end in env.ends:
            s.advance(min(int(end), duration))
            if s.tick == duration:
                break
        v, jk, jp = [buf.numpy()[:, 0].copy() for buf in buffers]
        dest = OUT / "3" / f"chip-repeat-{repeat}.npz"
        np.savez_compressed(
            dest,
            v=v,
            knife_j=jk,
            pair_j=jp,
            dt=s.dt,
            events=events,
            mass=float(model.p.properties.numpy()[particle, 0]),
            end_dy_m=float(model.p.x.numpy()[particle, 1] - s.rest[particle, 1]),
        )
        print(
            repeat,
            events,
            "peak speed",
            np.linalg.norm(v, axis=1).max(),
            "final vy",
            v[-1, 1],
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repeats", type=int)
    for i in range(1, p.parse_args().repeats + 1):
        trace(i)
