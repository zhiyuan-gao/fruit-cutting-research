"""One isolated benchmark child. The parent releases warmed workers together."""

import argparse
import shutil
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .inputs import link_case
from scripts.peel_pipeline.common import ROOT, read, save


class Window:
    def __init__(self, path, first, last):
        self.path, self.first, self.last = path, first, last

    def begin(self):
        (self.path / "ready").touch()
        while not (self.path.parent / "go").exists():
            time.sleep(0.02)
        self.start = time.monotonic()

    def end(self):
        save(self.path / "window.json", dict(start=self.start, end=time.monotonic()))


def replay(backend, fixture, out, warmup, steps):
    sys.path[:0] = [str(fixture), str(fixture / "src")]
    with np.load(fixture / "stroke.npz") as data:
        poses, phases, rest, edges = (
            data[key] for key in ("trace", "phase", "rest", "edges")
        )
    rotations = Rotation.from_quat(poses[:, 4:8])
    stop = len(poses) - 1 if steps is None else warmup + steps
    if not warmup < stop < len(poses):
        raise ValueError(f"Replay has {len(poses) - 1} intervals")
    cfg = read(fixture / "plan-config.json")
    if backend == "warp":
        import warp as wp
        from peeling_env.franka_contact import CucumberContact

        wp.set_device("cuda:0")
        sim = CucumberContact(
            cfg["step_s"],
            stop,
            poses[0, 1:4],
            rotations[0],
            front_extent=cfg["front_extent_m"],
            back_extent=cfg["back_extent_m"],
            blade_station_m=cfg["blade_station_mm"] * 0.001,
            spacing=0.002,
            requested_step=4e-6,
            grouped_transfer=True,
            direct_neighbors=True,
        )
        np.testing.assert_array_equal(edges, sim.pieces.graph.edges)
        with np.load(fixture / "initial.npz") as ref:
            p = sim.model.p
            for key, arr in (
                ("index", p.index),
                ("weight", p.weight),
                ("gradient", p.gradient),
                ("prop", p.properties),
            ):
                np.testing.assert_array_equal(arr.numpy(), ref[key])
            if not np.isclose(sim.dt, float(ref["dt"]), rtol=1e-6, atol=0):
                raise ValueError("Material clock differs")
        get_x, cuts, sync = sim.model.p.x.numpy, sim.broken.numpy, wp.synchronize_device
    else:
        from taichi_solver import TaichiPeel

        sim = TaichiPeel(fixture, fixture, stop)
        get_x, cuts, sync = sim.positions, sim.cuts, sim.sync
    np.testing.assert_array_equal(get_x(), rest.astype("f4"))
    window = Window(out, warmup + 1, stop)
    forces, min_j = [], float("inf")
    for i in range(1, stop + 1):
        if i == window.first:
            sync()
            window.begin()
        wrench, jac = sim.advance(
            poses[i - 1, 1:4],
            rotations[i - 1],
            poses[i, 1:4],
            rotations[i],
            phases[i] in ("entry", "peel", "exit", "score"),
        )
        forces.append(wrench)
        min_j = min(min_j, float(jac))
    sync()
    window.end()
    positions, broken = get_x(), cuts() > 0
    if min_j <= 0 or not np.isfinite(positions).all() or not np.isfinite(forces).all():
        raise ValueError("Nonphysical replay")
    np.savez_compressed(
        out / "physics.npz", position=positions, broken=broken, wrench=forces
    )
    save(
        out / "metrics.json",
        dict(
            particles=len(rest),
            min_J=min_j,
            broken_bonds=int(broken.sum()),
            intervals=stop - warmup,
            simulated_s=(stop - warmup) * cfg["step_s"],
            force_peak_N=float(np.linalg.norm(np.asarray(forces)[:, :3], axis=1).max()),
        ),
    )


def load(backend, fixture, out, warmup, steps):
    sys.path[:0] = [str(ROOT / "scripts/cucumber_peel"), str(ROOT / "src")]
    from simulate import run

    start = read(fixture / "manifest.json")["step"]
    parent, case = fixture / "stroke-001/data", out / "stroke-001/data"
    link_case(parent, case)
    cfg = read(case / "config.json")
    stop = start + warmup + steps
    window = Window(out, start + warmup + 1, stop)
    run(case, parent, start, 1, stop, benchmark_window=window, mpm_backend=backend)
    result = read(case / "result.json")
    if result["mpm_backend"] != backend:
        raise ValueError("Material solver differs from the requested backend")
    if result["status"] != "checkpoint" or result["completed_intervals"] != stop:
        raise ValueError(f"Did not complete the measurement: {result}")
    with np.load(case / "joint-torques.npz") as z:
        for key in ("commanded_Nm", "applied_Nm", "measured_projected_Nm"):
            if (
                z[key].shape != (stop, 4, 7)
                or not np.isfinite(z[key][window.first - 1 :]).all()
            ):
                raise ValueError(f"Invalid torque data: {key}")
    with np.load(case / "controls.npz") as controls:
        wrench = controls["wrenches"][window.first - 1 : stop]
    force = np.linalg.norm(wrench[:, :3], axis=1)
    if not np.isfinite(wrench).all() or force.max() <= 0:
        raise ValueError("Invalid tool reaction during loaded measurement")
    with np.load(case / "rollout.npz") as rollout:
        min_j = float(rollout["trace"][window.first - 1 : stop, -1].min())
    with np.load(case / f"state-{stop}.npz") as state:
        position = state["x"]
        if not np.isfinite(position).all() or not (np.isfinite(min_j) and min_j > 0):
            raise ValueError("Invalid particle positions or volume during measurement")
        np.savez_compressed(
            out / "physics.npz",
            position=position,
            broken=state["broken"] > 0,
            wrench=wrench,
        )
    save(
        out / "metrics.json",
        dict(
            mpm_backend=backend,
            intervals=steps,
            simulated_s=steps * cfg["control_s"],
            particles=result["particles"],
            min_J=min_j,
            substeps=steps * cfg["substeps_per_interval"],
            force_peak_N=float(force.max()),
        ),
    )
    # These are disposable benchmark outputs. Keep the physics result and PhysX log.
    (case / "result.json").replace(out / "result.json")
    (case / "physx.log").replace(out / "physx.log")
    shutil.rmtree(case.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "backend",
        choices=(
            "warp",
            "taichi",
            "warp-full",
            "taichi-full",
            "warp-coupled",
            "taichi-coupled",
            "warp-transfer",
            "taichi-transfer",
        ),
    )
    p.add_argument("fixture", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("warmup", type=int)
    p.add_argument("--steps", type=int)
    args = p.parse_args()
    if args.backend.endswith("-transfer"):
        from .transfer import check

        check(
            args.backend.split("-")[0],
            args.fixture,
            args.out,
            Window(args.out, args.warmup + 1, args.warmup + args.steps),
        )
    elif args.backend.endswith("-full"):
        from .full import full_stroke

        full_stroke(
            args.backend.removesuffix("-full"),
            args.fixture,
            args.out,
            Window(args.out, 0, 0),
        )
    elif args.backend.endswith("-coupled"):
        load(
            args.backend.removesuffix("-coupled"),
            args.fixture,
            args.out,
            args.warmup,
            args.steps,
        )
    else:
        replay(args.backend, args.fixture, args.out, args.warmup, args.steps)
