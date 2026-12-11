"""Current 27-node PIC/FLIP velocity transfer on a real cracked material state."""

import sys

import numpy as np

from scripts.peel_pipeline.common import ROOT, read, save


def warp_kernel(data):
    import warp as wp

    @wp.kernel
    def transfer(
        index: wp.array2d(dtype=int),
        side: wp.array(dtype=int),
        weight: wp.array2d(dtype=float),
        grid: wp.array(dtype=wp.vec3),
        change: wp.array(dtype=wp.vec3),
        velocity: wp.array(dtype=wp.vec3),
        pic: float,
        output: wp.array(dtype=wp.vec3),
    ):
        i = wp.tid()
        vpic, delta = wp.vec3(), wp.vec3()
        for b in range(wp.static(27)):
            n = 3 * index[i, b] + side[i]
            w = weight[i, b]
            vpic += w * grid[n]
            delta += w * change[n]
        output[i] = (1.0 - pic) * (velocity[i] + delta) + pic * vpic

    wp.set_device("cuda:0")
    args = [
        wp.array(data[key], dtype=t)
        for key, t in (
            ("index", int),
            ("side", int),
            ("weight", float),
            ("gv", wp.vec3),
            ("gd", wp.vec3),
            ("v", wp.vec3),
        )
    ]
    out = wp.empty_like(args[-1])
    command = wp.launch(
        transfer, len(out), [*args, data["pic"], out], block_dim=256, record_cmd=True
    )
    return command.launch, wp.synchronize_device, out.numpy


def taichi_kernel(data):
    import taichi as ti

    sys.path.insert(0, str(ROOT / "src"))
    from mpm_cutting.taichi_solver import TaichiPeel, field, vec

    ti.init(
        arch=ti.cuda,
        enable_fallback=False,
        fast_math=False,
        default_fp=ti.f32,
        default_gpu_block_dim=256,
    )

    @ti.data_oriented
    class Transfer(TaichiPeel):
        def __init__(self):
            self.pic = data["pic"]
            self.index = field(data["index"], dtype=ti.i32)
            self.side = field(data["side"], dtype=ti.i32)
            self.weight = field(data["weight"])
            self.gv, self.gd, self.v = [field(data[k], 3) for k in ("gv", "gd", "v")]
            self.out = vec(len(data["v"]))

        @ti.kernel
        def apply(self):
            for i in self.out:
                self.out[i] = self.blended_velocity(i, self.v[i])

    op = Transfer()
    return op.apply, ti.sync, op.out.to_numpy


def check(backend, fixture, out, window):
    step = read(fixture / "manifest.json")["step"]
    case = fixture / "stroke-001/data"
    with (
        np.load(case / f"state-{step}.npz") as state,
        np.load(case / "initial.npz") as initial,
    ):
        data = {k: state[k] for k in ("index", "side", "v", "gv", "gd")}
        data.update(pic=float(initial["pic"]), weight=initial["weight"])
    # Independent reference, including the private grid indices at the incision.
    index = 3 * data["index"] + data["side"][:, None]
    weights = data["weight"].astype("f8")
    grid = np.einsum("ij,ijk->ik", weights, data["gv"][index])
    delta = np.einsum("ij,ijk->ik", weights, data["gd"][index])
    expected = (1 - data["pic"]) * (data["v"] + delta) + data["pic"] * grid
    launch, sync, result = (warp_kernel if backend == "warp" else taichi_kernel)(data)
    for _ in range(window.first - 1):
        launch()
    sync()
    window.begin()
    updates = window.last - window.first + 1
    for _ in range(updates):
        launch()
    sync()
    window.end()
    velocity = result()
    np.testing.assert_allclose(velocity, expected, rtol=1e-5, atol=1e-6)
    np.save(out / "velocity.npy", velocity)
    save(
        out / "metrics.json",
        dict(
            updates=updates,
            particles=len(velocity),
            max_reference_error_m_s=float(np.abs(velocity - expected).max()),
        ),
    )
