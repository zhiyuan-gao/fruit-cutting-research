"""Render presentation images or synchronized fixed/wrist RGB-D from an Isaac replay."""

import argparse

import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def render(path, rgbd):
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Usd, UsdGeom
    from franka_trial import RGBD_CAMERAS, RGBD_SIZE
    from peeling_env.fruit import DEFAULT_CONTROL_HZ

    source = Usd.Stage.Open(str(path))
    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(path)):
        raise RuntimeError(path)
    for _ in range(3):
        app.update()
    live = ctx.get_stage()
    live.SetEditTarget(live.GetSessionLayer())
    close = "/World/PeelCloseCamera"
    paths = (
        RGBD_CAMERAS
        if rgbd
        else {
            "overview": "/World/WorkCamera",
            "fruit": close if source.GetPrimAtPath(close) else RGBD_CAMERAS["fixed"],
        }
    )
    width, height = RGBD_SIZE
    readers = {}
    output = {}
    for name, prim_path in paths.items():
        cam = UsdGeom.Camera.Get(source, prim_path)
        if not cam:
            raise ValueError(
                f"Missing {prim_path}. Rebuild the stage with franka_replay.py."
            )
        product = rep.create.render_product(prim_path, RGBD_SIZE)
        for kind in ["rgb", "distance_to_image_plane"] if rgbd else ["rgb"]:
            reader = rep.AnnotatorRegistry.get_annotator(kind)
            reader.attach([product])
            readers[name, kind] = reader
        if rgbd:
            focal = cam.GetFocalLengthAttr().Get()
            fx = width * focal / cam.GetHorizontalApertureAttr().Get()
            fy = height * focal / cam.GetVerticalApertureAttr().Get()
            output[name + "_K"] = np.array(
                [[fx, 0, (width - 1) / 2], [0, fy, (height - 1) / 2], [0, 0, 1]]
            )
            for key in ("rgb", "depth_m", "world_from_optical"):
                output[name + "_" + key] = []

    props = []
    for prim in source.Traverse():
        for a in prim.GetAttributes():
            if a.GetNumTimeSamples() > 1:
                props.append((a, live.GetAttributeAtPath(a.GetPath())))
    times = source.GetAttributeAtPath(
        "/World/Robot/panda_hand.xformOp:translate"
    ).GetTimeSamples()
    if rgbd:
        rate = source.GetTimeCodesPerSecond()
        clock = (np.array(times) - times[0]) * DEFAULT_CONTROL_HZ / rate
        times = np.asarray(times)[np.isclose(clock, np.rint(clock), rtol=0, atol=1e-7)]
        output["time_s"] = times / rate
    else:
        dest = path.parent / "frames"
        dest.mkdir(exist_ok=True)
    for k, t in enumerate(times):
        for a, b in props:
            b.Set(a.Get(t))
        for _ in range(4 if k == 0 else 1):
            rep.orchestrator.step(rt_subframes=3, delta_time=0.0)
        # A newly loaded scene may have render products before their first RGB
        # buffers are ready. Keep both cameras on the same recorded pose.
        for attempt in range(48):
            captures = {name: np.asarray(readers[name, "rgb"].get_data()) for name in paths}
            if all(img.ndim == 3 and img.shape[:2] == (height, width) and img.shape[2] >= 3
                   and np.ptp(img[:, :, :3]) > 10 for img in captures.values()):
                break
            app.update()
            rep.orchestrator.step(rt_subframes=3, delta_time=0.0)
        else:
            raise RuntimeError(f"No valid synchronized RGB buffers at {t}: "
                               f"{ {name: img.shape for name, img in captures.items()} }")
        images = []
        for name, prim_path in paths.items():
            color = captures[name][:, :, :3]
            if color.shape != (height, width, 3) or np.ptp(color) <= 10:
                raise ValueError(f"Invalid {name} RGB capture")
            images.append(color)
            if rgbd:
                depth = np.asarray(
                    readers[name, "distance_to_image_plane"].get_data()
                ).reshape(height, width)
                valid = np.isfinite(depth) & (depth > 0)
                if not valid.any():
                    raise ValueError(f"No valid {name} depth at {t}")
                # USD camera looks down -Z, Y up. Optical coordinates use Z forward, Y down.
                xf = UsdGeom.Xformable(
                    source.GetPrimAtPath(prim_path)
                ).ComputeLocalToWorldTransform(t)
                output[name + "_world_from_optical"].append(
                    np.asarray(xf).T @ np.diag([1, -1, -1, 1])
                )
                output[name + "_rgb"].append(color.copy())
                output[name + "_depth_m"].append(
                    np.where(valid, depth, 0).astype(np.float32)
                )
        if not rgbd:
            Image.fromarray(np.concatenate(images, axis=1)).save(
                dest / f"{k:04d}.jpg", quality=92
            )
    if rgbd:
        tmp = path.parent / "rgbd.tmp.npz"
        np.savez_compressed(tmp, **output)
        tmp.replace(path.parent / "rgbd.npz")
    print("Captured", len(times), path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument(
        "--rgbd",
        action="store_true",
        help="Save fixed and wrist RGB-D at the policy clock",
    )
    args = parser.parse_args()
    path = args.replay.resolve()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "renderer": "RayTracedLighting",
            "limit_cpu_threads": 8,
            "extra_args": ["--/app/extensions/registryEnabled=false"],
        },
        experience=str(Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"),
    )
    try:
        render(path, args.rgbd)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
