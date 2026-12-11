"""Render presentation images or synchronized fixed/wrist RGB-D from an Isaac replay."""

import argparse
from datetime import datetime, timezone
import json
from importlib.metadata import version

import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def render(path, rgbd, pause_request=None, *, app, views=None, times=None, release=False):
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
    paths = views or (
        RGBD_CAMERAS
        if rgbd
        else {
            "overview": "/World/WorkCamera",
            "fruit": close if source.GetPrimAtPath(close) else RGBD_CAMERAS["fixed"],
        }
    )
    official = "/World/Robot/panda_hand/WristD435/OfficialD435/RGB"
    if rgbd and views is None and source.GetPrimAtPath(official):
        paths = {"fixed": "/World/WorkCamera", "wrist": official}
    sizes = {name: ((640, 360) if prim == official else RGBD_SIZE) for name, prim in paths.items()}
    readers = {}
    products = {}
    output = {}
    for name, prim_path in paths.items():
        cam = UsdGeom.Camera.Get(source, prim_path)
        if not cam:
            raise ValueError(
                f"Missing {prim_path}. Rebuild the stage with franka_replay.py."
            )
        width, height = sizes[name]
        product = rep.create.render_product(prim_path, (width, height))
        products[name] = product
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
            output[name + "_prim_path"] = np.asarray(prim_path)
            for key in ("rgb", "depth_m", "world_from_optical"):
                output[name + "_" + key] = []

    props = []
    for prim in source.Traverse():
        for a in prim.GetAttributes():
            if a.GetNumTimeSamples() > 1:
                props.append((a, live.GetAttributeAtPath(a.GetPath())))
    if times is None:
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
        deadline = os.environ.get("PEEL_DEADLINE")
        if (pause_request and pause_request.exists()) or (deadline and datetime.now(timezone.utc) >= datetime.fromisoformat(deadline)):
            if rgbd and k:
                output["time_s"] = times[:k] / rate
                np.savez_compressed(path.parent / "rgbd-partial.npz", **output)
            raise InterruptedError("Collection pause requested")
        for a, b in props:
            b.Set(a.Get(t))
        for _ in range(4 if k == 0 else 1):
            rep.orchestrator.step(rt_subframes=3, delta_time=0.0)
        # A newly loaded scene may have render products before their first RGB
        # buffers are ready. Keep both cameras on the same recorded pose.
        for attempt in range(48):
            captures = {name: np.asarray(readers[name, "rgb"].get_data()) for name in paths}
            if all(img.ndim == 3 and img.shape[:2] == sizes[name][::-1] and img.shape[2] >= 3
                   and np.ptp(img[:, :, :3]) > 10 for name, img in captures.items()):
                break
            app.update()
            rep.orchestrator.step(rt_subframes=3, delta_time=0.0)
        else:
            raise RuntimeError(f"No valid synchronized RGB buffers at {t}: "
                               f"{ {name: img.shape for name, img in captures.items()} }")
        images = []
        for name, prim_path in paths.items():
            width, height = sizes[name]
            color = captures[name][:, :, :3]
            if color.shape != (height, width, 3) or np.ptp(color) <= 10:
                raise ValueError(f"Invalid {name} RGB capture")
            images.append(color)
            if rgbd:
                # USD camera looks down -Z, Y up. Optical coordinates use Z forward, Y down.
                xf = UsdGeom.Xformable(
                    source.GetPrimAtPath(prim_path)
                ).ComputeLocalToWorldTransform(t)
                output[name + "_world_from_optical"].append(
                    np.asarray(xf).T @ np.diag([1, -1, -1, 1])
                )
                output[name + "_rgb"].append(color.copy())
                depth = np.asarray(
                    readers[name, "distance_to_image_plane"].get_data()
                ).reshape(height, width)
                valid = np.isfinite(depth) & (depth > 0)
                if not valid.any():
                    raise ValueError(f"No valid {name} depth at {t}")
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
    if release:
        for (name, _), reader in readers.items():
            reader.detach([products[name]])
        for product in products.values():
            product.destroy()
        ctx.close_stage()
    return len(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument(
        "--rgbd",
        action="store_true",
        help="Save fixed and wrist RGB-D at the policy clock",
    )
    parser.add_argument("--renderer-record", type=Path, help="Record the Isaac build and frame count")
    parser.add_argument("--pause-request", type=Path)
    args = parser.parse_args()
    path = args.replay.resolve()
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            **({"active_gpu": int(os.environ["PEEL_KIT_GPU"])} if "PEEL_KIT_GPU" in os.environ else {}),
            "renderer": "RayTracedLighting",
            "limit_cpu_threads": 8,
            "extra_args": ["--/app/extensions/registryEnabled=false"],
        },
        experience=str(Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"),
    )
    try:
        count = render(path, args.rgbd, args.pause_request, app=app)
        if args.renderer_record:
            build = Path("/isaac-sim/VERSION")
            actual = build.read_text().strip() if build.is_file() else version("isaacsim")
            args.renderer_record.write_text(json.dumps({"isaac_sim": actual, "frames": count}, indent=2) + "\n")
    except InterruptedError:
        os._exit(75)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
