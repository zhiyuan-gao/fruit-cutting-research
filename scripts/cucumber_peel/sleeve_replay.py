"""Reproduce the two archived sleeve workcell motions with the Isaac Sim 5.1 renderer."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
WORKCELL = ROOT / "demo/cucumber-peel/sleeve/workcell"
HAND = "/World/Robot/HandAndSleeve"
VISUAL = HAND + "/Visual"
FPS = 25


def demo(output, stroke):
    """Run Kit in the local container and encode its frames with the host FFmpeg."""
    if stroke not in (1, 2):
        raise ValueError("The published sleeve workcell contains strokes 1 and 2.")
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError(f"The output must be inside the Docker bind mount {ROOT}")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"stroke-{stroke:02d}"
    with tempfile.TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        subprocess.run(
            [ROOT / "python.sh", Path(__file__).resolve().relative_to(ROOT),
             str(stroke), staging.relative_to(ROOT)], cwd=ROOT, check=True,
        )
        report = json.loads((staging / "validation.json").read_text())
        video = staging / "demo.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-framerate", str(FPS), "-i", staging / "frames/%04d.jpg",
             "-frames:v", str(report["rendered_frames"]), "-c:v", "libx264", "-crf", "18",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", video], check=True,
        )
        count = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", video], text=True,
        )
        if int(count) != report["rendered_frames"]:
            raise RuntimeError(f"Incomplete preview video: {count.strip()} frames")
        # The overlay uses a relative sublayer path; staging and target are siblings.
        target.mkdir(exist_ok=True)
        for name in ("scene.usda", "demo.mp4", "validation.json"):
            (staging / name).replace(target / name)
    print(target / "demo.mp4", flush=True)


def capture(app, stroke, dest, version):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation
    from panda import Panda

    sys.path.insert(0, str(ROOT / "scripts/peeling"))
    from franka_camera import render

    source = WORKCELL / f"stroke-{stroke:02d}.usdc"
    placement = json.loads((WORKCELL / "placement.json").read_text())
    with np.load(WORKCELL / f"stroke-{stroke:02d}-reference.npz") as reference:
        clock = reference["time_s"]
        joints = reference["q_rad"]
        expected_edge = reference["world_from_working_edge"]
        mount = reference["hand_to_working_edge"]
        base = reference["base_world"]
    original = Usd.Stage.Open(str(source))
    for asset in original.GetRootLayer().GetExternalReferences():
        if not (source.parent / asset).is_file():
            raise FileNotFoundError(f"Missing workcell asset {asset}. Run the repository prepare command.")
    path = dest / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source, dest)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetTimeCodesPerSecond(original.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(original.GetFramesPerSecond())
    stage.SetStartTimeCode(original.GetStartTimeCode())
    stage.SetEndTimeCode(original.GetEndTimeCode())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))

    def frame(name, t):
        prim = stage.GetPrimAtPath(name)
        return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(t)).T

    visual = stage.GetPrimAtPath(VISUAL)
    tool_layer = (WORKCELL.parent / "panda-horizontal-blade.usdc").resolve()
    if not any(Path(spec.layer.realPath) == tool_layer for spec in visual.GetPrimStack()):
        raise ValueError("Expected the archived Panda sleeve reference on the hand")
    for name in ("Sleeve", "Tool/KnifeSocket", "ClosedHand"):
        if not stage.GetPrimAtPath(f"{VISUAL}/{name}"):
            raise ValueError(f"Missing tool component {name}")
    blade = UsdGeom.Mesh.Get(stage, VISUAL + "/Tool/KnifeOutline/Blade")
    length = float(np.ptp(np.asarray(blade.GetPointsAttr().Get())[:, 0]))
    np.testing.assert_allclose(length, 0.080, rtol=0, atol=1e-7)
    stand = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetPrimAtPath("/World/RobotStand")
    ).ComputeAlignedRange()
    np.testing.assert_allclose([stand.GetMin(), stand.GetMax()], placement["stand_bounds_world_m"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(base, placement["new_base_world"], atol=1e-7, rtol=0)
    # Reconstruct the physical working point from all seven joints at the original 500 Hz.
    panda = Panda(ROOT / "configs/cucumber-peel/reference.npz")
    panda.base = base
    link7_to_edge = panda.fixed["panda_link8"][1] @ panda.fixed["panda_hand"][1] @ mount
    fk = np.asarray([panda.forward(q)[-1] @ link7_to_edge for q in joints])
    np.testing.assert_allclose(fk, expected_edge, atol=2e-6, rtol=0)
    hand = UsdGeom.Xformable(stage.GetPrimAtPath(HAND))
    times = np.asarray(hand.GetTimeSamples())
    seconds = times / stage.GetTimeCodesPerSecond()
    indices = np.rint((seconds - clock[0]) / (clock[1] - clock[0])).astype(int)
    np.testing.assert_allclose(seconds, clock[indices], atol=1e-9, rtol=0)
    np.testing.assert_array_equal(indices[[0, -1]], [0, len(clock) - 1])
    camera = UsdGeom.Camera.Define(stage, "/World/SleeveDetailCamera")
    camera.CreateFocalLengthAttr(30.0)
    camera.CreateHorizontalApertureAttr(24.0)
    camera.CreateVerticalApertureAttr(15.6)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20.0))
    aim = camera.AddTransformOp()
    poses = []
    for t in times:
        edge = frame(VISUAL + "/PeelingEdgeFrame", t)
        np.testing.assert_allclose(frame("/World/Robot/panda_link0", t), base, atol=2e-7, rtol=0)
        np.testing.assert_allclose(frame(HAND, t) @ mount, edge, atol=2e-7, rtol=0)
        poses.append(edge)
        focus = Gf.Vec3d(*(edge[:3, 3] + [0.0, -0.014, 0.042]))
        eye = focus + Gf.Vec3d(0.17, 0.25, 0.145)
        view = Gf.Matrix4d().SetLookAt(eye, focus, Gf.Vec3d(0, 0, 1)).GetInverse()
        aim.Set(view, t)
        if t == times[0]:
            aim.Set(view)
        if not camera.GetCamera(t).frustum.Intersects(Gf.Vec3d(*edge[:3, 3])):
            raise ValueError(f"Working edge outside the detail camera at time code {t}")
    poses = np.asarray(poses)
    expected = expected_edge[indices]
    np.testing.assert_allclose(poses, expected, atol=2e-6, rtol=0)
    pos_error = np.linalg.norm(poses[:, :3, 3] - expected[:, :3, 3], axis=1)
    angle_error = (Rotation.from_matrix(expected[:, :3, :3]).inv()
                   * Rotation.from_matrix(poses[:, :3, :3])).magnitude()
    stage.GetRootLayer().Save()
    # Show the final authored pose too, even when it falls between video ticks.
    sample_times = np.arange(times[0], times[-1], stage.GetTimeCodesPerSecond() / FPS)
    sample_times = np.append(sample_times, times[-1])
    views = {"workcell": "/World/OverviewCamera", "tool": str(camera.GetPath())}
    count = render(path, False, app=app, views=views, times=sample_times)
    report = dict(
        isaac_sim=version, stroke=stroke, mode="archived kinematic replay",
        source=str(source.relative_to(ROOT)), checked_poses=len(times), checked_joint_states=len(joints),
        duration_s=float(seconds[-1] - seconds[0]), blade_length_mm=1000 * length,
        base_xyz_m=base[:3, 3].tolist(), stand_top_m=float(stand.GetMax()[2]),
        max_fk_edge_position_error_mm=float(1000 * np.linalg.norm(fk[:, :3, 3] - expected_edge[:, :3, 3], axis=1).max()),
        max_edge_position_error_mm=float(pos_error.max() * 1000),
        max_edge_orientation_error_deg=float(np.rad2deg(angle_error.max())),
        render_fps=FPS, rendered_frames=count,
    )
    (dest / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    stroke, dest = int(sys.argv[1]), Path(sys.argv[2]).resolve()
    sys.argv = sys.argv[:1]
    build = Path("/isaac-sim/VERSION").read_text().strip()
    if not build.startswith("5.1."):
        raise RuntimeError(f"This preview targets Isaac Sim 5.1, found {build}")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "renderer": "RayTracedLighting",
         "limit_cpu_threads": 8, "extra_args": ["--/app/extensions/registryEnabled=false"]},
        experience=str(Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"),
    )
    try:
        capture(app, stroke, dest, build)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close()
