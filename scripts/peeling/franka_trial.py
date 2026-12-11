"""Camera placement and frames for recorded cutting scenes."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache/franka"
DT = 0.002
# MPM has +Y up, -Z feed. World has +Z up, +X feed, and the handle points toward the robot.
WORLD = R.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
ORIGIN = np.array([0.0, 0.0, 0.914])
HAND_TO_BLADE_R = R.from_euler("x", 180, degrees=True).inv() * WORLD
HAND_TO_BLADE_P = np.array([0.0, 0.0, 0.105]) - HAND_TO_BLADE_R.apply(
    [0.125, 0.0, 0.045]
)


def camera(stage, path, eye, target, up):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    mat = (
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up))
        .GetInverse()
    )
    cam.AddTransformOp().Set(mat)
    cam.CreateClippingRangeAttr((0.01, 20))
    cam.CreateFocalLengthAttr(22.0)
    return cam


RGBD_CAMERAS = {
    "fixed": "/World/FruitCamera",
    "wrist": "/World/Robot/panda_hand/WristRGBD",
}
RGBD_SIZE = (640, 416)


def policy_cameras(stage):
    fixed = camera(
        stage, RGBD_CAMERAS["fixed"], [0.13, 0.38, 1.12], [0.0, 0.0, 0.894], [0, 0, 1]
    )
    wrist = camera(
        stage,
        RGBD_CAMERAS["wrist"],
        [0.095, -0.055, -0.01],
        HAND_TO_BLADE_P,
        [0, 0, -1],
    )
    for sensor in (fixed, wrist):
        sensor.CreateVerticalApertureAttr(
            sensor.GetHorizontalApertureAttr().Get() * RGBD_SIZE[1] / RGBD_SIZE[0]
        )


def mount_visual(stage, path):
    from pxr import UsdGeom

    adapter = UsdGeom.Cube.Define(stage, path + "/KnifeAdapter")
    adapter.CreateSizeAttr(1.0)
    adapter.AddTranslateOp().Set((0, 0, 0.081))
    adapter.AddScaleOp().Set((0.032, 0.025, 0.052))
    adapter.CreateDisplayColorAttr([(0.11, 0.14, 0.16)])
