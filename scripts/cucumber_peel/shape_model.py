"""Build the straight, tapered model from the pinned public cucumber USDZ."""

import hashlib
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from pxr import Usd, UsdGeom, Vt, Gf
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from peeling_env.fruit import PATCHES

PHOTO = "https://nachhaltigkeit.rewe.de/verpackungen/verpackungsfrei-einkaufen"
# Widths in the 640 px REWE photograph, rotated 45 degrees clockwise. The
# upper cucumber's green outline spans columns 128-780 in the expanded image.
# Each width is the span across the green outline at a fraction of axial length.
FRACTIONS = np.array([0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98])
PHOTO_WIDTH = np.array([90, 83, 67, 58, 51, 40, 29])
PHOTO_MIDDLE = 97


def set_points(mesh, points):
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, np.float32)))
    mesh.CreateExtentAttr().Set([Gf.Vec3f(*map(float, p)) for p in [points.min(0), points.max(0)]])


def deform_normals(morph, points, normals):
    jacobian = morph.derivative(points)
    result = np.linalg.solve(jacobian.transpose(0, 2, 1), np.asarray(normals)[..., None])[..., 0]
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1.0e-12)


class Straighten:
    def __init__(self, y, centres, keep):
        self.keep = keep
        self.spline = CubicSpline(y, gaussian_filter1d(centres, 1.8, axis=0, mode="nearest"))
        self.bounds = (y[0], y[-1])
        self.anchor = PATCHES["cucumber"][0][1]

    def __call__(self, points):
        pts = points.copy()
        y = np.clip(pts[:, 1], *self.bounds)
        pts[:, [0, 2]] += (1 - self.keep) * (self.spline(self.anchor) - self.spline(y))
        return pts

    def derivative(self, points):
        y = points[:, 1]
        slopes = (self.keep - 1) * self.spline(np.clip(y, *self.bounds), 1)
        slopes[(y < self.bounds[0]) | (y > self.bounds[1])] = 0
        mat = np.broadcast_to(np.eye(3), (len(y), 3, 3)).copy()
        mat[:, 0, 1] = slopes[:, 0]
        mat[:, 2, 1] = slopes[:, 1]
        return mat


class Taper:
    def __init__(self, lo, hi, y, centres, widths):
        self.lo, self.length = lo, hi - lo
        self.centre_bounds = (y.min(), y.max())
        self.centres = CubicSpline(y, gaussian_filter1d(centres, 1.8, axis=0, mode="nearest"))
        fraction = (y - lo) / self.length
        diameter = np.sqrt(widths.prod(axis=1))
        mid = np.interp(0.5, fraction, diameter)
        k = PHOTO_WIDTH / PHOTO_MIDDLE * mid / np.interp(FRACTIONS, fraction, diameter)
        self.scale = PchipInterpolator(np.r_[0.0, 0.69, FRACTIONS, 1.0], np.r_[1.0, 1.0, k, k[-1]])
        self.start = lo + 0.69 * self.length

    def factors(self, y):
        return self.scale(np.clip((y - self.lo) / self.length, 0, 1))

    def __call__(self, points):
        out = points.copy()
        active = points[:, 1] > self.start
        y = points[active, 1]
        uv = points[active][:, [0, 2]]
        centres = self.centres(np.clip(y, *self.centre_bounds))
        out[np.ix_(active, [0, 2])] = centres + self.factors(y)[:, None] * (uv - centres)
        return out

    def derivative(self, points):
        y = points[:, 1]
        f = np.clip((y - self.lo) / self.length, 0, 1)
        yc = np.clip(y, *self.centre_bounds)
        slopes = self.centres(yc, 1)
        slopes[yc != y] = 0.0
        k = self.factors(y)
        dk = self.scale(f, 1) / self.length
        tangent = (1 - k[:, None]) * slopes + dk[:, None] * (points[:, [0, 2]] - self.centres(yc))
        jac = np.broadcast_to(np.eye(3), (len(y), 3, 3)).copy()
        jac[:, 0, 0] = jac[:, 2, 2] = k
        jac[:, 0, 1], jac[:, 2, 1] = tangent.T
        return jac


GEOMETRY_SHA256 = "4e890901077e885c2ed967f538b0a37452bbdbe46f72b1b4aafbabe3e04916e7"


def build(reference, calibration, out):
    with np.load(calibration) as c, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(reference) as archive:
            members = ["cucumber.usdc", "textures/cucumber_skin.png"]
            for name in members:
                archive.extract(name, folder)
        straight = Straighten(c["original_y"], c["original_centres"], 0.10)
        bounds = c["straight_bounds"]
        taper = Taper(
            *c["axis_bounds"], c["straight_y"], c["straight_centres"], bounds[:, 1] - bounds[:, 0]
        )
        stage = Usd.Stage.Open(str(folder / members[0]))
        digest = hashlib.sha256()
        for name in ("Peel", "Pulp", "SeedChamber"):
            mesh = UsdGeom.Mesh.Get(stage, "/World/CulinaryCut/Fruit/" + name)

            def original(attr, key):
                # Field-level roundoff between the public USD and the seed used to fit this model.
                bits = np.array(attr.Get(), dtype="<f4").view("<u4") ^ c[name + key]
                return bits.view("<f4")

            points = original(mesh.GetPointsAttr(), "Points").astype(float)
            normals = original(mesh.GetNormalsAttr(), "Normals")
            normals = deform_normals(straight, points, normals).astype(np.float32)
            points = straight(points).astype(np.float32).astype(float)
            touched = points[:, 1] > taper.start
            normals[touched] = deform_normals(taper, points[touched], normals[touched])
            points = taper(points).astype(np.float32)
            for array in (points, normals):
                digest.update(array.astype("<f4").tobytes())
            set_points(mesh, points)
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals)))
        stage.GetRootLayer().Save()
        output = folder / "ready.usdz"
        with Usd.ZipFileWriter.CreateNew(str(output)) as writer:
            for name in members:
                writer.AddFile(str(folder / name), name)
        if digest.hexdigest() != GEOMETRY_SHA256:
            raise ValueError("Rebuilt cucumber geometry differs from the calibrated reference")
        output.replace(out)
        return digest.hexdigest()
