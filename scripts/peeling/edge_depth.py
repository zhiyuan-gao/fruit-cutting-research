"""Compare the full physical edge to the undeformed surface along both prescribed strokes."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation
from trial import patch
from report import labels


def measure(src, out):
    with np.load(src) as d:
        spacing = float(d["spacing"])
        x, z, h = patch(spacing, float(d["base_depth"]))[-1]
        surface = RegularGridInterpolator(
            (x, z), h, bounds_error=False, fill_value=np.nan
        )
        hx, hz = np.gradient(h, spacing)
        normalizer = RegularGridInterpolator(
            (x, z), np.sqrt(1 + hx**2 + hz**2), bounds_error=False, fill_value=np.nan
        )
        results = []
        # Reconstruct the new upper surface height of the surviving body at stroke
        # start. Subtract the initial discrete column-height bias from both fields.
        states = d["x"]

        def column_roof(p):
            ix = np.rint((p[:, 0] - x[0]) / spacing).astype(int)
            iz = np.rint((p[:, 2] - z[0]) / spacing).astype(int)
            valid = (ix >= 0) & (ix < len(x)) & (iz >= 0) & (iz < len(z))
            roof = np.full(h.shape, -np.inf)
            np.maximum.at(roof, (ix[valid], iz[valid]), p[valid, 1])
            roof[~np.isfinite(roof)] = np.nan
            return roof

        baseline = column_roof(states[0])
        graph = {k: d[k] for k in ("edges", "break_step", "skin")}
        for start, (end, _, _) in zip(d["stroke_starts"], d["stroke_phases"]):
            lab = labels(graph, start)
            main = lab == np.bincount(lab).argmax()
            f0 = np.flatnonzero(d["frames"] == start)[0]
            top = column_roof(states[f0, main])
            adjusted = RegularGridInterpolator(
                (x, z), h + (top - baseline), bounds_error=False, fill_value=np.nan
            )
            center = []
            deep = []
            loc = []
            rotations = []
            when = []
            updated_peak = []
            for i in np.flatnonzero((d["frames"] >= start) & (d["frames"] <= end)):
                rot = Rotation.from_quat(d["rot"][i])
                points = rot.apply(d["edge"]) + d["origins"][i]
                uv = points[:, [0, 2]]
                depth = (surface(uv) - points[:, 1]) / normalizer(uv) * 1000
                updated_peak.append(
                    float(
                        np.nanmax((adjusted(uv) - points[:, 1]) / normalizer(uv) * 1000)
                    )
                )
                j = int(np.nanargmax(depth))
                center.append(float(depth[np.abs(d["edge"][:, 0]).argmin()]))
                deep.append(float(depth[j]))
                loc.append(points[j].tolist())
                when.append(float(d["frames"][i] * d["dt"] * 1000))
                rotations.append(float(np.rad2deg(np.arcsin(rot.apply([1, 0, 0])[1]))))
            j = int(np.argmax(deep))
            results.append(
                dict(
                    maximum_under_edge_center_mm=max(center),
                    maximum_under_any_edge_point_mm=max(deep),
                    approx_max_below_pre_stroke_body_mm=max(updated_peak),
                    maximum_depth_solver_x_mm=1000 * loc[j][0],
                    time_ms=when[j],
                    transverse_edge_angle_deg_at_max=rotations[j],
                    reference="Original, undeformed fruit, sampled stored stroke poses; depth approximated along local surface normal.",
                )
            )
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    measure(Path(sys.argv[1]), Path(sys.argv[2]))
