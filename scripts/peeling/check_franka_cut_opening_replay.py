"""Measure stretched material bonds and surface edges in every recorded USD frame."""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def audit(folder):
    stage = Usd.Stage.Open(str(folder / "scene.usdc"))
    with np.load(folder / "trajectory.npz") as source:
        fruit = str(source.get("fruit", "cucumber")).capitalize()
    meshes = {
        name: (UsdGeom.Mesh.Get(stage, f"/World/{fruit}/" + name), width)
        for name, width in [("ActiveSkin", 3), ("CutFlesh", 4)]
    }
    split = UsdGeom.Mesh.Get(stage, f"/World/{fruit}/SplitSkin")
    if split:
        meshes["SplitSkin"] = (split, 4)
    with np.load(folder / "trajectory.npz") as run:
        edges, broken = run["edges"], run["break_tick"]
        rest, labels, positions = run["rest"], run["sample_pieces"], run["particles"]
        times, dt = run["sample_s"], float(run["dt"])
        first_touch = np.full(len(rest), np.iinfo("i4").max, dtype="i4")
        opened = run["opened_bonds"] if "opened_bonds" in run else np.zeros(len(edges), bool)
        direct = (broken > 0) & ~opened
        for ends in edges[direct].T:
            np.minimum.at(first_touch, ends, broken[direct])
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
        if (folder / "material-start.npz").is_file():
            with np.load(folder / "material-start.npz") as start:
                first_touch[start["blade_cut_endpoint"] != 0] = 0
        if "crack_opening_policy" in config:
            # Only direct knife engagements may serve as a witness one bond away.
            witnessed = first_touch.copy()
            np.minimum.at(witnessed, edges[:, 0], first_touch[edges[:, 1]])
            np.minimum.at(witnessed, edges[:, 1], first_touch[edges[:, 0]])
            first_touch = witnessed
        a, b = edges[opened].T
        assert np.all(broken[opened] > 0)
        assert np.all(np.minimum(first_touch[a], first_touch[b]) <= broken[opened])
        spacing = float(np.median(np.linalg.norm(rest[edges[:,1]] - rest[edges[:,0]], axis=1)))
        diagnostic_mm = 10 * spacing * 1000
        names = ["intact_bond_mm", *(name + "_mm" for name in meshes)]
        previous_lips = len(meshes["CutFlesh"][0].GetFaceVertexIndicesAttr().Get(times[0]*1000)) // 4
        rows = []
        for t, p, components in zip(times, positions, labels, strict=True):
            tick = round(t / dt)
            intact = (broken == 0) | (broken > tick)
            a, b = edges[intact].T
            assert np.array_equal(components[a], components[b])
            lengths = np.linalg.norm(p[a] - p[b], axis=1) * 1000
            row = dict(time_s=float(t), intact_bond_mm=float(lengths.max()),
                       components=int(np.unique(components).size))
            for name, (mesh, width) in meshes.items():
                if name == "SplitSkin" and mesh.GetVisibilityAttr().Get(t*1000) == "invisible":
                    row["SplitSkin_mm"] = 0.0
                    continue
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(t*1000)).reshape(-1,width)
                if name == "CutFlesh":
                    assert len(faces) == previous_lips + 2 * np.sum(~intact)
                xyz = np.asarray(mesh.GetPointsAttr().Get(t*1000))[faces]
                lengths = np.linalg.norm(xyz - np.roll(xyz, 1, axis=1), axis=2) * 1000
                row[name + "_mm"] = float(lengths.max(initial=0))
            rows.append(row)
        def summarize(rows):
            return {k: dict(max_mm=max(r[k] for r in rows),
                            peak_time_s=max(rows, key=lambda r: r[k])["time_s"],
                            frames_over_threshold=sum(r[k] > diagnostic_mm for r in rows)) for k in names}

        result = dict(folder=folder.name, frames=len(rows), duration_s=float(times[-1]), spacing_mm=spacing*1000,
                      diagnostic_threshold_mm=diagnostic_mm, blade_cuts=int(direct.sum()),
                      secondary_openings=int(opened.sum()), component_count_final=rows[-1]["components"],
                      component_count_at_2_75s=min(rows, key=lambda r: abs(r["time_s"]-2.75))["components"],
                      all_frames=summarize(rows), from_2_to_3s=summarize([r for r in rows if 2 <= r["time_s"] <= 3]),
                      at_2_75s=min(rows, key=lambda r: abs(r["time_s"]-2.75)), rows=rows)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    result = audit(args.folder)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(result["folder"], result["all_frames"], flush=True)
