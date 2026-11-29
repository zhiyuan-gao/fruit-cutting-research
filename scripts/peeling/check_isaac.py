"""Open the delivered replay in Isaac Sim, seek all trials and both views."""

import json
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp(
    {
        "headless": True,
        "multi_gpu": False,
        "width": 320,
        "height": 240,
        "limit_cpu_threads": 8,
        "extra_args": ["--/app/extensions/registryEnabled=false"],
    },
    experience="/isaac-sim/apps/isaacsim.exp.base.python.kit",
)
try:
    import omni.usd
    import numpy as np
    from pxr import UsdGeom

    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(path))
    for _ in range(4):
        app.update()
    s = ctx.get_stage()
    prim = s.GetPrimAtPath("/World")
    trial = prim.GetAttribute("peeling:trial")
    stamp = prim.GetAttribute("peeling:timeSeconds")
    for name in ("CloseupCamera", "SectionCamera"):
        assert UsdGeom.Camera.Get(s, "/World/" + name)
    frames = stamp.GetTimeSamples()
    fruit = prim.GetAttribute("peeling:fruit").Get() or "cucumber"
    cases = {}
    piece_nodes = [
        UsdGeom.Points(p)
        for p in s.GetPrimAtPath("/World/Closeup").GetChildren()
        if "_Piece_" in p.GetName()
    ]
    visible_by_case = {}
    for f in frames:
        case = trial.Get(f)
        cases[case] = cases.get(case, 0) + 1
        visible = 0
        for node in piece_nodes:
            if node.ComputeVisibility(f) != "invisible":
                xyz = np.asarray(node.GetPointsAttr().Get(f))
                assert np.isfinite(xyz).all() and len(xyz) == len(
                    node.GetIdsAttr().Get(f)
                )
                visible += 1
        visible_by_case[case] = max(visible_by_case.get(case, 0), visible)
        for view in ("Closeup", "Section"):
            for tissue in ("Skin", "Pulp"):
                pts = UsdGeom.Points.Get(s, f"/World/{view}/{tissue}")
                cloud = np.asarray(pts.GetPointsAttr().Get(f))
                assert len(cloud) > 0 and np.isfinite(cloud).all()
            assert UsdGeom.Xformable(
                s.GetPrimAtPath(f"/World/{view}/Knife")
            ).GetLocalTransformation(f)
    if "serial" in cases:
        assert set(cases) == {"serial"} and UsdGeom.Camera.Get(s, "/World/WholeCamera")
        key = "serial-isaac-check.json"
    else:
        assert set(cases) in (
            {"air", "shallow", "deep"},
            {"air", "shallow", "middle", "deep"},
        )
        key = "isaac-check.json"
    views = ["Closeup", "Section"]
    if "serial" in cases or fruit != "cucumber":
        assert UsdGeom.Camera.Get(s, "/World/WholeCamera") and UsdGeom.Mesh.Get(
            s, "/World/HeldFruit"
        )
        views.append("Whole")
    (path.parent / key).write_text(
        json.dumps(
            dict(
                frames=len(frames),
                cases=cases,
                fruit=fruit,
                views=views,
                maximum_visible_detached_nodes=visible_by_case,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Isaac Sim opened and read all replay samples", cases, flush=True)
finally:
    app.close()
