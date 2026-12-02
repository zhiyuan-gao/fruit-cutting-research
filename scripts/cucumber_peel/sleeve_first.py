"""Install the reviewed horizontal sleeve on a freshly prepared simulated first stroke."""

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
import trimesh

from panda import Panda, ROOT, WORLD, transform, xyz

ASSETS = ROOT / "demo/cucumber-peel/sleeve"
MODEL = ASSETS / "panda-horizontal-blade-d435.usdc"
BLADE = "/PandaSleeve/Tool/KnifeOutline/Blade"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def geometry(tcp, pitch):
    stage = Usd.Stage.Open(str(MODEL))
    transforms = UsdGeom.XformCache()
    edge_frame = stage.GetPrimAtPath("/PandaSleeve/PeelingEdgeFrame")
    np.testing.assert_allclose(np.asarray(transforms.GetLocalToWorldTransform(edge_frame)).T, tcp)
    parts = []
    weights = []
    blade = None
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or "/ClosedHand/" in path:
            continue
        shape = UsdGeom.Mesh(prim)
        faces = np.array(shape.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        mesh = trimesh.Trimesh(np.asarray(shape.GetPointsAttr().Get()), faces)
        mesh.apply_transform(np.linalg.inv(tcp) @ np.asarray(transforms.GetLocalToWorldTransform(prim)).T)
        if not mesh.is_volume:
            raise ValueError(f"Open or reversed tool contact mesh: {path}")
        parts.append(mesh)
        weights.append(mesh.volume * (7.8 if path == BLADE else 2.7))
        if path == BLADE:
            blade = mesh
    if blade is None:
        raise ValueError("Missing blade")
    masses = 0.18 * np.array(weights) / sum(weights)
    com = np.average([part.center_mass for part in parts], axis=0, weights=masses)
    inertia = np.zeros((3, 3))
    for part, mass in zip(parts, masses):
        delta = part.center_mass - com
        inertia += part.moment_inertia * (mass / part.volume)
        inertia += mass * (np.eye(3) * delta.dot(delta) - np.outer(delta, delta))
    # The leading edge is the minimum Z in each X section of the blade in TCP coordinates.
    lo, hi = blade.bounds[:, 0]
    columns = np.arange(np.ceil(lo / pitch), np.floor(hi / pitch) + 1) * pitch
    a, b = blade.vertices[blade.edges_unique].transpose(1, 0, 2)
    edge = []
    for x in columns:
        crossed = ((a[:, 0] - x) * (b[:, 0] - x) <= 0) & (a[:, 0] != b[:, 0])
        delta = b[crossed] - a[crossed]
        section = a[crossed] + ((x - a[crossed, 0]) / delta[:, 0])[:, None] * delta
        front = section[:, 2].min()
        lip = section[np.isclose(section[:, 2], front, atol=1e-8, rtol=0)]
        # Boundaries get one vote per side regardless of the face triangulation.
        center = (lip[:, 1].min() + lip[:, 1].max()) * 0.5
        if abs(center) > 1e-7:
            raise ValueError("This solver expects the straight-through thickness midplane at TCP Y=0")
        edge.append([x, 0.0, front])
    edge = np.array(edge)
    if np.linalg.norm(edge[np.argmin(abs(columns))]) > 0.00015:
        raise ValueError("Blade profile does not meet the reviewed working point")
    others = [part for part in parts if part is not blade]
    return trimesh.util.concatenate([blade, *others]), len(blade.faces), edge, com, inertia


def install(case):
    case = case.resolve()
    manifest = case.parent / "derived-inputs.json"
    cfgpath = case / "config.json"
    cfg = json.loads(cfgpath.read_text())
    if (case / "clock-attempts").exists() or cfg["stroke_id"] != 1:
        raise ValueError("Prepare a fresh first stroke before installing the sleeve")
    if cfg.get("tool_layout") == "horizontal_sleeve":
        return
    with np.load(ASSETS / "workcell/stroke-01-reference.npz") as packed:
        base = packed["base_world"]
        tcp = packed["hand_to_working_edge"]
        reviewed_q = packed["q_rad"]
    placement = json.loads((ASSETS / "workcell/placement.json").read_text())
    with np.load(case / "initial.npz") as data:
        initial = dict(data)
    assembly, blade_faces, edge, com, inertia = geometry(tcp, float(initial["pitch"]))
    # The returned wrench is expressed about the current TCP. Use that point for
    # substep accumulation as well; advance() transports each impulse to the interval end.
    initial.update(blade=edge[:, 1:].astype("f4"), xmin=edge[0, 0], wrist=np.zeros(3))
    with np.load(case / "stroke.npz") as data:
        stroke = dict(data)
    stroke.update(verts=assembly.vertices, faces=assembly.faces.astype("i4"), edge=edge,
                  blade_face_count=blade_faces, tool_mass_kg=0.18, tool_com_m=com, tool_inertia_kg_m2=inertia)
    refpath = case.parent / "reference.npz"
    robot = Panda(refpath)
    with np.load(refpath) as data:
        reference = dict(data)
    robot.base = base
    for joint in robot.urdf.findall("joint"):
        child = joint.find("child").get("link")
        if "finger" in child:
            origin = joint.find("origin")
            robot.fixed[child] = (joint.find("parent").get("link"),
                                  transform(xyz(origin, "xyz"), Rotation.from_euler("xyz", xyz(origin, "rpy"))))
    robot.fixed["Knife"] = ("panda_hand", tcp)
    robot.tool = robot.fixed["panda_link8"][1] @ robot.fixed["panda_hand"][1] @ tcp
    with np.load(case / "plan.npz") as data:
        target = WORLD.apply(data["xyz_m"]) + reference["origin"]
        rot = WORLD * Rotation.from_quat(data["quat_xyzw"])
        times = data["time_s"]
    with np.load(ROOT / "demo/cucumber-peel/feedback/stroke-001/data/controls.npz") as feedback:
        progress = feedback["nominal_sample"]
    mid = len(times) // 2
    poses = np.empty((len(times), 7))
    poses[mid] = robot.ik(reviewed_q[np.argmin(abs(progress - mid))], target[mid], rot[mid])
    for step in (1, -1):
        for i in range(mid + step, len(times) if step == 1 else -1, step):
            poses[i] = robot.ik(poses[i - step], target[i], rot[i])
    speed = np.max(abs(np.diff(poses, axis=0)) / np.diff(times)[:, None] / reference["q_limits"])
    if speed > 1 or np.any(poses < robot.limits[:, 0]) or np.any(poses > robot.limits[:, 1]):
        raise ValueError(f"Nominal pose or speed limit, peak speed ratio {speed}")
    reference.update(q=poses, base_and_mount_poses=robot.link_poses(robot.forward(poses[0])),
                     stand_bounds_world_m=placement["stand_bounds_world_m"])
    cfg.update(tool_layout="horizontal_sleeve", tool_asset=str(MODEL.relative_to(ROOT)),
               payload_mass_kg=0.18, nominal_speed_ratio=float(speed),
               stand_bounds_world_m=placement["stand_bounds_world_m"],
               working_edge_span_m=[float(edge[0, 0]), float(edge[-1, 0])])
    cfg.pop("gripper_shift_toward_blade_mm", None)
    cfg.pop("gripper_roll_deg", None)
    for file, values in ((case / "initial.npz", initial), (case / "stroke.npz", stroke), (refpath, reference)):
        np.savez_compressed(file, **values)
    cfgpath.write_text(json.dumps(cfg, indent=2) + "\n")
    from support import bake
    bake(ASSETS / "workcell/stroke-01.usdc", refpath, case / "kitchen-heights.npz")
    record = json.loads(manifest.read_text())
    record["sha256"]["kitchen-heights.npz"] = sha(case / "kitchen-heights.npz")
    record["sha256"] = {name: sha(case / name) for name in record["sha256"]}
    record["tool_asset_sha256"] = sha(MODEL)
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Installed sleeve, peak nominal joint speed {speed:.3f} of limit", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    install(parser.parse_args().case)
