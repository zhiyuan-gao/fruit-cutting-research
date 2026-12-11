"""Build the whole avocado material shell and pair it with the reviewed Panda path."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from pxr import Usd, UsdGeom
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import trimesh
import warp as wp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/cucumber_peel"), str(ROOT)]
from scripts.peel_pipeline.material_input import prepare_material
from peeling_env.fruit import DEFAULT_PROFILE, peeling_material
from panda import WORLD


@wp.kernel
def surface_dist(
    mesh: wp.uint64, points: wp.array(dtype=wp.vec3), distance: wp.array(dtype=float)
):
    i = wp.tid()
    query = wp.mesh_query_point(mesh, points[i], 1.0)
    if query.result:
        nearest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        distance[i] = -query.sign * wp.length(nearest - points[i])
    else:
        distance[i] = -2.0


def distances(mesh, points):
    v = wp.array(mesh.vertices, dtype=wp.vec3, device="cuda:0")
    f = wp.array(mesh.faces.astype("i4").ravel(), dtype=int, device="cuda:0")
    shape = wp.Mesh(v, f)
    x = wp.array(points, dtype=wp.vec3, device="cuda:0")
    dist = wp.zeros(len(points), device="cuda:0")
    wp.launch(surface_dist, len(points), [shape.id, x, dist], device="cuda:0")
    return dist.numpy()


def outer(stage, name):
    prim = next(
        p for p in stage.Traverse() if p.GetName() == name and p.IsA(UsdGeom.Mesh)
    )
    mesh = UsdGeom.Mesh(prim)
    mat = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    v = np.asarray(mesh.GetPointsAttr().Get()) @ mat[:3, :3] + mat[3, :3]
    f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return max(
        trimesh.Trimesh(v, f).split(only_watertight=True), key=lambda obj: obj.volume
    )


def shell_particles(peel, pitch):
    phase = np.array([0.0, 0.173, 0.0])
    axes = [
        np.arange(np.floor(a / pitch - p) - 2, np.ceil(b / pitch - p) + 3, dtype=int)
        for a, b, p in zip(*peel.bounds, phase)
    ]
    lattice = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    xyz = (lattice + phase) * pitch
    flat = xyz.reshape(-1, 3)
    distance = distances(peel, flat).reshape(xyz.shape[:-1])
    included = (distance >= 0) & (distance <= 0.012)
    rest = xyz[included]
    depths = distance[included]
    core = distance > 0.012
    axes_m = [(k + p) * pitch for k, p in zip(axes, phase)]
    fixed = RegularGridInterpolator(
        axes_m, core.astype("f4"), bounds_error=False, fill_value=0
    )
    if ndimage.label(included)[1] != 1 or ndimage.label(core)[1] != 1:
        raise ValueError("The material shell and its supporting core must each be connected")
    return rest, depths, fixed


def surface_owners(peel, rest, skin):
    tree = cKDTree(rest[skin])
    rind_ids = np.flatnonzero(skin)
    owners = lambda xyz: rind_ids[tree.query(xyz)[1]].astype("i4")
    tri = peel.triangles
    bary = np.array(
        [[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]]
    )
    samples = np.einsum("ic,fcd->fid", bary, tri).reshape(-1, 3)
    zmin, zmax = peel.bounds[:, 2]
    central = (samples[:, 2] >= zmin + 0.010) & (samples[:, 2] <= zmax - 0.010)
    return dict(v=peel.vertices, f=peel.faces, vertex_owner=owners(peel.vertices),
                face_owner=owners(peel.triangles_center), samples=samples, sample_owner=owners(samples),
                sample_area_m2=np.repeat(peel.area_faces / 3, 3), central=central,
                pivot=peel.bounds.mean(0), original_count=len(rest))


def model_asset(fruit_id, asset):
    if not asset:
        raise ValueError(f"Specify the registered USDZ for {fruit_id}")
    asset = asset.resolve()
    return asset, hashlib.sha256(asset.read_bytes()).hexdigest()


def prepare(out, fruit_id, *, asset, rig_data):
    review = out / "first-route"
    sample, expected = model_asset(fruit_id, asset)
    target = out / "stroke-001"
    if target.exists():
        cfg = json.loads((target / "data/config.json").read_text())
        assert (
            cfg["reference_asset_sha256"],
            cfg["spacing_mm"],
            cfg["shell_depth_mm"],
        ) == (expected, 1.6, 12.0)
        return
    out.mkdir(parents=True, exist_ok=True)
    asset_dir = out / "asset"
    asset_dir.mkdir(exist_ok=True)
    if not (asset_dir / "fruit.usdz").exists():
        (asset_dir / "fruit.usdz").symlink_to(os.path.relpath(sample, asset_dir))
    if (asset_dir / "fruit.usdz").resolve() != sample.resolve():
        raise ValueError(f"{asset_dir} references another fruit")
    stage = Usd.Stage.Open(str(sample))
    peel, pulp, pit = [outer(stage, name) for name in ("Peel", "Pulp", "RigidPit")]
    reference_file = review / "reference.npz"
    geometry = json.loads((review / "geometry.json").read_text())
    if (geometry["fruit_id"], geometry["sha256"]) != (fruit_id, expected):
        raise ValueError("Reviewed route belongs to another fruit")
    translation = np.asarray(geometry["asset_translation_world_m"])
    screen = json.loads((review / "data/route-screen.json").read_text())
    pit_clearance_mm = screen["tool_clearance"]["blade"]["fruit_or_pit_mm"]
    axial_mm = geometry["axial_mm"]
    nominal_ratio = screen["nominal_speed_ratio"]
    with np.load(reference_file) as ref:
        origin = ref["origin"]
    for mesh in [peel, pulp, pit]:
        mesh.vertices = WORLD.inv().apply(mesh.vertices + translation - origin)
    pitch = 0.0016
    rest, depths, fixed = shell_particles(peel, pitch)
    if np.any(distances(pit, rest) >= 0):
        raise ValueError("The 12 mm dynamic shell intersects the rigid pit")
    # Use the actual model's Peel/Pulp boundary for each particle's material.
    pulp_sdf = distances(pulp, rest)
    skin = pulp_sdf < 0
    assert skin.any() and (~skin).any()
    material = peeling_material("avocado", DEFAULT_PROFILE)
    properties = np.array(
        [
            [
                material[m]["density_kg_m3"],
                material[m]["E_MPa"] * 1e6,
                material[m]["nu"],
            ]
            for m in ["Pulp", "Peel"]
        ]
    )
    # Store canonical exterior ownership for all strokes, weighted by triangle area.
    surface = surface_owners(peel, rest, skin)
    with np.load(review / "data/plan.npz") as selected:
        t, planned, quat = (
            selected["time_s"],
            selected["xyz_m"],
            selected["quat_xyzw"],
        )
        phases, depth = selected["phase"], selected["depth_m"]
    pose = np.c_[t, planned, quat]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        first = Path(tmp) / "stroke-001"
        case = first / "data"
        case.mkdir(parents=True)
        prepare_material(
            case,
            "avocado",
            1.6,
            4.0,
            pose,
            phases,
            None,
            None,
            3.0,
            "Reviewed 10 mm inset longitudinal avocado path",
            geometry_sample=asset_dir,
            prepared_particles=(rest, skin, depths, properties[skin.astype(int)], None),
            fixture=lambda nodes: fixed(nodes) >= 0.5,
            support_mm=12.0 - material["outer_layer_mm"],
        )
        old = rig_data
        with np.load(case / "initial.npz") as z:
            ini = dict(z)
        with np.load(old / "initial.npz") as z:
            ini.update({k: z[k] for k in ("blade", "xmin", "pitch", "wrist")})
        assert ini["anchor"].any() and np.isclose(2 * ini["radius"], pitch)
        np.savez_compressed(case / "initial.npz", **ini)
        with np.load(case / "stroke.npz") as z:
            strk = dict(z)
        with np.load(old / "stroke.npz") as z:
            strk.update(
                {
                    k: z[k]
                    for k in (
                        "verts",
                        "faces",
                        "edge",
                        "blade_face_count",
                        "tool_mass_kg",
                        "tool_com_m",
                        "tool_inertia_kg_m2",
                    )
                }
            )
        strk["pulp_signed_depth"] = pulp_sdf
        np.savez_compressed(case / "stroke.npz", **strk)
        np.savez_compressed(
            case / "lineage.npz",
            pids=np.arange(len(rest), dtype="i4"),
            eids=np.arange(len(strk["edges"]), dtype="i4"),
            angle=0.0,
            translation=np.zeros(3),
        )
        np.savez_compressed(
            case / "plan.npz",
            time_s=t,
            phase=phases,
            xyz_m=planned,
            quat_xyzw=quat,
            depth_m=depth,
            rind_m=material["outer_layer_mm"] / 1000,
        )
        np.savez_compressed(
            case / "surface.npz",
            **surface,
            asset_translation_world_m=translation,
        )
        shutil.copyfile(old / "kitchen-heights.npz", case / "kitchen-heights.npz")
        shutil.copyfile(reference_file, first / "reference.npz")
        shutil.copyfile(review / "data/route-screen.json", case / "route-screen.json")
        cfg = json.loads((old / "config.json").read_text())
        cfg.update(json.loads((case / "config.json").read_text()))
        cfg.update(
            fruit="avocado",
            fruit_id=fruit_id,
            cucumber_id=fruit_id,
            reference_asset_sha256=expected,
            fruit_sample=os.path.relpath(asset_dir, ROOT),
            shell_depth_mm=12.0,
            particle_region="circumferential_shell",
            nominal_speed_ratio=nominal_ratio,
            duration_s=float(t[-1]),
            nominal_exit_s=float(t[-1]),
            nominal_rake_deg=13.0,
            route_variant="avocado-10mm",
            axial_mm=axial_mm,
            entry_depth_cap_mm=3.0,
            robot="Franka PhysX in Isaac Sim 6.1 and Taichi CUDA MPM",
            working_depth_mm=3.0,
            checkpoint_control_intervals=250,
            normal_withdrawal=True,
            tangent_exit=False,
            central_end_inset_mm=10.0,
            middle_coverage_target=0.8,
            model_revision=None,
            particle_labels="Signed distance to model pulp surface; omitted fixed core starts 12 mm below the complete outer surface",
            rigid_pit="Inside fixed omitted core; all dynamic particles outside the pit",
            nominal_blade_pit_clearance_mm=pit_clearance_mm,
        )
        (case / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (first / "derived-inputs.json").write_text(
            json.dumps(
                dict(
                    tool_asset_sha256=hashlib.sha256(
                        (ROOT / cfg["tool_asset"]).read_bytes()
                    ).hexdigest(),
                    fruit_sha256=expected,
                )
            )
        )
        check = dict(
            model_sha256=expected,
            particles=len(rest),
            rind=int(skin.sum()),
            pulp=int((~skin).sum()),
            spacing_mm=1.6,
            shell_depth_mm=12.0,
            components=1,
            min_depth_mm=float(depths.min() * 1000),
            max_depth_mm=float(depths.max() * 1000),
            anchor_nodes=int(ini["anchor"].sum()),
            whole_area_cm2=float(peel.area * 1e4),
            middle_area_cm2=float(
                surface["sample_area_m2"][surface["central"]].sum() * 1e4
            ),
            pit_excluded=True,
        )
        (first / "shell-check.json").write_text(json.dumps(check, indent=2) + "\n")
        first.rename(target)
        print("VERIFIED", check, flush=True)
