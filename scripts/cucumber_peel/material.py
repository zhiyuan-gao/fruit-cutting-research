"""Measure removed exterior area in original material coordinates and prepare true inter-stroke state."""

import json
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order, connected_components

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "configs/cucumber-peel"


def dump(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def canonical(case):
    # Retry branches link back to the stroke's material lineage. The original
    # particle numbering belongs to that collection's first stroke.
    lineage = (case / "lineage.npz").resolve()
    first = lineage.parents[2] / "stroke-001" / "data"
    if (first / "surface.npz").is_file():
        return first
    config = case / "config.json"
    if config.is_file():
        cfg = json.loads(config.read_text())
        if cfg.get("fruit_usdz_sha256"):
            # Route fitting and retry branches may live several levels below the collection.
            for parent in lineage.parents[2:]:
                candidate = parent / "stroke-001/data"
                if (candidate / "surface.npz").is_file() and (
                    json.loads((candidate / "config.json").read_text()).get("fruit_usdz_sha256")
                    == cfg["fruit_usdz_sha256"]
                ):
                    return candidate
            raise FileNotFoundError(f"Missing original surface for {cfg['fruit_usdz_sha256']}")
    return BASE


def first_lineage(case):
    with np.load(canonical(case) / "stroke.npz") as s:
        np.savez_compressed(
            case / "lineage.npz",
            pids=np.arange(len(s["rest"]), dtype="i4"),
            eids=np.arange(len(s["edges"]), dtype="i4"),
            angle=0.0,
            translation=np.zeros(3),
        )


def removed_mask(case, *, state_file=None):
    """Select the actual graph side of physically detached or lightly tethered material."""
    with np.load(case / "stroke.npz") as s, np.load(state_file or case / "material-end.npz") as end:
        rest, skin, depth, edges = s["rest"], s["skin"], s["depths"], s["edges"]
        pos = end["x"]
        intact = end["broken"] == 0
    with np.load(case / "lineage.npz") as lin:
        pids = lin["pids"]
        eids = lin["eids"]
    alive = edges[intact]
    n = len(pos)
    graph = coo_matrix((np.ones(len(alive), bool), alive.T), shape=(n, n)).tocsr()
    lab = connected_components(graph, directed=False)[1]
    size = np.bincount(lab)
    main = size.argmax()
    body = lab == main
    disp = np.linalg.norm(pos - rest, axis=1)
    if (case / "material-start.npz").exists():
        with np.load(case / "material-start.npz") as start:
            moved = np.linalg.norm(pos - start["x"], axis=1)
    else:
        moved = disp
    source = np.flatnonzero(body & skin & (disp > 0.025) & (moved > 0.012))
    sink = np.flatnonzero(body & ~skin & (depth > 0.006) & (disp < 0.002))
    rm = ~body
    magic = np.zeros(n, bool)
    bridges = np.empty(0, dtype=int)
    accepted = False
    stats = {}
    if len(source) > 0 and len(sink) > 0:
        tail = np.r_[alive[:, 0], alive[:, 1], np.full(len(source), n), sink]
        head = np.r_[alive[:, 1], alive[:, 0], source, np.full(len(sink), n + 1)]
        cap = np.r_[
            np.ones(2 * len(alive), int), np.full(len(source) + len(sink), 2 * len(alive) + 1, int)
        ]
        net = coo_matrix((cap, (tail, head)), shape=(n + 2, n + 2)).tocsr()
        f = maximum_flow(net, n, n + 1)
        reach = breadth_first_order(net - f.flow, n, return_predecessors=False)
        side = np.zeros(n + 2, bool)
        side[reach] = True
        side = side[:n] & body
        bridges = np.flatnonzero(intact)[side[alive[:, 0]] != side[alive[:, 1]]]
        assert len(bridges) == f.flow_value
        # Compare remaining tethers to physically cut bonds on the same flap boundary.
        cross = side[edges[:, 0]] != side[edges[:, 1]]
        severed = int((cross & ~intact).sum())
        remaining_fraction = len(bridges) / max(1, int(cross.sum()))
        rind = side & skin
        lifted = float(np.mean(disp[rind] > 0.004))
        accepted = bool(severed and remaining_fraction <= 0.05 and lifted >= 0.70)
        stats = dict(
            proposed_flap_skin_particles=int(rind.sum()),
            lifted_by_4mm_fraction=lifted,
            physical_boundary_bonds_cut=severed,
            remaining_tether_bonds=len(bridges),
            remaining_fraction_of_flap_boundary=remaining_fraction,
        )
        if accepted:
            magic = side
    rm |= magic
    rind_ids = np.flatnonzero(rm & skin)
    longest = 0.0
    longest_count = 0
    longest_natural = None
    if len(rind_ids):
        label = connected_components(graph[rind_ids][:, rind_ids], directed=False)[1]
        lower = np.full(label.max() + 1, np.inf)
        upper = np.full(len(lower), -np.inf)
        np.minimum.at(lower, label, rest[rind_ids, 2])
        np.maximum.at(upper, label, rest[rind_ids, 2])
        spacing = json.loads((case / "config.json").read_text())["spacing_mm"] * 0.001
        spans = upper - lower + spacing
        longest_group = int(np.argmax(spans))
        longest = float(1000 * spans[longest_group])
        main_strip = rind_ids[label == longest_group]
        longest_count = len(main_strip)
        longest_natural = not bool(magic[main_strip].any())
    stats.update(longest_connected_removed_rind_mm=longest, longest_rind_particles=longest_count,
                 longest_strip_detached_naturally=longest_natural)
    # Label components split by artificial release so that removal never crosses an intact, unlogged bond.
    cross = rm[edges[:, 0]] != rm[edges[:, 1]]
    assert (
        not np.any(intact & cross)
        if not accepted
        else np.array_equal(np.flatnonzero(intact & cross), bridges)
    )
    remain = np.ones(len(pids), bool)
    remain[rm] = False
    return (
        remain,
        dict(
            physically_detached_particles=int((~body).sum()),
            physically_detached_skin=int((~body & skin).sum()),
            magic_cleanup=accepted,
            magic_removed_particles=int(magic.sum()),
            magic_removed_skin=int((magic & skin).sum()),
            **stats,
        ),
        (pids[~body], pids[magic], eids[bridges] if accepted else np.empty(0, "i4")),
    )


def material_outcome(case, *, state_file=None):
    """Measure one stroke on its own final material state without applying cleanup."""
    cfg = json.loads((case / "config.json").read_text())
    keep, report, (free, magic, tethers) = removed_mask(case, state_file=state_file)
    with np.load(case / "stroke.npz") as stroke, np.load(case / "initial.npz") as initial:
        pulp = ~stroke["skin"]
        particle_volume_cm3 = 1e6 * float(initial["volume"])
        particle_mass_g = 1000.0 * initial["prop"][:, 0].astype(float)
        report["removed_pulp_particles"] = int(np.count_nonzero(~keep & pulp))
        report["removed_pulp_rest_cm3"] = (
            particle_volume_cm3 * report["removed_pulp_particles"]
        )
        report["removed_pulp_g_including_eligible_cleanup"] = float(
            particle_mass_g[~keep & pulp].sum()
        )
    with np.load(case / "lineage.npz") as lin, np.load(canonical(case) / "surface.npz") as surface:
        pids = lin["pids"]
        original_count = int(surface["original_count"]) if "original_count" in surface else 63085
        detached_pulp = pulp & np.isin(pids, free)
        report["detached_pulp_cm3"] = float(detached_pulp.sum() * particle_volume_cm3)
        report["detached_pulp_g"] = float(particle_mass_g[detached_pulp].sum())
        owners = surface["sample_owner"]
        area = surface["sample_area_m2"]
        central = surface["central"]
        avail = np.zeros(original_count, bool)
        avail[pids] = True
        before = ~avail[owners]
        avail[pids[~keep]] = False
        after = ~avail[owners]
        new = after & ~before
        area_sum = lambda x: float(area[x].sum())
        central_area = area_sum(central)
        total = float(area.sum())
        report.update(
            stroke_id=cfg["stroke_id"],
            start_particles=int(len(pids)),
            remaining_particles=int(keep.sum()),
            cucumber_id=cfg["cucumber_id"],
            fruit_angle_deg=float(np.rad2deg(lin["angle"])),
            coverage_middle_before=float(area_sum(before & central) / central_area),
            coverage_middle=float(area_sum(after & central) / central_area),
            coverage_whole_before=area_sum(before) / total,
            newly_detached_whole_cm2=area_sum(np.isin(owners, free)) * 1e4,
            eligible_cleanup_whole_cm2=area_sum(np.isin(owners, magic)) * 1e4,
            coverage_whole=area_sum(after) / total,
            this_stroke_central_cm2=area_sum(new & central) * 1e4,
            middle_area_cm2=central_area * 1e4,
            removed_without_magic_central_cm2=area_sum(central & np.isin(owners, free)) * 1e4,
            removed_after_tether_release_central_cm2=area_sum(central & np.isin(owners, magic))
            * 1e4,
            whole_area_cm2=total * 1e4,
        )
    return keep, report, (free, magic, tethers)


def evaluate(case):
    result = json.loads((case / "result.json").read_text())
    if result["status"] != "complete" or not (case / "material-end.npz").exists():
        raise ValueError("Incomplete physical stroke")
    keep, report, (free, magic, tethers) = material_outcome(case)
    with (
        np.load(case / "joint-torques.npz") as arm,
        np.load(case / "controls.npz") as c,
        np.load(case / "plan.npz") as plan,
    ):
        applied = arm["applied_Nm"]
        cmd = arm["commanded_Nm"]
        phase = c["phase"]
        times = arm["time_s"]
        assert len(cmd) == result["completed_intervals"] == len(
            times
        ) - 1 and cmd.shape == applied.shape == (len(times) - 1, 4, 7)
        np.testing.assert_array_equal(times, c["executed_trace"][:, 0])
        np.testing.assert_allclose(
            applied,
            np.clip(cmd, -arm["effort_limits_Nm"], arm["effort_limits_Nm"]).astype(np.float32),
            atol=1e-8,
            rtol=0,
        )
        assert (
            arm["measured_projected_Nm"].shape == cmd.shape
            and np.isfinite(arm["measured_projected_Nm"]).all()
        )
        assert np.isfinite(arm["q_rad"]).all() and np.isfinite(arm["wrench_solver_N_Nm"]).all()
        target = (
            c["planned_xyz_m"] if "planned_xyz_m" in c else plan["xyz_m"][: len(times)]
        ).copy()
        target[:, 1] -= c["vertical_correction_m"]
        err = np.linalg.norm(c["executed_trace"][:, 1:4] - target, axis=1)
        report.update(
            motor_saturation_fraction=float(
                (abs(cmd) >= arm["effort_limits_Nm"]).any(axis=(1, 2)).mean()
            ),
            working_contact_fraction=float(
                (c["edge_body_pulp_contacts"][phase == "peel"] > 0).mean()
            ),
            working_edge_contact_fraction=float(
                (
                    (
                        c["active_edge_pulp_contacts"]
                        if "active_edge_pulp_contacts" in c
                        else c["edge_body_pulp_contacts"]
                    )[phase == "peel"]
                    > 0
                ).mean()
            ),
            endpoint_error_mm=result["endpoint_error_mm"],
            tracking_p95_mm=float(1000 * np.percentile(err, 95)),
            peak_velocity_ratio=float(arm["peak_velocity_ratio"].max()),
            duration_s=float(times[-1]),
            peak_force_N=result["peak_force_N"],
            solver_s=result["solver_s"],
            process_s=json.loads((case / "physics-process.json").read_text())["wall_s"],
            edge_pulp_contacts_final=int(c["edge_body_pulp_contacts"][-1]),
        )
    np.savez_compressed(
        case / "cleanup.npz",
        keep=keep,
        free_particle_ids=free,
        magic_particle_ids=magic,
        magic_edge_ids=tethers,
    )
    dump(case / "stroke-summary.json", report)
    return report


def angle_candidates(case, surface, overlap=0.10, excluded=(), count=1):
    with np.load(case / "lineage.npz") as lin, np.load(case / "cleanup.npz") as clean:
        angle = float(lin["cut_meridian_angle"] if "cut_meridian_angle" in lin else lin["angle"])
        pids = lin["pids"]
        keep = clean["keep"]
    mask = surface["central"]
    areas = surface["sample_area_m2"][mask]
    owners = surface["sample_owner"][mask]
    pts = surface["samples"][mask] - surface["pivot"]
    theta = np.arctan2(pts[:, 0], pts[:, 1])
    wrap = lambda x: np.arctan2(np.sin(x), np.cos(x))
    az = (np.degrees(theta) % 360 // 2).astype(int)
    z = ((pts[:, 2] - pts[:, 2].min()) / 0.005).astype(int)
    index = z * 180 + az
    size = 180 * (z.max() + 1)

    def bins(w):
        return np.bincount(index, weights=w, minlength=size).reshape(-1, 180)

    grid = bins(areas)
    den = np.maximum(grid, 1e-14)
    missing = ~np.isin(owners, pids[keep])
    new = np.isin(owners, pids[~keep])
    old = bins(areas * missing) / den
    if np.any(new):
        footprint = bins(areas * new) / den
        half = np.clip(
            np.quantile(np.abs(wrap(theta[new] - angle)), 0.90), np.radians(12), np.radians(55)
        )
    else:
        half = np.radians(28)
        footprint = np.broadcast_to(
            (np.abs(wrap(np.radians(2 * np.arange(180) + 1) - angle)) < half).astype(float),
            grid.shape,
        )
    desire = angle + 2 * half * (1 - overlap)
    scores = []
    gains = []
    choices = np.radians(np.arange(0, 360, 2))
    for k, target in enumerate(choices):
        pred = np.roll(footprint, k - int(round(np.degrees(angle) / 2)), axis=1) * grid
        gains.append(float((pred * (1 - old)).sum() * 1e4))
        if any(abs(wrap(target - failed)) < half for failed in excluded):
            scores.append(-np.inf)
            continue
        if excluded and (pred * (1 - old)).sum() <= 1e-14:
            scores.append(-np.inf)
            continue
        shared = (pred * old).sum() / max(pred.sum(), 1e-14)
        scores.append(-abs(shared - overlap) - 0.095 * abs(wrap(target - desire)) / np.pi)
    if not np.any(np.isfinite(scores)):
        raise ValueError("No distinct untried angular lane remains on this fruit state")
    result = []
    for idx in np.argsort(-np.asarray(scores), kind="stable"):
        if not np.isfinite(scores[idx]) or gains[idx] <= 0:
            continue
        target = float(choices[idx])
        if any(abs(wrap(target - row["angle_rad"])) < half for row in result):
            continue
        result.append(
            dict(angle_rad=target, predicted_new_cm2=gains[idx], overlap_score=float(scores[idx]))
        )
        if len(result) == count:
            break
    if not result:
        raise ValueError("No candidate covers surviving rind")
    return result


def select_angle(case, surface, overlap=0.10, excluded=()):
    return angle_candidates(case, surface, overlap, excluded)[0]["angle_rad"]


def remap_pairs(state, keep, turn):
    n = len(keep)
    ids = np.cumsum(keep) - 1
    out = {}
    counts = state["pcount"][:, keep]
    old = state["partner"][:, keep]
    valid = (np.arange(old.shape[2])[None, None, :] < counts[:, :, None]) & (old >= 0) & (old < n)
    valid &= keep[np.clip(old, 0, n - 1)]
    b, i, slot = np.nonzero(valid)
    dst = np.cumsum(valid, axis=2)[b, i, slot] - 1
    out["pcount"] = valid.sum(axis=2, dtype="i4")
    out["partner"] = np.zeros_like(old)
    out["partner"][b, i, dst] = ids[old[b, i, slot]]
    for key in ("pair_n", "pair_u"):
        raw = state[key][:, keep]
        arr = np.zeros_like(raw)
        if len(i):
            arr[b, i, dst] = turn.apply(raw[b, i, slot])
        out[key] = arr
    return out


def release_empty_banks(side, grid_indices, positions, radius):
    """Free temporary split-grid channels which have no opposing lip left after cleanup.

    With neutral plus only one occupied side at a support node the solver gives
    both channels the same mass-weighted grid velocity. Its crack constraint
    only exists where both sides are present. Keep nearby physical contact as well.
    """
    from scipy.spatial import cKDTree

    side = side.copy()
    original = side.copy()
    nodecount = int(grid_indices.max()) + 1
    present = np.zeros((3, nodecount), bool)
    for k in (1, 2):
        present[k, grid_indices[original == k]] = True
    for k in (1, 2):
        which = np.flatnonzero(original == k)
        if not len(which):
            continue
        opposite = 3 - k
        keep = present[opposite, grid_indices[which]].any(axis=1)
        if np.any(original == opposite):
            near = cKDTree(positions[original == opposite]).query(
                positions[which], distance_upper_bound=3 * radius
            )[0]
            keep |= np.isfinite(near)
        side[which[~keep]] = 0
    return side
