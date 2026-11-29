"""Compare archived cucumber flight with matched-state contact controls."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from report import labels
from fruit_setup import ROOT, sample_dir

SOURCE = ROOT / "outputs/peeling/launch-audit"
REPORT = ROOT / "records/peeling-env/launch-audit"


def archived_flight(episode, original_edges, reference_positions):
    source = ROOT / f"outputs/peeling/episodes-v1/cucumber/{episode}/motion.npz"
    with np.load(source) as d:
        xyz, skin, broken = d["x"], d["skin"], d["break_step"]
        ticks, dt = d["frames"], float(d["dt"])
    assert len(original_edges) == len(broken) and np.array_equal(
        xyz[0], reference_positions
    )
    lab = labels(dict(edges=original_edges, skin=skin, break_step=broken), ticks[-1])
    mats = json.loads((sample_dir("cucumber") / "sample.json").read_text())["materials"]
    density = np.where(
        skin, mats["Peel"]["density_kg_m3"], mats["Pulp"]["density_kg_m3"]
    )
    order = np.argsort(-np.bincount(lab))
    groups = {"strip": lab == order[1]}
    if episode == 3:
        groups["chip"] = lab == lab[33278]
        assert groups["chip"].sum() == 1
    summaries, trajectories = {}, {}
    t = ticks * dt
    for name, group in groups.items():
        cy = np.average(xyz[:, group, 1].astype(float), axis=1, weights=density[group])
        dy = cy - cy[0]
        crossing = group[original_edges[:, 0]] != group[original_edges[:, 1]]
        assert np.all(broken[crossing] > 0)
        fit = t >= 0.075
        u = t[fit] - t[fit][0]
        accel = float(2 * np.polyfit(u, dy[fit], 2)[0])
        free = dy[fit] + 0.5 * 9.81 * u**2
        pred = np.polyval(np.polyfit(u, free, 1), u) - 0.5 * 9.81 * u**2
        vy = np.diff(dy) / np.diff(t)
        summaries[name] = dict(
            particles=int(group.sum()),
            last_bond_ms=float(broken[crossing].max() * dt * 1000),
            final_rise_mm=float(dy[-1] * 1000),
            peak_frame_vy_m_s=float(vy.max()),
            free_fit_start_ms=float(t[fit][0] * 1000),
            accel_m_s2=accel,
            gravity_fit_rms_mm=float(np.mean((pred - dy[fit]) ** 2) ** 0.5 * 1000),
        )
        trajectories[name] = (t * 1000, dy * 1000, t[fit] * 1000, pred * 1000)
    return summaries, trajectories


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "outputs/peeling/thick/shallow.npz") as ref:
        edges, rest = ref["edges"], ref["x"][0]
    ep2, track = archived_flight(2, edges, rest)
    ep3, _ = archived_flight(3, edges, rest)
    controls = {}
    for ep in (2, 3):
        folder = SOURCE / str(ep)
        controls[ep] = [
            r
            for p in sorted(folder.glob("*response*.json"))
            for r in json.loads(p.read_text())
        ]
    repeats = []
    for file in sorted((SOURCE / "3").glob("chip-repeat-*.npz")):
        with np.load(file) as f:
            v = f["v"].astype(float)
            events = f["events"].reshape(-1, 2)
            detached = events[events[:, 1] == 1]
            repeat = dict(
                run=file.stem,
                end_time_ms=float(len(v) * f["dt"] * 1000),
                release_ms=None,
                final_vy_m_s=float(v[-1, 1]),
                peak_speed_m_s=float(np.linalg.norm(v, axis=1).max()),
                peak_stored_upward_speed_m_s=float(v[:, 1].max()),
                peak_speed_time_ms=float(
                    (np.argmax(np.linalg.norm(v, axis=1)) + 1) * f["dt"] * 1000
                ),
                end_rise_mm=float(f["end_dy_m"]) * 1000,
            )
            if len(detached):
                start = int(detached[0, 0])
                mass = float(f["mass"])
                repeat.update(
                    release_ms=float(start * f["dt"] * 1000),
                    initial_release_vy_m_s=float(v[start - 1, 1]),
                    direct_pair_y_Ns=float(f["pair_j"][start:, 1].sum(dtype=float)),
                    direct_knife_y_Ns=float(f["knife_j"][start:, 1].sum(dtype=float)),
                    peak_post_split_speed_m_s=float(
                        np.linalg.norm(v[start:], axis=1).max()
                    ),
                    post_split_dv_y_m_s=float(v[-1, 1] - v[start - 1, 1]),
                )
                repeat["unaccounted_dv_y_m_s"] = float(
                    repeat["post_split_dv_y_m_s"]
                    - (repeat["direct_pair_y_Ns"] + repeat["direct_knife_y_Ns"]) / mass
                    + 9.81 * (len(v) - start) * f["dt"]
                )
            repeats.append(repeat)
    (REPORT / "measurements.json").write_text(
        json.dumps(
            dict(archive={2: ep2, 3: ep3}, controls=controls, chip_repeats=repeats),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    t, h, tf, hf = track["strip"]
    left.plot(t, h, ".", color="#157451", ms=4, label="归档的皮条中心")
    left.plot(tf, hf, color="#b65729", lw=1.6, label="按重力拟合")
    left.axvline(
        ep2["strip"]["last_bond_ms"], color="#777", ls=":", label="最后一条连接断开"
    )
    left.set_title("原视频 · 黄瓜第 2 回合", fontproperties=font)
    left.set_xlabel("仿真时间 (ms)", fontproperties=font)
    left.set_ylabel("主皮条中心的上升高度 (mm)", fontproperties=font)
    left.legend(prop=font, loc="upper left")
    strip = max(
        (
            r
            for r in controls[2]
            if r["variant"] == "standard" and not r["tag"].startswith("long-")
        ),
        key=lambda r: r["particles"],
    )
    prefix = strip["tag"].removesuffix("standard")
    for mode, label, c in [
        ("standard", "原模型", "#157451"),
        ("no_tool_depth", "去掉刀面已有重叠的修正项", "#be672e"),
        ("no_knife", "关闭刀面接触", "#526680"),
    ]:
        r = next(r for r in controls[2] if r["tag"] == prefix + mode)
        d = np.genfromtxt(SOURCE / "2" / (r["tag"] + ".csv"), delimiter=",", names=True)
        right.plot(
            np.r_[0, d["us"]],
            np.r_[r["initial_v_m_s"][1], d["velocity_y_m_s"]],
            label=label,
            c=c,
        )
    right.set_title("独立复算 · 从同一分离状态出发", fontproperties=font)
    right.set_xlabel("独立网格启用后经过的时间 (µs)", fontproperties=font)
    right.set_ylabel("主皮条中心向上的速度 (m/s)", fontproperties=font)
    right.legend(prop=font, loc="lower right")
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(REPORT / "flight-and-contact.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
