"""Index the completed and rendered strokes of one cucumber in acquisition order."""

import json

from material import dump, removed_mask


def update(output, last, *, physics_only=False):
    rows = []
    fruit = json.loads((output / "stroke-001/data/config.json").read_text()).get("fruit", "cucumber")
    name = {"avocado": "牛油果", "cucumber": "黄瓜"}.get(fruit, fruit)
    lines = [
        f"# {name}连续削皮",
        "",
        f"每个视频从该刀开始记录。两刀之间清理符合条件的残余连接，再转动同一个{name}。面积单位为 cm²，中央区域沿长轴两端各扣除 10 mm。",
        "",
        "| 刀次与录像 | 越过原定出刀位置 | 退刀方式 | 刃口接触跨度 mm | 最长连续皮条 mm | 最长条自然脱落 | 清理连接数 | 自然脱落 cm² | 清理新增 cm² | 中段累计 |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    prior = 0.0
    cumulative_natural = cumulative_cleanup = 0.0
    for i in range(1, last + 1):
        case = output / f"stroke-{i:03d}" / "data"

        def read(name):
            return json.loads((case / name).read_text())

        s = read("stroke-summary.json")
        if "longest_strip_detached_naturally" not in s:
            _, separation, _ = removed_mask(case)
            s["longest_strip_detached_naturally"] = separation["longest_strip_detached_naturally"]
            dump(case / "stroke-summary.json", s)
        v = read("physics-validation.json" if physics_only else "validation.json")
        audit = read("physics-audit.json" if physics_only else "recording-audit.json")
        natural = s["removed_without_magic_central_cm2"]
        cleanup = s["removed_after_tether_release_central_cm2"]
        area = s["middle_area_cm2"]
        if (
            abs(prior - s["coverage_middle_before"]) > 1e-8
            or abs((s["coverage_middle"] - prior) * area - natural - cleanup) > 1e-6
        ):
            raise ValueError(f"Coverage or area accounting differs at stroke {i}")
        prior = s["coverage_middle"]
        cumulative_natural += natural
        cumulative_cleanup += cleanup
        training_meta = case / "training.json"
        training = json.loads(training_meta.read_text()) if not physics_only and training_meta.is_file() else {}
        item = dict(
            stroke=i,
            reached_original_axial_endpoint=audit["reached_original_axial_endpoint"],
            early_withdrawal=bool(audit["early_withdrawal"]),
            contact_span_mm=audit["executed_blade_contact_span_mm"],
            longest_connected_rind_mm=audit["longest_removed_rind_mm"],
            cleanup_tethers=audit["tether_count"],
            longest_strip_detached_naturally=s["longest_strip_detached_naturally"],
            demo=None if physics_only else str((case / "demo.mp4").relative_to(output)),
            training=str((case / "training.npz").relative_to(output)) if training.get("status") == "ready" else None,
            observation_modalities=training.get("modalities"),
            middle_coverage=prior,
            whole_coverage=s["coverage_whole"],
            natural_middle_cm2=natural,
            cleanup_middle_cm2=cleanup,
            cumulative_natural_middle_coverage=cumulative_natural / area,
            cumulative_cleanup_middle_coverage=cumulative_cleanup / area,
            natural_strip_axial_span_mm=v["longest_natural_strip_axial_span_mm"],
            cleaned_strip_axial_span_mm=v["logged_cleanup_flap_axial_span_mm"],
            physics_wall_s=v["physics_wall_s"],
            total_physics_including_rejected_s=audit["total_new_physics_wall_s"],
            peak_force_N=v["peak_force_N"],
            torque_data=str((case / "joint-torques.npz").relative_to(output)),
        )
        rows.append(item)
        contact = item["contact_span_mm"]
        span = "无接触" if contact is None else f"{contact:.1f}"
        endpoint = {None: "未记录", True: "是", False: "否"}[item["reached_original_axial_endpoint"]]
        separation = {None: "无皮条", True: "是", False: "清理后脱落"}[item["longest_strip_detached_naturally"]]
        withdrawal = "提前" if item["early_withdrawal"] else "按原计划"
        lines.append(
            f"| [第 {i} 刀]({item['demo']}) | {endpoint} | {withdrawal} | {span} | "
            f"{item['longest_connected_rind_mm']:.1f} | {separation} | {item['cleanup_tethers']} | {natural:.2f} | "
            f"{cleanup:.2f} | {prior:.2%} |"
        )
    lines.extend(["", f"已保存 {last} 刀，中段累计去皮面积占 {prior:.2%}，目标为 80%。"
                       f"自然脱落占原中段面积 {cumulative_natural / area:.2%}，"
                       f"清理残余连接增加 {cumulative_cleanup / area:.2%}。"])
    dump(
        output / ("physics-collection.json" if physics_only else "collection.json"),
        dict(target_middle_coverage=0.8, reached=prior >= 0.8, strokes=rows),
    )
    if physics_only:
        return
    pending = output / "collection.md.tmp"
    pending.write_text("\n".join(lines) + "\n")
    pending.replace(output / "collection.md")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    output = Path(sys.argv[1])
    last = 0
    while (output / f"stroke-{last + 1:03d}/data/validation.json").is_file():
        audit = output / f"stroke-{last + 1:03d}/data/recording-audit.json"
        if not audit.is_file() or not json.loads(audit.read_text())["accepted"]:
            break
        last += 1
    if last:
        update(output, last)
