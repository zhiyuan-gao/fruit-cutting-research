"""Repeat a measured Franka stroke, recording selected material pairs in blade coordinates."""

import argparse
import json
from pathlib import Path
import numpy as np
import warp as wp
from franka_flesh_stroke import run


@wp.kernel
def record(
    step: wp.array(dtype=int),
    ids: wp.array(dtype=int),
    old: wp.array(dtype=wp.vec3),
    new: wp.array(dtype=wp.vec3),
    out0: wp.array2d(dtype=wp.vec3),
    out1: wp.array2d(dtype=wp.vec3),
):
    j = wp.tid()
    out0[step[0], j] = old[ids[j]]
    out1[step[0], j] = new[ids[j]]


def replay(first, folder):
    pairs = np.array(
        json.loads((first / "strip-length.json").read_text())[
            "stretched_intact_body_pairs"
        ]["point_ids"],
        dtype="i4",
    )
    if not len(pairs):
        raise ValueError("The source contains no elongated intact pairs to probe")
    state = {}

    def attach(model):
        dev = model.device
        ids = wp.array(pairs.flatten(), dtype=int, device=dev)
        n = len(model.run.action)
        before = wp.zeros((n, len(ids)), dtype=wp.vec3, device=dev)
        after = wp.empty_like(before)
        standard = model.link_pass

        def log():
            standard()
            wp.launch(
                record,
                len(ids),
                [model.run.step, ids, model.run.before, model.run.after, before, after],
                device=dev,
            )

        model.link_pass = log
        state.update(before=before, after=after, action=model.run.action)

    settings = json.loads((first / "result.json").read_text())
    config = {
        key: settings[key]
        for key in (
            "hold_entry_depth",
            "start_mm",
            "end_mm",
            "pitch_deg",
            "tangent_window_mm",
            "blade_station_mm",
            "working_depth_mm",
            "entry_padding_mm",
            "draw_exit",
            "end_score",
            "tip_section",
            "follow_cross_slope",
            "entry_depth_mm",
        )
        if key in settings
    }
    feedback_entry = settings.get("feedback_entry", True)
    run(
        folder,
        instrument=attach,
        feedback_entry=feedback_entry,
        saved_plan=None if feedback_entry else first,
        **config,
    )
    with np.load(folder / "stroke.npz") as d:
        n = round(d["trace"][-1, 0] / float(d["dt"]))
        np.savez_compressed(
            folder / "pair-probe.npz",
            pairs=pairs,
            before=state["before"][:n].numpy(),
            after=state["after"][:n].numpy(),
            feed=state["action"][:n].numpy()[:, 1],
            edge=d["edge"],
            dt=d["dt"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.source, args.out)
