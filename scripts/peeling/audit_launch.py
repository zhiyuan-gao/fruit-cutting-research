"""Checkpoint the actual topology changes on recorded cucumber trajectories."""

import argparse
import json

import numpy as np

from peeling_env.env import PeelingEnv, PeelingEnvCfg
from peeling_env.fruit import ROOT

ARCHIVE = ROOT / "records/peeling-env/episodes-v1/cucumber"
OUT = ROOT / "outputs/peeling/launch-audit"


def prepare(episode):
    folder = ARCHIVE / str(episode)
    data = json.loads((folder / "result.json").read_text())
    # These v1 launch records have 28 control segments over an 80 ms stroke.
    env = PeelingEnv(PeelingEnvCfg(feed_m_s=0.35, control_hz=350))
    env.reset(options={"material_profile": "asset-v1", **data["reset"]})
    s = env.stroke
    offset = env.offset.copy()
    with np.load(folder / "trajectory.npz") as f:
        for i, action in enumerate(f["actions"]):
            target = np.clip(
                offset + action * [env.cfg.height_step_mm, env.cfg.pitch_step_deg],
                [-0.6, -3.0],
                [0.6, 3.0],
            )
            end = s.phases[-1] if i == len(env.ends) - 1 else int(env.ends[i])
            s.command(end, offset, target)
            s.tick = end
            offset = target
    s.tick = 0
    return env


def capture(episode):
    env = prepare(episode)
    s = env.stroke
    folder = OUT / str(episode)
    folder.mkdir(parents=True, exist_ok=True)
    model = s.model
    refresh = s.pieces.refresh
    checkpoints = []

    def checkpoint(tick):
        previous = s.pieces.piece
        refresh(tick)
        if previous is s.pieces.piece:
            return
        sizes = np.bincount(s.pieces.piece)
        print(
            "split",
            episode,
            tick,
            "sizes",
            sorted(sizes, reverse=True)[:12],
            flush=True,
        )
        filename = f"split-{tick}.npz"
        np.savez_compressed(
            folder / filename,
            tick=tick,
            old_piece=previous,
            piece=s.pieces.piece,
            broken=s.broken.numpy(),
            idx=model.p.index.numpy(),
            anchor=model.g.anchor.numpy(),
            last_engaged=model.run.last_engaged.numpy(),
            **{k: getattr(model.p, k).numpy() for k in ("x", "v", "F", "work", "side")},
            **model.history.snapshot(tick),
        )
        checkpoints.append(filename)

    s.pieces.refresh = checkpoint
    try:
        for end in env.ends:
            s.advance(min(int(end), 36_500))
            if s.tick >= 36_500:
                break
        (folder / "checkpoints.json").write_text(json.dumps(checkpoints) + "\n")
        print("capture finished", episode, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=int, choices=[2, 3])
    args = p.parse_args()
    capture(args.episode)
