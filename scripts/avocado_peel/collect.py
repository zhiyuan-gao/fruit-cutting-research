"""Collect, resume and validate the fixed-placement shape manifest in Isaac Sim 5.1."""

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
import yaml

from preview import load_episode

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/avocado-peel/fixed-pose-50.yaml"
OUTPUT = ROOT / "outputs/fixed-pose-50"


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def tree_bytes(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def chapter_ready(folder):
    return all((folder / f).is_file() for f in ("rgbd.npz", "peel.npz", "summary.json", "scene.usdc"))


class InvalidChapter(ValueError):
    def __init__(self, episode_id, number, error):
        super().__init__(f"{episode_id} stroke {number}: {error!r}")
        self.number = number


def verify(folder, row):
    if "existing_episode" not in row and json.loads((folder / "shape.json").read_text()) != row:
        raise ValueError(f"{folder} has different acquisition metadata")
    with np.load(folder / "sequence.npz") as seq, np.load(folder / "control.npz") as ctl:
        clock = ctl["time_s"]
        chapters = seq["chapter_indices"]
        assert chapters.shape == (8, 3) and np.isfinite(ctl["links_world"]).all()
        np.testing.assert_array_equal(chapters[1:, 0], chapters[:-1, 2])
        np.testing.assert_array_equal(chapters[[0, -1], [0, 2]], [0, len(clock) - 1])
        np.testing.assert_allclose(np.diff(clock), 0.002, atol=1e-10)
    build = json.loads((folder / "isaac.json").read_text())["isaac_sim"]
    assert build.startswith("5.1.")
    previous_area = 0.0
    ticks_seen = set()
    rows = []
    previous_first = previous_ids = None
    for n, (start, cut, end) in enumerate(chapters, 1):
        segment = folder / f"stroke-{n:02d}"
        try:
            if not chapter_ready(segment):
                raise ValueError("Missing chapter files")
            stats = json.loads((segment / "summary.json").read_text())
            images, times, area = load_episode(segment, episode=folder, bounds=[start, end])
            del images
            if "existing_episode" not in row:
                np.testing.assert_array_equal(stats["scale_xyz"], row["scale_xyz"])
                expected_seed = int(np.random.SeedSequence([row["acquisition_seed"], n]).generate_state(1)[0]) & 0x7fffffff
                assert stats["replicator_seed"] == expected_seed
            assert start <= cut < end and stats["chapter"] == n
            assert len(times) == stats["rgbd_frames_per_camera"]
            np.testing.assert_allclose([area[0], area[-1]], [previous_area, stats["exposed_area_cm2"]])
            with np.load(segment / "peel.npz") as mask:
                ids, first = mask["source_face_index"], mask["first_control_index"]
                if previous_first is not None:
                    np.testing.assert_array_equal(previous_ids, ids)
                    old = previous_first >= 0
                    np.testing.assert_array_equal(previous_first[old], first[old])
                    assert np.all((first[~old] == -1) | (first[~old] > start))
                assert np.all((first >= -1) & (first <= end))
                ticks_seen.update(mask["observation_control_index"].tolist())
                previous_first, previous_ids = first, ids
            previous_area = float(area[-1])
            rows.append(stats)
        except Exception as error:
            raise InvalidChapter(row["id"], n, error) from error
    assert set(range(0, len(clock), 25)).issubset(ticks_seen)
    return dict(id=row["id"], split=row["split"], scale_xyz=row["scale_xyz"],
                acquisition_seed=row["acquisition_seed"], isaac_sim=build,
                strokes=8, simulation_s=float(clock[-1]), control_intervals=len(clock)-1,
                rgbd_frames_per_camera=len(ticks_seen), exposed_area_cm2=previous_area,
                coverage_fraction=previous_area/rows[-1]["outer_surface_area_cm2"],
                data_bytes=tree_bytes(folder), chapters=rows)


class Paused(Exception):
    pass


def collect(config, output):
    raw = config.read_bytes()
    plan = yaml.safe_load(raw)
    episodes = plan["episodes"]
    count = plan["episode_count"]
    assert len(episodes) == len({row["id"] for row in episodes}) == count
    assert len({tuple(row["scale_xyz"]) for row in episodes}) == count
    assert Counter(row["split"] for row in episodes) == plan["split_counts"]
    assert all(re.fullmatch(r"avocado-\d+", row["id"]) for row in episodes)
    output.mkdir(parents=True, exist_ok=True)
    # Keep one writer for the complete batch, including recovery and publication.
    lock = (output / "collection.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index_file, status = output / "index.json", output / "progress.json"
    digest = hashlib.sha256(raw).hexdigest()
    index = json.loads(index_file.read_text()) if index_file.exists() else {
        "config_sha256": digest, "planned": count, "episodes": {}, "failures": {}, "attempt_counts": {}}
    if index["config_sha256"] != digest:
        raise ValueError("This output directory belongs to a different manifest")
    started = time.monotonic()
    prior = json.loads(status.read_text()).get("active_s", 0) if status.exists() else 0
    pause = output / "pause.request"

    def update(phase, row=None, folder=None):
        active = prior + time.monotonic() - started
        done = index["episodes"]
        new = [r for r in done.values() if not r["reused"]]
        info = dict(phase=phase, current=row["id"] if row else None, planned=count,
                    verified=len(done), completed_new=len(new), failed=len(index["failures"]),
                    split_verified=dict(Counter(r["split"] for r in done.values())),
                    active_s=active, new_episodes_per_hour=3600*len(new)/active if active else 0,
                    verified_data_bytes=sum(r["data_bytes"] for r in done.values()),
                    updated_unix_s=time.time())
        if folder is not None:
            info["current_chapters_on_disk"] = sum(chapter_ready(folder/f"stroke-{i:02d}") for i in range(1,9))
        save_json(status, info)

    def kit(phase, folder, logfile, row):
        cmd = [ROOT / "python.sh", "scripts/avocado_peel/run.py", phase, folder.relative_to(ROOT), "--eight"]
        with logfile.open("a") as log, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT) as proc:
            while True:
                update(phase, row, logfile.parent)
                try:
                    code = proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if pause.exists() and phase == "render-eight":
            raise Paused()
        if code:
            raise RuntimeError(f"{phase} exited {code}. See {logfile}")

    save_json(index_file, index)
    for row in episodes:
        key = row["id"]
        if key in index["episodes"]:
            continue
        if pause.exists():
            update("paused", row)
            return
        reused = "existing_episode" in row
        final = ROOT / row["existing_episode"] if reused else output / key
        work = final if final.is_dir() else output / ("." + key + ".partial")
        if reused and not final.is_dir():
            raise FileNotFoundError(final)
        for retry in range(2):
            try:
                update("preparing", row, work)
                if not reused and not final.is_dir():
                    work.mkdir(exist_ok=True)
                    spec = work / "shape.json"
                    if spec.exists() and json.loads(spec.read_text()) != row:
                        raise ValueError(f"Different shape already staged for {key}")
                    save_json(spec, row)
                    if not all((work / f).is_file() for f in ("control.npz","sequence.npz","isaac.json")):
                        with tempfile.TemporaryDirectory(dir=work, prefix="physics-") as tmp:
                            tmp = Path(tmp)
                            save_json(tmp / "shape.json", row)
                            kit("simulate", tmp, work / "physics.log", row)
                            for f in ("control.npz", "sequence.npz", "isaac.json"):
                                (tmp / f).replace(work / f)
                    if pause.exists():
                        raise Paused()
                    if not all(chapter_ready(work / f"stroke-{i:02d}") for i in range(1, 9)):
                        kit("render-eight", work, work / "cameras.log", row)
                update("verifying", row, work)
                report = verify(work, row)
                if not reused:
                    save_json(work / "summary.json", report)
                    if work != final:
                        work.rename(final)
                entry = {k: v for k, v in report.items() if k != "chapters"}
                entry.update(path=os.path.relpath(final, output), reused=reused)
                entry["data_bytes"] = tree_bytes(final)
                index["episodes"][key] = entry
                index["failures"].pop(key, None)
                save_json(index_file, index)
                update("verified", row)
                print(f"{key} verified, {len(index['episodes'])}/{count}", flush=True)
                break
            except Paused:
                update("paused", row, work)
                return
            except Exception as error:
                # Downstream chapters inherit the mask; invalidate their commit
                # markers too. Only modify this collector's staged episode.
                if isinstance(error, InvalidChapter) and work != final:
                    for n in range(error.number, 9):
                        (work / f"stroke-{n:02d}" / "summary.json").unlink(missing_ok=True)
                index["failures"][key] = repr(error)
                index["attempt_counts"][key] = index["attempt_counts"].get(key, 0) + 1
                save_json(index_file, index)
                update("retrying" if retry == 0 else "failed", row, work)
                print(key, repr(error), flush=True)
    update("complete" if len(index["episodes"]) == count else "incomplete")
    if len(index["episodes"]) != count:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    collect(args.config.resolve(), args.output.resolve())
