from __future__ import annotations

import json
import re
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch

from .data import hankelize
from .generic import TrajectoryDataset, TrajectorySplit


HARTH_URL = "https://archive.ics.uci.edu/static/public/779/harth.zip"
HARTH_GITHUB_API = (
    "https://api.github.com/repos/ntnu-ai-lab/"
    "harth-ml-experiments/contents/harth?ref=main"
)
HARTH_ACTIVITIES = {
    1: "walking",
    2: "running",
    3: "shuffling",
    4: "stairs_up",
    5: "stairs_down",
    6: "standing",
    7: "sitting",
    8: "lying",
    13: "cycling_sit",
    14: "cycling_stand",
    130: "cycling_sit_inactive",
    140: "cycling_stand_inactive",
}


@dataclass(frozen=True)
class HARTHConfig:
    seed: int = 42
    sample_rate: float = 50.0
    duration_seconds: float = 8.0
    window_seconds: float = 3.0
    state_step_seconds: float = 0.1
    activity_ids: tuple[int, ...] = (1, 2, 4, 5, 6, 7, 13)
    max_fragments_per_activity_per_subject: int = 4
    n_train_subjects: int = 14
    n_validation_subjects: int = 4
    sensor: str = "back"


def _subject_id(path: Path) -> int:
    match = re.search(r"S(\d+)", path.stem, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"cannot infer subject id from {path.name}")
    return int(match.group(1))


def download_harth(directory: str | Path, *, attempts: int = 6) -> list[Path]:
    """Reuse local CSVs or download the official UCI archive with retries."""
    directory = Path(directory)
    existing = sorted(directory.rglob("S*.csv")) if directory.exists() else []
    if existing:
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "harth.zip"
    partial = directory / "harth.zip.part"
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            source.extractall(directory)
        existing = sorted(directory.rglob("S*.csv"))
        if existing:
            return existing
    last_error = None
    for attempt in range(attempts):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(
                HARTH_URL,
                headers={
                    "User-Agent": "Mozilla/5.0 (HARTH research downloader)",
                    **({"Range": f"bytes={offset}-"} if offset else {}),
                },
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                append = offset > 0 and getattr(response, "status", 200) == 206
                with partial.open("ab" if append else "wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            if not zipfile.is_zipfile(partial):
                raise IOError("downloaded HARTH archive is incomplete")
            partial.replace(archive)
            break
        except Exception as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(min(2 ** (attempt + 1), 15))
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            source.extractall(directory)
    files = sorted(directory.rglob("S*.csv"))
    if not files:
        try:
            request = urllib.request.Request(
                HARTH_GITHUB_API,
                headers={"User-Agent": "Mozilla/5.0 (HARTH research downloader)"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                entries = json.load(response)
            output_directory = directory / "harth"
            output_directory.mkdir(parents=True, exist_ok=True)
            for entry in entries:
                if not entry.get("name", "").lower().endswith(".csv"):
                    continue
                destination = output_directory / entry["name"]
                if destination.exists() and destination.stat().st_size == entry["size"]:
                    continue
                csv_request = urllib.request.Request(
                    entry["download_url"],
                    headers={"User-Agent": "Mozilla/5.0 (HARTH research downloader)"},
                )
                with urllib.request.urlopen(csv_request, timeout=90) as response, destination.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            files = sorted(directory.rglob("S*.csv"))
        except Exception as fallback_error:
            raise RuntimeError(
                "HARTH download failed from UCI and the authors' repository. "
                f"Download the archive manually and save it as {archive}."
            ) from (fallback_error if last_error is None else last_error)
    if not files:
        raise FileNotFoundError("HARTH archive contains no subject CSV files")
    return files


def subjectwise_split(
    files: Sequence[Path],
    *,
    n_train: int,
    n_validation: int,
    seed: int,
) -> dict[str, list[Path]]:
    subject_files = {_subject_id(Path(path)): Path(path) for path in files}
    subjects = np.asarray(sorted(subject_files))
    if n_train + n_validation >= len(subjects):
        raise ValueError("subject split leaves no test subjects")
    np.random.default_rng(seed).shuffle(subjects)
    groups = {
        "train": subjects[:n_train],
        "validation": subjects[n_train : n_train + n_validation],
        "test": subjects[n_train + n_validation :],
    }
    return {
        split: [subject_files[int(subject)] for subject in ids]
        for split, ids in groups.items()
    }


def _constant_runs(labels: np.ndarray):
    boundaries = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        yield int(labels[start]), int(start), int(stop)


def load_fragments(
    files: Sequence[Path],
    config: HARTHConfig,
) -> tuple[torch.Tensor, pd.DataFrame]:
    sample_count = int(round(config.duration_seconds * config.sample_rate))
    allowed = set(config.activity_ids)
    trajectories = []
    records = []
    for path in files:
        frame = pd.read_csv(path)
        columns = [f"{config.sensor}_{axis}" for axis in "xyz"]
        missing = set([*columns, "label"]).difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
        acceleration = np.sqrt(sum(frame[column].to_numpy(np.float32) ** 2 for column in columns))
        labels = frame["label"].to_numpy(np.int64)
        counts = {activity: 0 for activity in allowed}
        for activity, start, stop in _constant_runs(labels):
            if activity not in allowed:
                continue
            available = (stop - start) // sample_count
            remaining = config.max_fragments_per_activity_per_subject - counts[activity]
            for fragment in range(min(available, remaining)):
                left = start + fragment * sample_count
                values = acceleration[left : left + sample_count]
                if np.isfinite(values).all():
                    trajectories.append(values)
                    records.append(
                        {
                            "subject": _subject_id(path),
                            "activity_id": activity,
                            "activity": HARTH_ACTIVITIES.get(activity, str(activity)),
                            "source_file": path.name,
                            "start_sample": left,
                        }
                    )
                    counts[activity] += 1
    if not trajectories:
        raise ValueError("no complete HARTH fragments matched the configuration")
    return torch.from_numpy(np.stack(trajectories)), pd.DataFrame(records)


def make_harth_dataset(
    directory: str | Path,
    config: HARTHConfig,
) -> TrajectoryDataset:
    files = download_harth(directory)
    file_splits = subjectwise_split(
        files,
        n_train=config.n_train_subjects,
        n_validation=config.n_validation_subjects,
        seed=config.seed,
    )
    raw = {}
    metadata = {}
    for split, split_files in file_splits.items():
        raw[split], metadata[split] = load_fragments(split_files, config)
    train_mean = raw["train"].mean()
    window_length = int(round(config.window_seconds * config.sample_rate)) + 1
    step = int(round(config.state_step_seconds * config.sample_rate))

    def build(split):
        centered = raw[split] - train_mean
        return TrajectorySplit(
            raw[split], centered, hankelize(centered, window_length, step)
        )

    return TrajectoryDataset(
        train=build("train"),
        validation=build("validation"),
        test=build("test"),
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        sample_rate=config.sample_rate,
        metadata=metadata,
    )
