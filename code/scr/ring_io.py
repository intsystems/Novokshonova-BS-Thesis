from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import torch


def project_paths(project_root: Path, experiment: str) -> dict[str, Path]:
    base = project_root / "code" / "results"
    paths = {
        "figures": base / "figures" / "ring_system" / experiment,
        "tables": base / "tables" / "ring_system" / experiment,
        "checkpoints": base / "checkpoints" / "ring_system" / experiment,
        "metadata": base / "metadata" / "ring_system" / experiment,
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_table(table: pd.DataFrame, directory: Path, name: str) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{name}.csv"
    tex_path = directory / f"{name}.tex"
    table.to_csv(csv_path, index=False)
    table.to_latex(tex_path, index=False, escape=False, float_format="%.5g")
    return {"csv": csv_path, "tex": tex_path}


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def save_json(payload: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def environment_metadata(device: torch.device | str) -> dict[str, Any]:
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": str(device),
    }
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        result["git_commit"] = None
    return result


def save_run_metadata(
    directory: Path,
    *,
    config: Any,
    device: torch.device | str,
    split_indices: dict[str, torch.Tensor] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    save_json(config, directory / "config.json")
    save_json(environment_metadata(device), directory / "environment.json")
    if split_indices is not None:
        save_json(split_indices, directory / "split_indices.json")
    if extra:
        save_json(extra, directory / "run_metadata.json")
