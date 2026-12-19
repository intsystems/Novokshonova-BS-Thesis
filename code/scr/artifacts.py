from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class ExperimentPaths:
    """All generated artifacts of one experiment."""

    figures: Path
    tables: Path
    checkpoints: Path
    paper_figures: Path
    paper_tables: Path

    @classmethod
    def create(cls, project_root: Path, experiment_id: str) -> "ExperimentPaths":
        paths = cls(
            figures=project_root / "code" / "results" / "figures" / experiment_id,
            tables=project_root / "code" / "results" / "tables" / experiment_id,
            checkpoints=project_root / "code" / "results" / "checkpoints" / experiment_id,
            paper_figures=project_root / "paper" / "figures" / experiment_id,
            paper_tables=project_root / "paper" / "tables" / experiment_id,
        )
        for directory in asdict(paths).values():
            Path(directory).mkdir(parents=True, exist_ok=True)
        return paths


def save_figure(
    figure,
    directory: Path,
    name: str,
    *,
    paper_directory: Path | None = None,
    dpi: int = 300,
) -> Path:
    """Save one publication-quality PNG and optionally copy it to paper/."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if paper_directory is not None:
        paper_directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, paper_directory / path.name)
    return path


def save_table(
    frame: pd.DataFrame,
    directory: Path,
    name: str,
    *,
    paper_directory: Path | None = None,
    latex_columns: list[str] | None = None,
    float_format: str = "%.4f",
) -> Path:
    """Save CSV; optionally export the same rows as a LaTeX tabular."""
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{name}.csv"
    frame.to_csv(csv_path, index=False)
    if paper_directory is not None:
        paper_directory.mkdir(parents=True, exist_ok=True)
        selected = frame if latex_columns is None else frame[latex_columns]
        latex = selected.to_latex(
            index=False,
            escape=False,
            float_format=lambda value: float_format % value,
        )
        (paper_directory / f"{name}.tex").write_text(latex, encoding="utf-8")
    return csv_path


def save_config(config: Any, directory: Path, name: str = "run_config") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    payload = asdict(config) if is_dataclass(config) else config
    path = directory / f"{name}.json"
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    return path


def save_interactive_figure(figure, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.html"
    figure.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path
