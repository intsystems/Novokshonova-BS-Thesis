from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from .ring_config import FigureConfig


METHOD_ORDER = (
    "SHAPE-EDED",
    "SHAPE-EEDD",
    "Pooled SSA",
    "Weighted Pooled SSA",
    "Individual SSA",
    "MLP-AE",
    "TCN-AE",
    "Koopman-AE",
    "U-Net",
    "Ordered Linear AE",
    "SHAPE-EDED (SSA, frozen)",
    "SHAPE-EEDD (SSA, frozen)",
    "Functional Pooled SSA",
    "Resampled Pooled SSA",
    "ContinuousEDED",
    "ContinuousEEDD",
)

METHOD_COLORS = {
    "SHAPE-EDED": "#1F77B4",
    "SHAPE-EEDD": "#FF7F0E",
    "Pooled SSA": "#2CA02C",
    "Weighted Pooled SSA": "#00876C",
    "Individual SSA": "#D62728",
    "MLP-AE": "#9467BD",
    "TCN-AE": "#17BECF",
    "Koopman-AE": "#E377C2",
    "U-Net": "#BCBD22",
    "Ordered Linear AE": "#8C564B",
    "SHAPE-EDED (SSA, frozen)": "#6BAED6",
    "SHAPE-EEDD (SSA, frozen)": "#FDB863",
    "Functional Pooled SSA": "#4DAF4A",
    "Resampled Pooled SSA": "#A6761D",
    "ContinuousEDED": "#1F77B4",
    "ContinuousEEDD": "#FF7F0E",
}

METHOD_STYLES = {
    name: style
    for name, style in zip(
        METHOD_ORDER,
        ("-", "-", "--", "--", ":", "-.", "-.", "-.", "-.", "--", ":", ":", "--", "--", "-", "-"),
    )
}

REFERENCE_COLOR = "#4C566A"
SPLIT_COLORS = {"validation": "#E69F00", "test": "#009E73"}


def configure_publication_style(config: FigureConfig) -> None:
    plt.rcParams.update(
        {
            "font.family": config.font_family,
            "mathtext.fontset": "cm",
            "text.usetex": config.use_tex,
            "font.size": 12,
            "axes.labelsize": 14,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "lines.linewidth": config.line_width,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": config.png_dpi,
        }
    )


def save_publication_figure(
    figure,
    directory: Path,
    name: str,
    config: FigureConfig,
    *,
    paper_directory: Path | None = None,
) -> dict[str, Path]:
    """Save vector PDF plus a high-resolution PNG preview by default."""
    directory.mkdir(parents=True, exist_ok=True)
    saved = {}
    for extension in config.formats:
        extension = extension.lower().lstrip(".")
        if extension not in {"pdf", "png", "eps"}:
            raise ValueError(f"unsupported figure format: {extension}")
        path = directory / f"{name}.{extension}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if extension == "png":
            kwargs["dpi"] = config.png_dpi
        figure.savefig(path, **kwargs)
        saved[extension] = path
        if paper_directory is not None:
            paper_directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, paper_directory / path.name)
    return saved


def _ordered(names) -> list[str]:
    names = set(names)
    return [name for name in METHOD_ORDER if name in names] + sorted(
        names.difference(METHOD_ORDER)
    )


def _panel_label(ax, text: str) -> None:
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
    )


def plot_dimension_curves(
    validation: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    *,
    true_dimension: int | None = 3,
):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    for ax, split, curves in zip(axes, ("validation", "test"), (validation, test)):
        for name in _ordered(curves):
            values = np.asarray(curves[name])
            dimensions = np.arange(1, len(values) + 1)
            ax.plot(
                dimensions,
                values,
                color=METHOD_COLORS.get(name),
                linestyle=METHOD_STYLES.get(name, "-"),
                marker="o",
                markersize=4,
                label=name,
            )
        if true_dimension is not None:
            ax.axvline(true_dimension, color=REFERENCE_COLOR, linestyle=":", linewidth=1.5)
        _panel_label(ax, split.capitalize())
        ax.set_xlabel(r"Latent dimension, $d$")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"Mean relative reconstruction error, $e_d$")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)))
    fig.subplots_adjust(bottom=0.27, wspace=0.12)
    return fig


def plot_quality_fraction(
    eta_curves: dict[str, np.ndarray],
    *,
    threshold: float,
):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name in _ordered(eta_curves):
        values = np.asarray(eta_curves[name])
        ax.plot(
            np.arange(1, len(values) + 1),
            values,
            color=METHOD_COLORS.get(name),
            linestyle=METHOD_STYLES.get(name, "-"),
            marker="o",
            markersize=4,
            label=name,
        )
    ax.axhline(threshold, color=REFERENCE_COLOR, linestyle=":", linewidth=1.5)
    ax.set_xlabel(r"Latent dimension, $d$")
    ax.set_ylabel(r"Explained reconstruction improvement, $\eta(d)$")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_phase_spaces(
    trajectories: dict[str, torch.Tensor],
    *,
    object_indices: tuple[int, ...] = (0, 1, 2),
    panels_per_row: int = 2,
):
    names = list(trajectories)
    rows = int(np.ceil(len(names) / panels_per_row))
    fig = plt.figure(figsize=(6.2 * panels_per_row, 5.2 * rows))
    object_colors = plt.get_cmap("tab10")
    axes = []
    for panel, name in enumerate(names, 1):
        ax = fig.add_subplot(rows, panels_per_row, panel, projection="3d")
        axes.append(ax)
        values = trajectories[name].detach().cpu()
        for object_index in object_indices:
            if object_index >= len(values):
                continue
            path = values[object_index, :3].numpy()
            ax.plot(
                path[0], path[1], path[2],
                color=object_colors(object_index % 10),
                label=f"Object {object_index}" if panel == 1 else None,
            )
        ax.set_xlabel(r"$z_1$")
        ax.set_ylabel(r"$z_2$")
        ax.set_zlabel(r"$z_3$")
        ax.text2D(0.02, 0.98, name, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
        ax.view_init(elev=24, azim=-58)
    if axes:
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=len(handles))
            fig.subplots_adjust(bottom=0.08)
    fig.tight_layout()
    return fig


def plot_basis_functions(
    bases: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    dimension: int = 3,
):
    names = _ordered(bases)
    fig, axes = plt.subplots(len(names), 1, figsize=(7.0, 2.4 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        ax = axes[row, 0]
        basis = bases[name].detach().cpu().numpy()
        delay = np.arange(len(basis)) / sample_rate
        for coordinate in range(min(dimension, basis.shape[1])):
            ax.plot(delay, basis[:, coordinate], label=rf"$\varphi_{{{coordinate + 1}}}$")
        _panel_label(ax, name)
        ax.set_xlabel(r"Delay, $s$ (s)")
        ax.set_ylabel(r"Basis value")
        ax.grid(alpha=0.25)
        ax.legend(ncol=dimension)
    fig.tight_layout()
    return fig


def plot_principal_angles(angle_table: pd.DataFrame):
    methods = list(angle_table["method"])
    angle_columns = [column for column in angle_table if column.startswith("angle_")]
    values = angle_table[angle_columns].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = np.arange(len(methods))
    width = 0.8 / max(len(angle_columns), 1)
    for index, column in enumerate(angle_columns):
        ax.bar(
            x + (index - (len(angle_columns) - 1) / 2) * width,
            values[:, index],
            width=width,
            label=rf"$\theta_{index + 1}$",
        )
    ax.set_xticks(x, methods, rotation=25, ha="right")
    ax.set_ylabel(r"Principal angle (degrees)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_prefix_reconstructions(
    time: np.ndarray,
    original: np.ndarray,
    reconstructions: dict[int, np.ndarray],
    *,
    method: str,
):
    dimensions = sorted(reconstructions)
    fig, axes = plt.subplots(len(dimensions), 1, figsize=(8.0, 2.1 * len(dimensions)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, dimension in zip(axes, dimensions):
        common = min(len(time), len(original), len(reconstructions[dimension]))
        ax.plot(time[:common], original[:common], color=REFERENCE_COLOR, alpha=0.9, label="Observed")
        ax.plot(
            time[:common],
            reconstructions[dimension][:common],
            color=METHOD_COLORS.get(method, "#1F77B4"),
            label=rf"Reconstruction, $d={dimension}$",
        )
        ax.set_ylabel(r"$x(t)$")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel(r"Time, $t$ (s)")
    fig.tight_layout()
    return fig


def plot_noise_heatmap(
    frame: pd.DataFrame,
    *,
    method: str,
    metric: str,
):
    train_column = "sigma_train" if "sigma_train" in frame else "train_noise"
    test_column = "sigma_test" if "sigma_test" in frame else "test_noise"
    table = frame.loc[frame["method"] == method].pivot(
        index=train_column, columns=test_column, values=metric
    )
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    image = ax.imshow(table.to_numpy(), origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(table.columns)), [f"{v:g}" for v in table.columns])
    ax.set_yticks(np.arange(len(table.index)), [f"{v:g}" for v in table.index])
    ax.set_xlabel(r"Test noise standard deviation, $\sigma_{\mathrm{test}}$")
    ax.set_ylabel(r"Train noise standard deviation, $\sigma_{\mathrm{train}}$")
    for row in range(len(table.index)):
        for column in range(len(table.columns)):
            value = table.iloc[row, column]
            ax.text(column, row, f"{value:.3g}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label=metric.replace("_", " "))
    fig.tight_layout()
    return fig


def plot_metric_by_parameter(
    frame: pd.DataFrame,
    *,
    parameter: str,
    metric: str,
):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for name in _ordered(frame["method"].unique()):
        subset = frame.loc[frame["method"] == name].sort_values(parameter)
        ax.plot(
            subset[parameter],
            subset[metric],
            marker="o",
            color=METHOD_COLORS.get(name),
            linestyle=METHOD_STYLES.get(name, "-"),
            label=name,
        )
    ax.set_xlabel(parameter.replace("_", " "))
    ax.set_ylabel(metric.replace("_", " "))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_training_bands(
    histories: dict[tuple[str, str, int], dict[str, object]],
):
    groups: dict[tuple[str, str], list[np.ndarray]] = {}
    for (architecture, initialization, _), history in histories.items():
        groups.setdefault((architecture, initialization), []).append(
            np.asarray(history["validation_loss"], dtype=float)
        )
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), sharey=True)
    initialization_colors = {
        "SSA": "#0072B2",
        "Orthogonal": "#E69F00",
        "Xavier": "#009E73",
        "Gaussian": "#CC79A7",
    }
    initialization_styles = {"SSA": "-", "Orthogonal": "--", "Xavier": "-.", "Gaussian": ":"}
    for ax, architecture in zip(axes, ("EDED", "EEDD")):
        for initialization in ("SSA", "Orthogonal", "Xavier", "Gaussian"):
            curves = groups.get((architecture, initialization), [])
            if not curves:
                continue
            length = min(map(len, curves))
            matrix = np.stack([curve[:length] for curve in curves])
            mean, std = matrix.mean(0), matrix.std(0)
            epochs = np.arange(1, length + 1)
            color = initialization_colors[initialization]
            ax.plot(
                epochs,
                mean,
                label=initialization,
                color=color,
                linestyle=initialization_styles[initialization],
            )
            ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.12)
        _panel_label(ax, f"SHAPE-{architecture}")
        ax.set_xlabel(r"Training epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(r"Validation loss")
    axes[-1].legend()
    fig.tight_layout()
    return fig
