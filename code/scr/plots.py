from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt

from .data import RingDataset, diagonal_average


COLORS = {
    "EDED": "#1f77b4",
    "EEDD": "#ff7f0e",
    "MLP-AE": "#2ca02c",
    "U-Net": "#17becf",
    "TCN-AE": "#d62728",
    "Koopman-AE": "#9467bd",
    "Pooled SSA": "#8c564b",
    "Individual SSA": "#7f7f7f",
}


def save_figure(fig, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=220, bbox_inches="tight")


def plot_signal_examples(data: RingDataset, n_objects: int = 4):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for index in range(min(n_objects, len(data.train.raw))):
        ax.plot(data.time, data.train.raw[index], linewidth=1.2, label=f"object {index}")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("$x(t)$")
    ax.set_title("Training signals")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_training_curves(histories: dict[str, object], neural_dimension: int = 3):
    names = ("EDED", "EEDD", "MLP-AE", "U-Net", "TCN-AE", "Koopman-AE")
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=False)
    for ax, name in zip(axes.flat, names):
        history = histories[name]
        if isinstance(history, dict) and neural_dimension in history:
            history = history[neural_dimension]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        ax.plot(epochs, history["train_loss"], label="train")
        ax.plot(epochs, history["validation_loss"], label="validation")
        ax.axvline(history["best_epoch"], color="black", linestyle=":", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    fig.suptitle(f"Training curves (neural baselines: $d={neural_dimension}$)")
    fig.tight_layout()
    return fig


def plot_dimension_curves(
    curves: dict[str, dict[str, np.ndarray]],
    true_dimension: int | None = 3,
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, split in zip(axes, ("validation", "test")):
        for name, split_curves in curves.items():
            values = np.asarray(split_curves[split])
            dimensions = np.arange(1, len(values) + 1)
            ax.plot(
                dimensions,
                values,
                marker="o",
                linewidth=1.8,
                color=COLORS[name],
                label=name,
            )
        if true_dimension is not None:
            ax.axvline(
                true_dimension,
                color="black",
                linestyle=":",
                label=f"true $d={true_dimension}$",
            )
        ax.set_title(split.capitalize())
        ax.set_xlabel("Latent dimension $d$")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Relative reconstruction error")
    handles, labels = axes[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=4)
    fig.subplots_adjust(bottom=0.22)
    return fig


def _plot_trajectory(ax, states: torch.Tensor, indices: list[int], title: str) -> None:
    palette = plt.get_cmap("tab10")
    for object_index in indices:
        trajectory = states[object_index].detach().cpu().numpy()
        color = palette(object_index % 10)
        ax.plot(*trajectory, color=color, linewidth=1.2)
        ax.scatter(*trajectory[:, 0], color=color, s=12)
    ax.set_title(title)
    ax.set_xlabel("$y_1$")
    ax.set_ylabel("$y_2$")
    ax.set_zlabel("$y_3$")


def plot_phase_spaces(
    true_states: torch.Tensor,
    aligned_states: dict[str, torch.Tensor],
    *,
    n_objects: int = 6,
):
    panels = {"True states": true_states, **aligned_states}
    indices = list(range(min(n_objects, true_states.shape[0])))
    rows = int(np.ceil(len(panels) / 2))
    fig = plt.figure(figsize=(13, 5 * rows))
    for panel_index, (name, values) in enumerate(panels.items(), start=1):
        ax = fig.add_subplot(rows, 2, panel_index, projection="3d")
        _plot_trajectory(ax, values, indices, name)
    fig.suptitle("Test trajectories after one train-fitted affine alignment", y=0.995)
    fig.tight_layout()
    return fig


def interactive_phase_spaces(
    true_states: torch.Tensor,
    aligned_states: dict[str, torch.Tensor],
    *,
    n_objects: int = 6,
):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    panels = {"True states": true_states, **aligned_states}
    rows = int(np.ceil(len(panels) / 2))
    fig = make_subplots(
        rows=rows,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}] for _ in range(rows)],
        subplot_titles=list(panels),
    )
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for panel_index, (_, values) in enumerate(panels.items()):
        row, col = divmod(panel_index, 2)
        for object_index in range(min(n_objects, values.shape[0])):
            trajectory = values[object_index].detach().cpu().numpy()
            fig.add_trace(
                go.Scatter3d(
                    x=trajectory[0],
                    y=trajectory[1],
                    z=trajectory[2],
                    mode="lines",
                    line={"width": 4, "color": colors[object_index % len(colors)]},
                    name=f"object {object_index}",
                    showlegend=panel_index == 0,
                ),
                row=row + 1,
                col=col + 1,
            )
    scene = {
        "xaxis_title": "$y_1$",
        "yaxis_title": "$y_2$",
        "zaxis_title": "$y_3$",
        "aspectmode": "data",
    }
    layout = {
        f"scene{'' if index == 1 else index}": scene
        for index in range(1, len(panels) + 1)
    }
    fig.update_layout(height=470 * rows, **layout)
    return fig


def plot_bases(
    common_bases: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    dimension: int = 3,
):
    fig, axes = plt.subplots(1, len(common_bases), figsize=(5 * len(common_bases), 4), sharey=True)
    if len(common_bases) == 1:
        axes = [axes]
    for ax, (name, basis) in zip(axes, common_bases.items()):
        delay = np.arange(basis.shape[0]) / sample_rate
        for coordinate in range(dimension):
            ax.plot(delay, basis[:, coordinate], label=f"component {coordinate + 1}")
        ax.set_title(name)
        ax.set_xlabel("Delay, s")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Basis value")
    axes[0].legend()
    fig.suptitle("Learned common linear components")
    fig.tight_layout()
    return fig


def plot_reconstructions(
    data: RingDataset,
    reconstructions: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    object_index: int = 0,
):
    rows = int(np.ceil(len(reconstructions) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 3.5 * rows), sharex=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, (name, hankel) in zip(axes, reconstructions.items()):
        signal = diagonal_average(hankel, data.step) + data.train_mean
        length = signal.shape[1]
        time = torch.arange(length) / sample_rate
        ax.plot(time, data.test.raw[object_index, :length], color="black", linewidth=2, label="original")
        ax.plot(time, signal[object_index], color=COLORS[name], linewidth=1.2, label="reconstruction")
        ax.set_title(name)
        ax.grid(alpha=0.25)
        ax.legend()
    for ax in axes[len(reconstructions):]:
        ax.axis("off")
    axes[0].set_ylabel("$x(t)$")
    for ax in axes[-2:]:
        ax.set_xlabel("Time, s")
    fig.suptitle("Reconstruction of one test object")
    fig.tight_layout()
    return fig


def plot_noise_robustness(metrics):
    """Clean-signal reconstruction and coordinate recovery versus noise."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for method, frame in metrics.groupby("method", sort=False):
        frame = frame.sort_values("noise_std")
        style = "--" if "SSA" in method else "-"
        axes[0].plot(
            frame["noise_std"],
            frame["clean_reconstruction_error"],
            marker="o",
            linestyle=style,
            color=COLORS[method],
            label=method,
        )
        axes[1].plot(
            frame["noise_std"],
            frame["state_R2"],
            marker="o",
            linestyle=style,
            color=COLORS[method],
            label=method,
        )
    axes[0].set_xlabel("Noise standard deviation $\\sigma$")
    axes[0].set_ylabel("Relative error to the clean signal")
    axes[0].set_yscale("log")
    axes[0].set_title("Denoising reconstruction")
    axes[1].set_xlabel("Noise standard deviation $\\sigma$")
    axes[1].set_ylabel("Test $R^2$ of the aligned state")
    axes[1].set_title("Recovery of the true phase coordinates")
    for ax in axes:
        ax.grid(alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.subplots_adjust(bottom=0.25)
    return fig


def plot_high_noise_reconstruction(
    data: RingDataset,
    clean_hankel: torch.Tensor,
    reconstructions: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    object_index: int = 0,
):
    """Compare noisy input, latent reconstruction and the clean target."""
    rows = int(np.ceil(len(reconstructions) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 3.5 * rows), sharex=True)
    axes = np.asarray(axes).reshape(-1)
    clean_signal = diagonal_average(clean_hankel, data.step) + data.train_mean
    for ax, (name, hankel) in zip(axes, reconstructions.items()):
        reconstructed = diagonal_average(hankel, data.step) + data.train_mean
        length = reconstructed.shape[1]
        time = torch.arange(length) / sample_rate
        ax.plot(
            time,
            data.test.raw[object_index, :length],
            color="#bdbdbd",
            linewidth=0.9,
            label="noisy input",
        )
        ax.plot(
            time,
            clean_signal[object_index, :length],
            color="black",
            linewidth=1.8,
            label="clean target",
        )
        ax.plot(
            time,
            reconstructed[object_index],
            color=COLORS[name],
            linewidth=1.2,
            label="reconstruction",
        )
        ax.set_title(name)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in axes[len(reconstructions):]:
        ax.axis("off")
    for ax in axes[-2:]:
        ax.set_xlabel("Time, s")
    fig.suptitle("Reconstruction at the highest noise level")
    fig.tight_layout()
    return fig


def _history_matrix(histories, architecture, strategy, key):
    series = [
        np.asarray(history[key], dtype=float)
        for (current_architecture, current_strategy, _), history
        in histories.items()
        if current_architecture == architecture and current_strategy == strategy
    ]
    width = max(map(len, series))
    matrix = np.full((len(series), width), np.nan)
    for row, values in enumerate(series):
        matrix[row, : len(values)] = values
    return matrix


def plot_initialization_learning_curves(histories):
    strategies = ("SSA", "Orthogonal", "Xavier", "Gaussian")
    palette = dict(zip(strategies, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, architecture in zip(axes, ("EDED", "EEDD")):
        for strategy in strategies:
            matrix = _history_matrix(
                histories, architecture, strategy, "validation_loss"
            )
            epochs = np.arange(1, matrix.shape[1] + 1)
            mean = np.nanmean(matrix, axis=0)
            std = np.nanstd(matrix, axis=0)
            ax.plot(epochs, mean, color=palette[strategy], label=strategy)
            ax.fill_between(
                epochs,
                np.maximum(mean - std, 1e-12),
                mean + std,
                color=palette[strategy],
                alpha=0.16,
            )
        ax.set_title(architecture)
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Validation loss, mean $\\pm$ standard deviation")
    axes[1].legend()
    fig.tight_layout()
    return fig


def plot_initialization_test_errors(runs):
    strategies = ("SSA", "Orthogonal", "Xavier", "Gaussian")
    architectures = ("EDED", "EEDD")
    x = np.arange(len(strategies))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, architecture in enumerate(architectures):
        frame = runs[runs["architecture"] == architecture]
        means = [
            frame.loc[frame["initialization"] == strategy, "test_error_d3"].mean()
            for strategy in strategies
        ]
        stds = [
            frame.loc[frame["initialization"] == strategy, "test_error_d3"].std()
            for strategy in strategies
        ]
        offset = (index - 0.5) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            color=COLORS[architecture],
            alpha=0.8,
            label=architecture,
        )
    ax.set_xticks(x, strategies)
    ax.set_ylabel("Relative test reconstruction error at $d=3$")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig


@torch.no_grad()
def plot_prefix_reconstructions(
    data,
    model,
    *,
    method_name: str,
    device: torch.device | str,
    object_index: int = 0,
    max_dimension: int | None = None,
    columns: int = 4,
):
    """Show the original series followed by every ordered prefix reconstruction."""
    model.eval().to(device)
    output = model(data.test.hankel[object_index : object_index + 1].to(device))
    latent = output["latent"]
    available = latent.shape[1]
    maximum = available if max_dimension is None else min(max_dimension, available)
    reconstructions = []
    for dimension in range(1, maximum + 1):
        hankel = model.decode_latent(latent, dimension).detach().cpu()
        reconstructions.append(diagonal_average(hankel, data.step)[0] + data.train_mean)
    length = len(reconstructions[0])
    original = data.test.raw[object_index, :length]
    time = torch.arange(length) / data.sample_rate
    panel_count = maximum + 1
    rows = int(np.ceil(panel_count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.6 * rows), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(-1)
    axes[0].plot(time, original, color="black", linewidth=1.1)
    axes[0].set_title("Original")
    for dimension, (ax, reconstruction) in enumerate(zip(axes[1:], reconstructions), 1):
        ax.plot(time, original, color="#c7c7c7", linewidth=0.8, label="original")
        ax.plot(time, reconstruction, color=COLORS[method_name], linewidth=1.0, label="reconstruction")
        ax.set_title(f"First {dimension} component{'s' if dimension > 1 else ''}")
        ax.grid(alpha=0.2)
    for ax in axes[panel_count:]:
        ax.axis("off")
    axes[1].legend(fontsize=8)
    for ax in axes[-columns:]:
        ax.set_xlabel("Time, s")
    fig.suptitle(f"{method_name}: nested reconstructions of one HARTH fragment")
    fig.tight_layout()
    return fig


def plot_lifted_channels(data, *, object_index: int = 0, n_channels: int = 6):
    count = min(n_channels, data.observed_dim)
    fig, axes = plt.subplots(count, 1, figsize=(11, 1.8 * count), sharex=True)
    axes = np.atleast_1d(axes)
    for channel, ax in enumerate(axes):
        ax.plot(data.time, data.train.raw[object_index, channel], linewidth=1.1)
        ax.set_ylabel(f"$x_{{{channel + 1}}}$")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time, s")
    fig.suptitle(f"Observed channels of one object ($p={data.observed_dim}$)")
    fig.tight_layout()
    return fig


def plot_mixing_matrix(mixing_matrix: torch.Tensor):
    fig, ax = plt.subplots(figsize=(5.5, 6))
    image = ax.imshow(mixing_matrix.detach().cpu().numpy(), aspect="auto", cmap="coolwarm")
    ax.set_xlabel("Hidden coordinate")
    ax.set_ylabel("Observed channel")
    ax.set_xticks(range(3), ["$y_1$", "$y_2$", "$y_3$"])
    ax.set_title("Shared linear observation matrix $A$")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_block_bases(
    common_bases: dict[str, torch.Tensor],
    *,
    observed_dim: int,
    window_length: int,
    dimension: int = 3,
):
    methods = list(common_bases)
    fig, axes = plt.subplots(
        len(methods), dimension, figsize=(4 * dimension, 3.2 * len(methods)),
        squeeze=False,
    )
    for row, (name, basis) in enumerate(common_bases.items()):
        values = basis[:, :dimension].reshape(window_length, observed_dim, dimension)
        for coordinate in range(dimension):
            ax = axes[row, coordinate]
            image = ax.imshow(
                values[:, :, coordinate].T,
                aspect="auto",
                origin="lower",
                cmap="coolwarm",
            )
            ax.set_title(f"{name}: component {coordinate + 1}")
            ax.set_xlabel("Lag index")
            ax.set_ylabel("Channel")
            fig.colorbar(image, ax=ax, shrink=0.75)
    fig.suptitle("Common block-Hankel components", y=1.01)
    fig.tight_layout()
    return fig


def plot_lifted_reconstructions(
    data,
    reconstructions: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    object_index: int = 0,
    channels: tuple[int, ...] = (0, 1, 2),
):
    from .lifted import block_diagonal_average

    methods = list(reconstructions)
    fig, axes = plt.subplots(
        len(methods), len(channels),
        figsize=(4.8 * len(channels), 2.6 * len(methods)),
        sharex=True,
        squeeze=False,
    )
    for row, (name, hankel) in enumerate(reconstructions.items()):
        reconstructed = block_diagonal_average(
            hankel,
            observed_dim=data.observed_dim,
            window_length=data.window_length,
            step=data.step,
        ) + data.train_mean
        length = reconstructed.shape[-1]
        time = torch.arange(length) / sample_rate
        for column, channel in enumerate(channels):
            ax = axes[row, column]
            ax.plot(
                time,
                data.test.raw[object_index, channel, :length],
                color="black",
                linewidth=1.8,
                label="original",
            )
            ax.plot(
                time,
                reconstructed[object_index, channel],
                color=COLORS[name],
                linewidth=1.0,
                label="reconstruction",
            )
            if row == 0:
                ax.set_title(f"Channel {channel + 1}")
            if column == 0:
                ax.set_ylabel(name)
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time, s")
    fig.suptitle("Rank-three reconstruction of high-dimensional observations", y=0.995)
    fig.tight_layout()
    return fig
