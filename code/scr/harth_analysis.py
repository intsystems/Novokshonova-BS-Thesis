from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import diagonal_average
from .evaluation import model_outputs
from .experiment import RingExperimentConfig, TrainedMethods
from .generic import TrajectoryDataset
from .ssa import individual_ssa, pooled_ssa_basis, pooled_ssa_coordinates


METHOD_ORDER = (
    "EDED",
    "EEDD",
    "Pooled SSA",
    "Individual SSA",
    "MLP-AE",
    "TCN-AE",
    "Koopman-AE",
    "U-Net",
)
METHOD_COLORS = {
    "EDED": "#1F77B4",
    "EEDD": "#FF7F0E",
    "Pooled SSA": "#2CA02C",
    "Individual SSA": "#D62728",
    "MLP-AE": "#9467BD",
    "TCN-AE": "#17BECF",
    "Koopman-AE": "#E377C2",
    "U-Net": "#BCBD22",
}
REFERENCE_COLOR = "#4C566A"
ACTIVITY_COLORS = (
    "#1F77B4",
    "#FF7F0E",
    "#2CA02C",
    "#D62728",
    "#9467BD",
    "#17BECF",
    "#E377C2",
)


@dataclass
class ClassificationResults:
    summary: pd.DataFrame
    validation_grid: pd.DataFrame
    confusion_matrices: dict[str, np.ndarray]
    classifiers: dict[str, Pipeline]
    selected_dimensions: dict[str, int]
    class_names: list[str]


def _ordered_methods(values: dict[str, object]) -> list[str]:
    return [name for name in METHOD_ORDER if name in values]


def activity_palette(metadata: pd.DataFrame) -> dict[str, str]:
    activities = list(dict.fromkeys(metadata["activity"].astype(str)))
    return {
        activity: ACTIVITY_COLORS[index % len(ACTIVITY_COLORS)]
        for index, activity in enumerate(activities)
    }


def select_activity_examples(
    metadata: pd.DataFrame,
    *,
    per_activity: int,
    activities: list[str] | tuple[str, ...] | None = None,
) -> list[int]:
    """Deterministically prefer different subjects within every activity."""
    available = list(dict.fromkeys(metadata["activity"].astype(str)))
    selected_activities = available if activities is None else list(activities)
    selected: list[int] = []
    for activity in selected_activities:
        candidates = metadata.index[metadata["activity"].astype(str) == activity].tolist()
        distinct: list[int] = []
        seen_subjects: set[object] = set()
        for index in candidates:
            subject = metadata.loc[index, "subject"]
            if subject not in seen_subjects:
                distinct.append(int(index))
                seen_subjects.add(subject)
            if len(distinct) == per_activity:
                break
        if len(distinct) < per_activity:
            distinct.extend(
                int(index)
                for index in candidates
                if int(index) not in distinct
            )
        selected.extend(distinct[:per_activity])
    return selected


def _shade(base_color: str, position: int, count: int) -> tuple[float, float, float]:
    rgb = np.asarray(to_rgb(base_color))
    if count <= 1:
        return tuple(rgb)
    amount = np.linspace(0.48, 0.0, count)[position]
    return tuple(rgb + (1.0 - rgb) * amount)


def plot_dimension_curves(curves: dict[str, dict[str, np.ndarray]]):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for ax, split in zip(axes, ("validation", "test")):
        for name in _ordered_methods(curves):
            values = np.asarray(curves[name][split])
            dimensions = np.arange(1, len(values) + 1)
            ax.plot(
                dimensions,
                values,
                color=METHOD_COLORS[name],
                linewidth=1.8,
                marker="o",
                markersize=3.5,
                label=name,
            )
        ax.set(title=split.capitalize(), xlabel="Latent dimension $d$")
        ax.set_yscale("log")
        ax.grid(alpha=0.22)
    axes[0].set_ylabel("Relative reconstruction error")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(bottom=0.23, wspace=0.08)
    return fig


def plot_all_method_phase_spaces(
    latents: dict[str, torch.Tensor],
    metadata: pd.DataFrame,
    selected_dimensions: dict[str, int],
    *,
    trajectories_per_activity: int = 1,
):
    indices = select_activity_examples(
        metadata, per_activity=trajectories_per_activity
    )
    methods = _ordered_methods(latents)
    rows = int(np.ceil(len(methods) / 2))
    fig = plt.figure(figsize=(13, 4.8 * rows))
    palette = activity_palette(metadata)
    for panel, name in enumerate(methods, 1):
        ax = fig.add_subplot(rows, 2, panel, projection="3d")
        values = latents[name]
        if values.shape[1] < 3:
            ax.text2D(0.25, 0.5, "Fewer than three coordinates", transform=ax.transAxes)
        else:
            shown: set[str] = set()
            for index in indices:
                activity = str(metadata.loc[index, "activity"])
                trajectory = values[index, :3].detach().cpu().numpy()
                ax.plot(
                    *trajectory,
                    color=palette[activity],
                    linewidth=1.15,
                    label=activity if activity not in shown else None,
                )
                shown.add(activity)
        ax.set(
            title=f"{name} ($d={selected_dimensions[name]}$)",
            xlabel="$z_1$",
            ylabel="$z_2$",
            zlabel="$z_3$",
        )
        ax.view_init(elev=22, azim=-55)
    if fig.axes:
        fig.axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_shape_phase_spaces(
    latents: dict[str, torch.Tensor],
    metadata: pd.DataFrame,
    *,
    methods: tuple[str, ...] = ("EDED", "EEDD"),
    trajectories_per_activity: int = 3,
):
    """Static common-space view: hue is activity, shade is an object."""
    indices = select_activity_examples(metadata, per_activity=trajectories_per_activity)
    palette = activity_palette(metadata)
    fig = plt.figure(figsize=(13, 5.6))
    for panel, name in enumerate(methods, 1):
        ax = fig.add_subplot(1, len(methods), panel, projection="3d")
        shown: set[str] = set()
        class_position: dict[str, int] = {}
        for index in indices:
            activity = str(metadata.loc[index, "activity"])
            position = class_position.get(activity, 0)
            class_position[activity] = position + 1
            trajectory = latents[name][index, :3].detach().cpu().numpy()
            ax.plot(
                *trajectory,
                color=_shade(palette[activity], position, trajectories_per_activity),
                linewidth=1.2,
                alpha=0.95,
                label=activity if activity not in shown else None,
            )
            shown.add(activity)
        ax.set(title=name, xlabel="$z_1$", ylabel="$z_2$", zlabel="$z_3$")
        ax.view_init(elev=22, azim=-55)
    fig.axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return fig, indices


def interactive_shape_phase_spaces(
    latents: dict[str, torch.Tensor],
    metadata: pd.DataFrame,
    *,
    indices: list[int],
    methods: tuple[str, ...] = ("EDED", "EEDD"),
):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    palette = activity_palette(metadata)
    counts = metadata.loc[indices, "activity"].astype(str).value_counts().to_dict()
    positions: dict[str, int] = {}
    fig = make_subplots(
        rows=1,
        cols=len(methods),
        specs=[[{"type": "scene"} for _ in methods]],
        subplot_titles=list(methods),
    )
    for panel, name in enumerate(methods, 1):
        positions.clear()
        for index in indices:
            row = metadata.loc[index]
            activity = str(row["activity"])
            position = positions.get(activity, 0)
            positions[activity] = position + 1
            color = _shade(palette[activity], position, counts[activity])
            rgb = f"rgb({int(255*color[0])},{int(255*color[1])},{int(255*color[2])})"
            trajectory = latents[name][index, :3].detach().cpu().numpy()
            fig.add_trace(
                go.Scatter3d(
                    x=trajectory[0],
                    y=trajectory[1],
                    z=trajectory[2],
                    mode="lines",
                    line={"color": rgb, "width": 4},
                    name=activity,
                    legendgroup=activity,
                    showlegend=panel == 1 and position == 0,
                    customdata=np.full(
                        (trajectory.shape[1], 2),
                        [int(row["subject"]), int(index)],
                    ),
                    hovertemplate=(
                        f"activity={activity}<br>subject=%{{customdata[0]}}"
                        "<br>fragment=%{customdata[1]}<extra></extra>"
                    ),
                ),
                row=1,
                col=panel,
            )
    scene = {
        "xaxis_title": "z1",
        "yaxis_title": "z2",
        "zaxis_title": "z3",
        "aspectmode": "data",
        "camera": {"eye": {"x": 1.45, "y": 1.45, "z": 0.9}},
    }
    layout = {
        f"scene{'' if index == 1 else index}": scene
        for index in range(1, len(methods) + 1)
    }
    fig.update_layout(height=650, legend_title_text="Activity", **layout)
    return fig


@torch.no_grad()
def extract_fixed_dimension_test_latents(
    data: TrajectoryDataset,
    trained: TrainedMethods,
    *,
    dimension: int,
    device: torch.device | str,
) -> dict[str, torch.Tensor]:
    """Build directly comparable d-dimensional test trajectories."""
    latents: dict[str, torch.Tensor] = {}
    for name, model in trained.proposed.items():
        latents[name] = model_outputs(model, data.test.hankel, device=device)["latent"][:, :dimension]
    for name, models in trained.neural.items():
        if dimension not in models:
            raise ValueError(f"{name} has no model for d={dimension}")
        latents[name] = model_outputs(
            models[dimension], data.test.hankel, device=device
        )["latent"]
    basis = pooled_ssa_basis(data.train.hankel, dimension)
    latents["Pooled SSA"] = pooled_ssa_coordinates(data.test.hankel, basis)
    latents["Individual SSA"] = individual_ssa(data.test.hankel, dimension)[1]
    return latents


@torch.no_grad()
def extract_latents_by_split(
    data: TrajectoryDataset,
    trained: TrainedMethods,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
) -> dict[str, dict[int, dict[str, torch.Tensor]]]:
    """Return every method, latent dimension and split for linear probing."""
    splits = {
        "train": data.train.hankel,
        "validation": data.validation.hankel,
        "test": data.test.hankel,
    }
    result: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for name, model in trained.proposed.items():
        full = {
            split: model_outputs(model, hankel, device=device)["latent"]
            for split, hankel in splits.items()
        }
        result[name] = {
            dimension: {
                split: latent[:, :dimension]
                for split, latent in full.items()
            }
            for dimension in range(1, config.d_max + 1)
        }
    for name, models in trained.neural.items():
        result[name] = {
            dimension: {
                split: model_outputs(model, hankel, device=device)["latent"]
                for split, hankel in splits.items()
            }
            for dimension, model in sorted(models.items())
        }

    pooled_basis = pooled_ssa_basis(data.train.hankel, config.d_max)
    pooled = {
        split: pooled_ssa_coordinates(hankel, pooled_basis)
        for split, hankel in splits.items()
    }
    result["Pooled SSA"] = {
        dimension: {
            split: latent[:, :dimension]
            for split, latent in pooled.items()
        }
        for dimension in range(1, config.d_max + 1)
    }
    individual = {
        split: individual_ssa(hankel, config.d_max)[1]
        for split, hankel in splits.items()
    }
    result["Individual SSA"] = {
        dimension: {
            split: latent[:, :dimension]
            for split, latent in individual.items()
        }
        for dimension in range(1, config.d_max + 1)
    }
    return result


def trajectory_features(latent: torch.Tensor) -> np.ndarray:
    """Fixed-length summaries of a phase trajectory [object, coordinate, time]."""
    values = latent.detach().cpu().double().numpy()
    first_difference = np.diff(values, axis=2)
    coordinate_features = [
        values.mean(axis=2),
        values.std(axis=2),
        np.sqrt(np.mean(values**2, axis=2)),
        values.min(axis=2),
        values.max(axis=2),
        np.quantile(values, 0.25, axis=2),
        np.quantile(values, 0.50, axis=2),
        np.quantile(values, 0.75, axis=2),
        np.abs(first_difference).mean(axis=2),
        first_difference.std(axis=2),
    ]
    centered = values - values.mean(axis=2, keepdims=True)
    covariance = np.einsum("bdt,bet->bde", centered, centered) / max(values.shape[2] - 1, 1)
    upper = np.triu_indices(values.shape[1])
    covariance_features = covariance[:, upper[0], upper[1]]
    speed = np.linalg.norm(first_difference, axis=1)
    speed_features = np.column_stack([speed.mean(1), speed.std(1), speed.max(1)])
    return np.column_stack([*coordinate_features, covariance_features, speed_features])


def evaluate_activity_probe(
    latents: dict[str, dict[int, dict[str, torch.Tensor]]],
    metadata: dict[str, pd.DataFrame],
    *,
    fixed_dimensions: dict[str, int],
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> ClassificationResults:
    """Tune only probe regularization; dimensions come from reconstruction."""
    labels = {
        split: frame["activity"].astype(str).to_numpy()
        for split, frame in metadata.items()
    }
    label_sets = {split: set(values) for split, values in labels.items()}
    class_names = [
        label
        for label in dict.fromkeys(labels["train"])
        if all(label in label_sets[split] for split in ("validation", "test"))
    ]
    if len(class_names) < 2:
        raise ValueError("classification requires at least two classes shared by all splits")
    masks = {
        split: np.isin(values, class_names)
        for split, values in labels.items()
    }
    rows: list[dict[str, object]] = []
    grid_rows: list[dict[str, object]] = []
    matrices: dict[str, np.ndarray] = {}
    classifiers: dict[str, Pipeline] = {}
    selected_dimensions: dict[str, int] = {}
    for method in _ordered_methods(latents):
        if method not in fixed_dimensions:
            raise KeyError(f"no reconstruction-selected dimension for {method}")
        dimension = int(fixed_dimensions[method])
        if dimension not in latents[method]:
            raise ValueError(f"{method} has no latent representation for d={dimension}")
        split_latents = latents[method][dimension]
        train_x = trajectory_features(split_latents["train"])[masks["train"]]
        validation_x = trajectory_features(
            split_latents["validation"]
        )[masks["validation"]]
        best: tuple[float, float] | None = None
        for c_value in c_values:
            classifier = Pipeline(
                [
                    ("scale", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=c_value,
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=seed,
                        ),
                    ),
                ]
            )
            classifier.fit(train_x, labels["train"][masks["train"]])
            prediction = classifier.predict(validation_x)
            score = f1_score(
                labels["validation"][masks["validation"]],
                prediction,
                labels=class_names,
                average="macro",
                zero_division=0,
            )
            grid_rows.append(
                {
                    "method": method,
                    "dimension": dimension,
                    "C": c_value,
                    "validation_macro_f1": score,
                }
            )
            candidate = (float(score), -float(c_value))
            if best is None or candidate > best:
                best = candidate
        assert best is not None
        validation_score, negative_c = best
        c_value = -negative_c
        train_validation_x = np.vstack(
            [
                trajectory_features(
                    latents[method][dimension]["train"]
                )[masks["train"]],
                trajectory_features(
                    latents[method][dimension]["validation"]
                )[masks["validation"]],
            ]
        )
        train_validation_y = np.concatenate(
            [
                labels["train"][masks["train"]],
                labels["validation"][masks["validation"]],
            ]
        )
        test_x = trajectory_features(
            latents[method][dimension]["test"]
        )[masks["test"]]
        classifier = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=c_value,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        classifier.fit(train_validation_x, train_validation_y)
        prediction = classifier.predict(test_x)
        rows.append(
            {
                "method": method,
                "selected_d": dimension,
                "C": c_value,
                "validation_macro_f1": validation_score,
                "test_accuracy": accuracy_score(
                    labels["test"][masks["test"]], prediction
                ),
                "test_balanced_accuracy": balanced_accuracy_score(
                    labels["test"][masks["test"]], prediction
                ),
                "test_macro_f1": f1_score(
                    labels["test"][masks["test"]],
                    prediction,
                    labels=class_names,
                    average="macro",
                    zero_division=0,
                ),
            }
        )
        matrices[method] = confusion_matrix(
            labels["test"][masks["test"]],
            prediction,
            labels=class_names,
            normalize="true",
        )
        classifiers[method] = classifier
        selected_dimensions[method] = dimension
    return ClassificationResults(
        summary=pd.DataFrame(rows),
        validation_grid=pd.DataFrame(grid_rows),
        confusion_matrices=matrices,
        classifiers=classifiers,
        selected_dimensions=selected_dimensions,
        class_names=class_names,
    )


def save_activity_probes(results: ClassificationResults, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for method, classifier in results.classifiers.items():
        payload = {
            "classifier": classifier,
            "latent_dimension": results.selected_dimensions[method],
            "class_names": results.class_names,
            "feature_version": 1,
        }
        joblib.dump(payload, directory / f"activity_probe_{method.lower().replace(' ', '_')}.joblib")


def plot_classification_scores(summary: pd.DataFrame):
    ordered = summary.set_index("method").loc[
        [name for name in METHOD_ORDER if name in set(summary["method"])]
    ].reset_index()
    y = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.scatter(ordered["test_accuracy"], y - 0.12, marker="o", s=45, label="Accuracy")
    ax.scatter(ordered["test_macro_f1"], y + 0.12, marker="s", s=42, label="Macro F1")
    ax.set_yticks(y, ordered["method"])
    ax.set(xlabel="Test score", xlim=(0.0, 1.02))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.22)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_shape_confusion_matrices(results: ClassificationResults):
    methods = [name for name in ("EDED", "EEDD") if name in results.confusion_matrices]
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2 * len(methods), 5.4), squeeze=False)
    for ax, name in zip(axes[0], methods):
        image = ax.imshow(results.confusion_matrices[name], vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set(
            title=f"{name} ($d={results.selected_dimensions[name]}$)",
            xlabel="Predicted activity",
            ylabel="True activity",
        )
        ax.set_xticks(range(len(results.class_names)), results.class_names, rotation=45, ha="right")
        ax.set_yticks(range(len(results.class_names)), results.class_names)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_method_reconstructions(
    data: TrajectoryDataset,
    reconstructions: dict[str, torch.Tensor],
    metadata: pd.DataFrame,
    *,
    object_index: int,
):
    methods = _ordered_methods(reconstructions)
    rows = int(np.ceil(len(methods) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(13, 3.1 * rows), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(-1)
    activity = str(metadata.loc[object_index, "activity"])
    for ax, name in zip(axes, methods):
        signal = diagonal_average(reconstructions[name], data.step) + data.train_mean
        length = signal.shape[1]
        time = torch.arange(length) / data.sample_rate
        ax.plot(
            time,
            data.test.raw[object_index, :length],
            color=REFERENCE_COLOR,
            linewidth=1.35,
            alpha=0.8,
            label="Original",
        )
        ax.plot(
            time,
            signal[object_index],
            color=METHOD_COLORS[name],
            linewidth=1.45,
            label="Reconstruction",
        )
        ax.set_title(name)
        ax.grid(alpha=0.18)
    for ax in axes[len(methods):]:
        ax.axis("off")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes[-2:]:
        ax.set_xlabel("Time, s")
    fig.suptitle(f"HARTH test fragment: {activity}")
    fig.tight_layout()
    return fig


@torch.no_grad()
def plot_prefix_reconstructions(
    data: TrajectoryDataset,
    model: torch.nn.Module,
    *,
    method_name: str,
    device: torch.device | str,
    object_index: int,
    max_dimension: int = 8,
    columns: int = 3,
):
    original_device = next(model.parameters()).device
    model.eval().to(device)
    output = model(data.test.hankel[object_index : object_index + 1].to(device))
    latent = output["latent"]
    maximum = min(max_dimension, latent.shape[1])
    reconstructed = []
    for dimension in range(1, maximum + 1):
        hankel = model.decode_latent(latent, dimension).detach().cpu()
        reconstructed.append(diagonal_average(hankel, data.step)[0] + data.train_mean)
    length = len(reconstructed[0])
    original = data.test.raw[object_index, :length]
    time = torch.arange(length) / data.sample_rate
    rows = int(np.ceil(maximum / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.5 * columns, 2.8 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).reshape(-1)
    for dimension, (ax, prediction) in enumerate(zip(axes, reconstructed), 1):
        ax.plot(time, original, color=REFERENCE_COLOR, linewidth=1.35, alpha=0.8, label="Original")
        ax.plot(time, prediction, color=METHOD_COLORS[method_name], linewidth=1.55, label="Reconstruction")
        ax.set_title(f"First {dimension} component{'s' if dimension > 1 else ''}")
        ax.grid(alpha=0.18)
    for ax in axes[maximum:]:
        ax.axis("off")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes[-columns:]:
        ax.set_xlabel("Time, s")
    fig.suptitle(f"{method_name}: nested reconstruction")
    fig.tight_layout()
    model.to(original_device)
    return fig
