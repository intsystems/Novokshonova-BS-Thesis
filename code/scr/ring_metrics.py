from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.manifold import trustworthiness


@dataclass(frozen=True)
class DimensionSelection:
    selected_dimension: int | None
    threshold: float
    e0: float
    e_min: float
    eta: np.ndarray
    status: str


def weighted_relative_error_per_object(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    if target.shape != reconstruction.shape:
        raise ValueError("target and reconstruction shapes differ")
    squared_error = (target - reconstruction).square()
    squared_target = target.square()
    if weights is not None:
        if weights.ndim != 1 or len(weights) != target.shape[1]:
            raise ValueError("weights must match the lag dimension")
        weight = weights.to(target)[None, :, None]
        squared_error = squared_error * weight
        squared_target = squared_target * weight
    numerator = squared_error.sum(dim=(1, 2))
    denominator = squared_target.sum(dim=(1, 2))
    return numerator / (denominator + eps)


def mean_relative_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> float:
    return float(
        weighted_relative_error_per_object(
            target, reconstruction, weights=weights, eps=eps
        ).mean()
    )


def zero_reconstruction_error(
    target: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> float:
    return mean_relative_error(
        target, torch.zeros_like(target), weights=weights, eps=eps
    )


def quality_fraction(errors: np.ndarray, e0: float) -> tuple[np.ndarray, float]:
    values = np.asarray(errors, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("errors must be a non-empty vector")
    if not np.all(np.isfinite(values)) or not np.isfinite(e0):
        raise ValueError("errors and e0 must be finite")
    e_min = float(np.min(values))
    denominator = float(e0 - e_min)
    if denominator <= 0.0:
        return np.zeros_like(values), e_min
    return (e0 - values) / denominator, e_min


def select_dimension_by_quality(
    errors: np.ndarray,
    *,
    e0: float,
    threshold: float = 0.99,
    improvement_tolerance: float = 1e-8,
) -> DimensionSelection:
    """Select the first actual prefix reaching the requested improvement.

    The input curve is never monotonized. If improvement over the zero
    reconstruction is negligible or the threshold is not reached, no positive
    dimension is silently fabricated.
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must lie in (0, 1]")
    eta, e_min = quality_fraction(errors, e0)
    improvement = e0 - e_min
    scale = max(abs(e0), 1.0)
    if improvement <= improvement_tolerance * scale:
        return DimensionSelection(
            None, threshold, float(e0), e_min, eta, "no_substantial_improvement"
        )
    candidates = np.flatnonzero(eta >= threshold)
    if len(candidates) == 0:
        return DimensionSelection(
            None, threshold, float(e0), e_min, eta, "threshold_not_reached"
        )
    return DimensionSelection(
        int(candidates[0] + 1), threshold, float(e0), e_min, eta, "ok"
    )


def selection_table(
    validation_curves: dict[str, np.ndarray],
    e0_by_method: dict[str, float] | float,
    thresholds: tuple[float, ...],
    *,
    improvement_tolerance: float = 1e-8,
) -> pd.DataFrame:
    rows = []
    for method, curve in validation_curves.items():
        e0 = (
            float(e0_by_method[method])
            if isinstance(e0_by_method, dict)
            else float(e0_by_method)
        )
        for threshold in thresholds:
            selection = select_dimension_by_quality(
                curve,
                e0=e0,
                threshold=threshold,
                improvement_tolerance=improvement_tolerance,
            )
            selected = selection.selected_dimension
            rows.append(
                {
                    "method": method,
                    "threshold": threshold,
                    "selected_d": selected,
                    "validation_error_selected": (
                        np.nan if selected is None else float(curve[selected - 1])
                    ),
                    "e0": e0,
                    "e_min": selection.e_min,
                    "status": selection.status,
                }
            )
    return pd.DataFrame(rows)


def fit_global_affine(
    latent: torch.Tensor,
    states: torch.Tensor,
    dimension: int,
) -> torch.Tensor:
    x = latent[:, :dimension].permute(0, 2, 1).reshape(-1, dimension).double()
    y = states.permute(0, 2, 1).reshape(-1, states.shape[1]).double()
    design = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), dim=1)
    return torch.linalg.lstsq(design, y).solution


def apply_global_affine(
    latent: torch.Tensor,
    mapping: torch.Tensor,
    dimension: int,
) -> torch.Tensor:
    x = latent[:, :dimension].permute(0, 2, 1).reshape(-1, dimension).double()
    design = torch.cat((x, torch.ones(len(x), 1, dtype=x.dtype)), dim=1)
    prediction = design @ mapping
    return prediction.reshape(latent.shape[0], latent.shape[2], -1).permute(0, 2, 1).float()


def state_recovery_metrics(
    train_latent: torch.Tensor,
    test_latent: torch.Tensor,
    train_states: torch.Tensor,
    test_states: torch.Tensor,
    *,
    dimension: int,
) -> tuple[torch.Tensor, pd.DataFrame, dict[str, float]]:
    mapping = fit_global_affine(train_latent, train_states, dimension)
    prediction = apply_global_affine(test_latent, mapping, dimension)
    residual = prediction - test_states
    flattened_true = test_states.permute(0, 2, 1).reshape(-1, test_states.shape[1])
    flattened_pred = prediction.permute(0, 2, 1).reshape(-1, prediction.shape[1])
    centered = flattened_true - flattened_true.mean(dim=0, keepdim=True)
    per_coordinate_total = centered.square().sum(dim=0).clamp_min(1e-12)
    per_coordinate_residual = (flattened_pred - flattened_true).square().sum(dim=0)
    per_coordinate_r2 = 1.0 - per_coordinate_residual / per_coordinate_total
    overall_total = centered.square().sum().clamp_min(1e-12)
    overall_r2 = 1.0 - residual.square().sum() / overall_total
    nrmse = torch.sqrt(
        residual.square().mean() / test_states.square().mean().clamp_min(1e-12)
    )
    object_rows = []
    for index in range(len(test_states)):
        true_object = test_states[index]
        prediction_object = prediction[index]
        object_centered = true_object - true_object.mean(dim=1, keepdim=True)
        total = object_centered.square().sum().clamp_min(1e-12)
        object_rows.append(
            {
                "object": index,
                "state_R2": float(
                    1.0 - (prediction_object - true_object).square().sum() / total
                ),
                "state_NRMSE": float(
                    torch.sqrt(
                        (prediction_object - true_object).square().mean()
                        / true_object.square().mean().clamp_min(1e-12)
                    )
                ),
            }
        )
    summary = {
        "state_R2": float(overall_r2),
        "state_NRMSE": float(nrmse),
        **{
            f"state_R2_z{index + 1}": float(value)
            for index, value in enumerate(per_coordinate_r2)
        },
    }
    return prediction, pd.DataFrame(object_rows), summary


def signal_metrics(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, float]:
    if target.shape != reconstruction.shape:
        common = min(target.shape[-1], reconstruction.shape[-1])
        target = target[..., :common]
        reconstruction = reconstruction[..., :common]
    error = target - reconstruction
    relative = error.square().sum() / (target.square().sum() + eps)
    nrmse = torch.sqrt(error.square().mean() / (target.square().mean() + eps))
    return {
        "series_relative_error": float(relative),
        "series_NRMSE": float(nrmse),
    }


def subspace_metrics(
    estimated_basis: torch.Tensor,
    true_basis: torch.Tensor,
    *,
    dimension: int,
    weights: torch.Tensor | None = None,
) -> dict[str, object]:
    estimated = estimated_basis[:, :dimension].double()
    truth = true_basis[:, :dimension].double()
    if weights is not None:
        root = weights.double().sqrt()[:, None]
        estimated = root * estimated
        truth = root * truth
    estimated = torch.linalg.qr(estimated, mode="reduced").Q
    truth = torch.linalg.qr(truth, mode="reduced").Q
    projector_distance = torch.linalg.matrix_norm(
        estimated @ estimated.T - truth @ truth.T
    ) / np.sqrt(2.0 * dimension)
    singular = torch.linalg.svdvals(estimated.T @ truth).clamp(0.0, 1.0)
    angles = torch.rad2deg(torch.arccos(singular))
    return {
        "subspace_distance": float(projector_distance),
        "principal_angles_deg": angles.cpu().numpy(),
        "max_principal_angle_deg": float(angles.max()),
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks


def geometry_metrics(
    states: torch.Tensor,
    latent: torch.Tensor,
    *,
    dimension: int,
    neighbors: int = 10,
    max_points: int = 1500,
    seed: int = 42,
) -> dict[str, float]:
    true_points = states.permute(0, 2, 1).reshape(-1, states.shape[1]).cpu().numpy()
    latent_points = (
        latent[:, :dimension].permute(0, 2, 1).reshape(-1, dimension).cpu().numpy()
    )
    if len(true_points) > max_points:
        generator = np.random.default_rng(seed)
        indices = np.sort(generator.choice(len(true_points), max_points, replace=False))
        true_points, latent_points = true_points[indices], latent_points[indices]
    n_neighbors = min(neighbors, max(1, len(true_points) // 4))
    true_dist = np.linalg.norm(true_points[:, None] - true_points[None, :], axis=2)
    latent_dist = np.linalg.norm(latent_points[:, None] - latent_points[None, :], axis=2)
    np.fill_diagonal(true_dist, np.inf)
    np.fill_diagonal(latent_dist, np.inf)
    true_neighbors = np.argpartition(true_dist, n_neighbors, axis=1)[:, :n_neighbors]
    latent_neighbors = np.argpartition(latent_dist, n_neighbors, axis=1)[:, :n_neighbors]
    overlap = np.mean(
        [
            len(set(first).intersection(second)) / n_neighbors
            for first, second in zip(true_neighbors, latent_neighbors)
        ]
    )
    upper = np.triu_indices(len(true_points), k=1)
    true_pairwise = true_dist[upper]
    latent_pairwise = latent_dist[upper]
    pearson = np.corrcoef(true_pairwise, latent_pairwise)[0, 1]
    spearman = np.corrcoef(_rankdata(true_pairwise), _rankdata(latent_pairwise))[0, 1]
    return {
        "neighbor_preservation": float(overlap),
        "trustworthiness": float(
            trustworthiness(true_points, latent_points, n_neighbors=n_neighbors)
        ),
        "continuity": float(
            trustworthiness(latent_points, true_points, n_neighbors=n_neighbors)
        ),
        "distance_correlation": float(pearson),
        "distance_rank_correlation": float(spearman),
    }


def fixed_dimension_columns(
    curves: dict[str, np.ndarray], dimensions: tuple[int, ...] = (1, 2, 3)
) -> pd.DataFrame:
    rows = []
    for method, curve in curves.items():
        row: dict[str, object] = {"method": method}
        for dimension in dimensions:
            row[f"error_d{dimension}"] = (
                np.nan if dimension > len(curve) else float(curve[dimension - 1])
            )
        rows.append(row)
    return pd.DataFrame(rows)
