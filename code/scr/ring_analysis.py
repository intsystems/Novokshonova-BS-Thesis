from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from .ring_config import RingStudyConfig
from .ring_data import RingStudyDataset, reconstruct_series
from .ring_methods import MethodEvaluation, MethodPool
from .ring_metrics import (
    DimensionSelection,
    geometry_metrics,
    mean_relative_error,
    quality_fraction,
    select_dimension_by_quality,
    signal_metrics,
    state_recovery_metrics,
    subspace_metrics,
    zero_reconstruction_error,
)


@dataclass
class RingAnalysis:
    summary: pd.DataFrame
    selections: pd.DataFrame
    object_state_metrics: pd.DataFrame
    principal_angles: pd.DataFrame
    validation_curves: dict[str, np.ndarray]
    test_curves: dict[str, np.ndarray]
    eta_curves: dict[str, np.ndarray]
    selected_dimensions: dict[str, int | None]
    aligned_states: dict[str, torch.Tensor]
    raw_latents: dict[str, torch.Tensor]
    reconstructed_series: dict[str, dict[int, torch.Tensor]]
    bases: dict[str, torch.Tensor]


def _basis_for_method(name: str, pool: MethodPool) -> torch.Tensor | None:
    if name in pool.spectral_models:
        return pool.spectral_models[name].basis.detach().cpu()
    model = pool.nested_models.get(name)
    if model is None:
        return None
    if hasattr(model, "final_basis"):
        return model.final_basis.detach().cpu()
    if hasattr(model, "effective_basis"):
        return model.effective_basis().detach().cpu()
    if hasattr(model, "basis"):
        return model.basis.detach().cpu()
    return None


def _history_epochs(history: Any) -> int:
    if not isinstance(history, dict):
        return 0
    if "best_epoch" in history:
        return int(history.get("best_epoch", 0))
    epochs = []
    for item in history.values():
        if isinstance(item, dict):
            epochs.append(int(item.get("best_epoch", 0)))
    return int(sum(epochs))


def analyse_method_pool(
    data: RingStudyDataset,
    pool: MethodPool,
    evaluation: MethodEvaluation,
    config: RingStudyConfig,
) -> RingAnalysis:
    """Apply one validation-only selection and metric protocol to all methods."""
    e0 = zero_reconstruction_error(data.validation.hankel)
    rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    object_rows: list[pd.DataFrame] = []
    angle_rows: list[dict[str, Any]] = []
    eta_curves: dict[str, np.ndarray] = {}
    selected_dimensions: dict[str, int | None] = {}
    aligned_states: dict[str, torch.Tensor] = {}
    raw_latents: dict[str, torch.Tensor] = {}
    reconstructed_series: dict[str, dict[int, torch.Tensor]] = {}
    bases: dict[str, torch.Tensor] = {}

    for name, validation_curve in evaluation.validation_curves.items():
        selection = select_dimension_by_quality(
            validation_curve,
            e0=e0,
            threshold=config.selection.eta_threshold,
            improvement_tolerance=config.selection.improvement_tolerance,
        )
        selected_dimensions[name] = selection.selected_dimension
        eta_curves[name] = selection.eta
        for threshold in config.selection.eta_thresholds:
            threshold_selection = select_dimension_by_quality(
                validation_curve,
                e0=e0,
                threshold=threshold,
                improvement_tolerance=config.selection.improvement_tolerance,
            )
            dimension = threshold_selection.selected_dimension
            selection_rows.append(
                {
                    "method": name,
                    "threshold": threshold,
                    "selected_d": dimension,
                    "validation_error": (
                        np.nan if dimension is None else validation_curve[dimension - 1]
                    ),
                    "status": threshold_selection.status,
                }
            )

        dimension = selection.selected_dimension
        if dimension is None:
            dimension = int(np.argmin(validation_curve) + 1)
        train_latent = evaluation.train_latents_by_dimension[name][dimension]
        test_latent = evaluation.test_latents_by_dimension[name][dimension]
        reconstruction = evaluation.test_reconstructions[name][dimension]
        raw_latents[name] = test_latent
        prediction, per_object, state_summary = state_recovery_metrics(
            train_latent,
            test_latent,
            data.train.states,
            data.test.states,
            dimension=dimension,
        )
        aligned_states[name] = prediction
        per_object.insert(0, "method", name)
        per_object.insert(1, "dimension", dimension)
        object_rows.append(per_object)

        reconstructed_series[name] = {}
        for prefix, reconstructed_hankel in evaluation.test_reconstructions[name].items():
            reconstructed_series[name][prefix] = reconstruct_series(
                reconstructed_hankel, data
            )
        series_reconstruction = reconstructed_series[name][dimension]
        noisy_metrics = signal_metrics(data.test.centered, series_reconstruction)
        clean_metrics = signal_metrics(data.test.clean_centered, series_reconstruction)
        raw_geometry = geometry_metrics(
            data.test.states, test_latent, dimension=dimension, seed=config.data.seed
        )
        aligned_geometry = geometry_metrics(
            data.test.states,
            prediction,
            dimension=min(3, prediction.shape[1]),
            seed=config.data.seed,
        )
        basis = _basis_for_method(name, pool)
        subspace: dict[str, Any] = {}
        if basis is not None and dimension == data.true_delay_basis.shape[1]:
            subspace = subspace_metrics(
                basis, data.true_delay_basis, dimension=dimension
            )
            bases[name] = basis
            angle_row: dict[str, Any] = {"method": name}
            for index, value in enumerate(subspace["principal_angles_deg"]):
                angle_row[f"angle_{index + 1}"] = float(value)
            angle_rows.append(angle_row)

        row: dict[str, Any] = {
            "method": name,
            "selected_d": selection.selected_dimension,
            "selection_status": selection.status,
            "validation_error_selected": float(validation_curve[dimension - 1]),
            "test_hankel_error_selected": float(
                evaluation.test_curves[name][dimension - 1]
            ),
            "trainable_parameters": pool.trainable_parameters.get(name, 0),
            "stored_coefficients": pool.stored_coefficients.get(name, 0),
            "fit_seconds": pool.fit_seconds.get(name, np.nan),
            "inference_seconds": evaluation.inference_seconds.get(name, np.nan),
            "best_epochs_total": _history_epochs(pool.histories.get(name)),
            **state_summary,
            **{f"raw_{key}": value for key, value in raw_geometry.items()},
            **{f"aligned_{key}": value for key, value in aligned_geometry.items()},
            "series_relative_error_noisy": noisy_metrics["series_relative_error"],
            "series_NRMSE_noisy": noisy_metrics["series_NRMSE"],
            "series_relative_error_clean": clean_metrics["series_relative_error"],
            "series_NRMSE_clean": clean_metrics["series_NRMSE"],
        }
        for fixed_dimension in (1, 2, 3):
            row[f"validation_error_d{fixed_dimension}"] = (
                float(validation_curve[fixed_dimension - 1])
                if fixed_dimension <= len(validation_curve)
                else np.nan
            )
            row[f"test_error_d{fixed_dimension}"] = (
                float(evaluation.test_curves[name][fixed_dimension - 1])
                if fixed_dimension <= len(evaluation.test_curves[name])
                else np.nan
            )
        if subspace:
            row["subspace_distance"] = subspace["subspace_distance"]
            row["max_principal_angle_deg"] = subspace["max_principal_angle_deg"]
        rows.append(row)

    return RingAnalysis(
        summary=pd.DataFrame(rows),
        selections=pd.DataFrame(selection_rows),
        object_state_metrics=pd.concat(object_rows, ignore_index=True),
        principal_angles=pd.DataFrame(angle_rows),
        validation_curves=evaluation.validation_curves,
        test_curves=evaluation.test_curves,
        eta_curves=eta_curves,
        selected_dimensions=selected_dimensions,
        aligned_states=aligned_states,
        raw_latents=raw_latents,
        reconstructed_series=reconstructed_series,
        bases=bases,
    )
