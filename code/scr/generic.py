from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .evaluation import (
    decode_latent_on_device,
    model_outputs,
    neural_curve,
    projection_curve,
    select_elbow,
)
from .experiment import RingExperimentConfig, TrainedMethods
from .losses import relative_error_per_object
from .models import decode_with_basis
from .ssa import individual_ssa, pooled_ssa_basis, pooled_ssa_coordinates, pooled_ssa_curve


@dataclass(frozen=True)
class TrajectorySplit:
    raw: torch.Tensor
    centered: torch.Tensor
    hankel: torch.Tensor


@dataclass(frozen=True)
class TrajectoryDataset:
    train: TrajectorySplit
    validation: TrajectorySplit
    test: TrajectorySplit
    train_mean: torch.Tensor
    window_length: int
    step: int
    sample_rate: float
    metadata: dict[str, pd.DataFrame] | None = None


@dataclass
class UnsupervisedResults:
    curves: dict[str, dict[str, np.ndarray]]
    selected_dimensions: dict[str, int]
    summary: pd.DataFrame
    test_latents: dict[str, torch.Tensor]
    reconstructions: dict[str, torch.Tensor]
    pooled_basis: torch.Tensor


def evaluate_unsupervised_methods(
    data: TrajectoryDataset,
    trained: TrainedMethods,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
) -> UnsupervisedResults:
    """Evaluate the common method pool when no ground-truth state is known."""
    curves = {}
    for name, model in trained.proposed.items():
        curves[name] = {
            "validation": projection_curve(model, data.validation.hankel, device=device),
            "test": projection_curve(model, data.test.hankel, device=device),
        }
    for name, models in trained.neural.items():
        curves[name] = {
            "validation": neural_curve(models, data.validation.hankel, device=device),
            "test": neural_curve(models, data.test.hankel, device=device),
        }

    pooled_basis = pooled_ssa_basis(data.train.hankel, config.d_max)
    curves["Pooled SSA"] = {
        "validation": pooled_ssa_curve(data.validation.hankel, pooled_basis),
        "test": pooled_ssa_curve(data.test.hankel, pooled_basis),
    }
    curves["Individual SSA"] = {
        "validation": individual_ssa(data.validation.hankel, config.d_max)[0],
        "test": individual_ssa(data.test.hankel, config.d_max)[0],
    }
    selected = {
        name: select_elbow(values["validation"])
        for name, values in curves.items()
    }

    test_latents = {}
    reconstructions = {}
    parameter_counts = {}
    for name, model in trained.proposed.items():
        output = model_outputs(model, data.test.hankel, device=device)
        test_latents[name] = output["latent"]
        reconstructions[name] = decode_latent_on_device(
            model,
            output["latent"],
            selected[name],
            device=device,
        )
        parameter_counts[name] = sum(p.numel() for p in model.parameters())
    for name, models in trained.neural.items():
        model = models[selected[name]]
        output = model_outputs(model, data.test.hankel, device=device)
        test_latents[name] = output["latent"]
        reconstructions[name] = output["reconstruction"]
        parameter_counts[name] = sum(p.numel() for p in model.parameters())

    pooled_latent = pooled_ssa_coordinates(data.test.hankel, pooled_basis)
    test_latents["Pooled SSA"] = pooled_latent
    reconstructions["Pooled SSA"] = decode_with_basis(
        pooled_latent[:, : selected["Pooled SSA"]],
        pooled_basis[:, : selected["Pooled SSA"]],
    )
    _, individual_latent, _ = individual_ssa(data.test.hankel, config.d_max)
    _, _, individual_reconstruction = individual_ssa(
        data.test.hankel, selected["Individual SSA"]
    )
    test_latents["Individual SSA"] = individual_latent
    reconstructions["Individual SSA"] = individual_reconstruction

    rows = []
    for name, split_curves in curves.items():
        dimension = selected[name]
        rows.append(
            {
                "method": name,
                "selected_d": dimension,
                "validation_error_selected": split_curves["validation"][dimension - 1],
                "test_error_selected": split_curves["test"][dimension - 1],
                "test_error_dmax": split_curves["test"][-1],
                "parameters": parameter_counts.get(name, 0),
                "fit_seconds": trained.fit_seconds.get(name, np.nan),
            }
        )
    return UnsupervisedResults(
        curves=curves,
        selected_dimensions=selected,
        summary=pd.DataFrame(rows).set_index("method"),
        test_latents=test_latents,
        reconstructions=reconstructions,
        pooled_basis=pooled_basis,
    )


def per_group_errors(
    target: torch.Tensor,
    reconstructions: dict[str, torch.Tensor],
    groups,
) -> pd.DataFrame:
    rows = []
    group_values = np.asarray(groups)
    for method, reconstruction in reconstructions.items():
        errors = relative_error_per_object(target, reconstruction).numpy()
        for group in pd.unique(group_values):
            mask = group_values == group
            rows.append(
                {
                    "method": method,
                    "group": group,
                    "objects": int(mask.sum()),
                    "relative_error": float(errors[mask].mean()),
                }
            )
    return pd.DataFrame(rows)
