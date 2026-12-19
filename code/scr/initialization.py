from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import RingDataset, set_seed
from .evaluation import projection_curve, select_elbow
from .experiment import RingExperimentConfig, make_loaders, prepare_data
from .losses import OrderedProjectionLoss
from .models import EDED, EEDD, pooled_left_singular_vectors
from .training import fit_model


INITIALIZATIONS = ("SSA", "Orthogonal", "Xavier", "Gaussian")
ARCHITECTURES = ("EDED", "EEDD")


@dataclass(frozen=True)
class InitializationExperimentConfig:
    repeats: int = 5
    epochs: int = 160
    patience: int = 25
    gaussian_scale: float = 1.0


@dataclass
class InitializationResults:
    runs: pd.DataFrame
    histories: dict[tuple[str, str, int], dict[str, object]]


def _make_model(
    architecture: str,
    input_dim: int,
    config: RingExperimentConfig,
) -> torch.nn.Module:
    if architecture == "EDED":
        return EDED(
            input_dim,
            config.block_ranks,
            config.d_max,
            initial_alpha=config.initial_alpha,
        )
    if architecture == "EEDD":
        return EEDD(
            input_dim, (*config.block_ranks[:-1], config.d_max)
        )
    raise KeyError(architecture)


def _parameter_matrices(model: torch.nn.Module) -> list[nn.Parameter]:
    if isinstance(model, EDED):
        return [*model.block_bases, model.final_basis]
    if isinstance(model, EEDD):
        return [model.first_basis, *model.encoder_matrices]
    raise TypeError(type(model))


@torch.no_grad()
def initialize_model(
    model: torch.nn.Module,
    strategy: str,
    *,
    ssa_basis: torch.Tensor,
    gaussian_scale: float,
) -> None:
    if strategy == "SSA":
        model.initialize_from_basis(ssa_basis)
        return
    for parameter in _parameter_matrices(model):
        if strategy == "Orthogonal":
            nn.init.orthogonal_(parameter)
        elif strategy == "Xavier":
            nn.init.xavier_uniform_(parameter)
        elif strategy == "Gaussian":
            # Bases are stored as [input, output], whereas subsequent EEDD
            # encoders are [output, input]. Scale by the actual fan-in.
            fan_in = (
                parameter.shape[1]
                if isinstance(model, EEDD) and parameter is not model.first_basis
                else parameter.shape[0]
            )
            nn.init.normal_(
                parameter,
                mean=0.0,
                std=gaussian_scale / sqrt(fan_in),
            )
        else:
            raise KeyError(strategy)


def _criterion(architecture: str, config: RingExperimentConfig):
    return OrderedProjectionLoss(
        block_nested_weight=0.2 if architecture == "EDED" else 0.0,
        orthogonality_weight=1e-3,
        alpha_weight=config.alpha_weight if architecture == "EDED" else 0.0,
    )


@torch.no_grad()
def _initial_metrics(
    model: torch.nn.Module,
    data: RingDataset,
    criterion: OrderedProjectionLoss,
) -> dict[str, float]:
    losses = criterion(model(data.validation.hankel), data.validation.hankel)
    return {
        "initial_loss": float(losses["loss"]),
        "initial_reconstruction": float(losses["reconstruction"]),
        "initial_orthogonality": float(losses["orthogonality"]),
    }


def run_initialization_experiment(
    base_config: RingExperimentConfig,
    initialization_config: InitializationExperimentConfig,
    *,
    device: torch.device | str,
    show_progress: bool = True,
) -> InitializationResults:
    """Compare EDED/EEDD initializations over independent random repeats."""
    config = replace(
        base_config,
        projection_epochs=initialization_config.epochs,
        patience=initialization_config.patience,
    )
    data = prepare_data(config)
    ssa_basis = pooled_left_singular_vectors(
        data.train.hankel, max(config.block_ranks)
    )
    rows = []
    histories = {}
    for architecture_index, architecture in enumerate(ARCHITECTURES):
        for strategy_index, strategy in enumerate(INITIALIZATIONS):
            for repeat in range(initialization_config.repeats):
                run_seed = (
                    config.seed
                    + 10_000 * architecture_index
                    + 1_000 * strategy_index
                    + repeat
                )
                set_seed(run_seed)
                model = _make_model(
                    architecture, data.train.hankel.shape[1], config
                )
                initialize_model(
                    model,
                    strategy,
                    ssa_basis=ssa_basis,
                    gaussian_scale=initialization_config.gaussian_scale,
                )
                criterion = _criterion(architecture, config)
                initial = _initial_metrics(model, data, criterion)
                train_loader, validation_loader = make_loaders(
                    data, config, seed=run_seed
                )
                history = fit_model(
                    model,
                    train_loader,
                    validation_loader,
                    criterion,
                    epochs=initialization_config.epochs,
                    learning_rate=config.learning_rate,
                    weight_decay=config.weight_decay,
                    patience=initialization_config.patience,
                    device=device,
                    description=f"{architecture}, {strategy}, repeat={repeat + 1}",
                    show_progress=show_progress,
                )
                curve = projection_curve(
                    model, data.test.hankel, device=device
                )
                histories[(architecture, strategy, repeat)] = history
                rows.append(
                    {
                        "architecture": architecture,
                        "initialization": strategy,
                        "repeat": repeat,
                        "seed": run_seed,
                        **initial,
                        "best_epoch": history["best_epoch"],
                        "best_validation_loss": history[
                            "best_validation_loss"
                        ],
                        "validation_loss_auc": float(
                            np.trapezoid(history["validation_loss"])
                            / max(len(history["validation_loss"]) - 1, 1)
                        ),
                        "test_error_d3": curve[2],
                        "selected_d": select_elbow(curve),
                        "fit_seconds": history["elapsed_seconds"],
                    }
                )
    return InitializationResults(pd.DataFrame(rows), histories)
