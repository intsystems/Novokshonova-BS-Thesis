from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from .data import RingDataset, hankelize, make_ring_dataset
from .evaluation import align_and_score, model_outputs
from .experiment import RingExperimentConfig, train_methods_at_dimension
from .losses import relative_error_per_object
from .models import decode_with_basis
from .ssa import individual_ssa, pooled_ssa_basis, pooled_ssa_coordinates


LEARNED_METHODS = (
    "EDED",
    "EEDD",
    "MLP-AE",
    "U-Net",
    "TCN-AE",
    "Koopman-AE",
)


@dataclass(frozen=True)
class NoiseExperimentConfig:
    noise_levels: tuple[float, ...] = (0.01, 0.10, 0.25, 0.50, 1.00)
    dimension: int = 3
    projection_epochs: int = 120
    neural_epochs: int = 100
    patience: int = 18


@dataclass
class NoiseArtifacts:
    noise_std: float
    noisy_data: RingDataset
    clean_test_hankel: torch.Tensor
    reconstructions: dict[str, torch.Tensor]
    aligned_test_states: dict[str, torch.Tensor]
    histories: dict[str, dict[str, object]]


@dataclass
class NoiseResults:
    metrics: pd.DataFrame
    high_noise: NoiseArtifacts


def _dataset(config: RingExperimentConfig, noise_std: float) -> RingDataset:
    return make_ring_dataset(
        n_train=config.n_train,
        n_validation=config.n_validation,
        n_test=config.n_test,
        sample_rate=config.sample_rate,
        duration=config.duration,
        frequency=config.frequency,
        noise_std=noise_std,
        window_seconds=config.window_seconds,
        state_step_seconds=config.state_step_seconds,
    )


def _clean_test_target(
    clean_data: RingDataset,
    noisy_data: RingDataset,
) -> torch.Tensor:
    """Clean signal expressed with the centering used to train the model."""
    centered = clean_data.test.raw - noisy_data.train_mean
    return hankelize(
        centered,
        noisy_data.window_length,
        noisy_data.step,
    )


def _learned_outputs(
    models: dict[str, torch.nn.Module],
    data: RingDataset,
    *,
    device: torch.device | str,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, tuple[torch.Tensor, torch.Tensor]],
]:
    reconstructions = {}
    latents = {}
    for name, model in models.items():
        train_output = model_outputs(model, data.train.hankel, device=device)
        test_output = model_outputs(model, data.test.hankel, device=device)
        reconstructions[name] = test_output["reconstruction"]
        latents[name] = (train_output["latent"], test_output["latent"])
    return reconstructions, latents


def _ssa_outputs(
    data: RingDataset,
    dimension: int,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, tuple[torch.Tensor, torch.Tensor]],
]:
    basis = pooled_ssa_basis(data.train.hankel, dimension)
    pooled_train = pooled_ssa_coordinates(data.train.hankel, basis)
    pooled_test = pooled_ssa_coordinates(data.test.hankel, basis)
    _, individual_train, _ = individual_ssa(data.train.hankel, dimension)
    _, individual_test, individual_reconstruction = individual_ssa(
        data.test.hankel, dimension
    )
    return (
        {
            "Pooled SSA": decode_with_basis(pooled_test, basis),
            "Individual SSA": individual_reconstruction,
        },
        {
            "Pooled SSA": (pooled_train, pooled_test),
            "Individual SSA": (individual_train, individual_test),
        },
    )


def run_noise_experiment(
    base_config: RingExperimentConfig,
    noise_config: NoiseExperimentConfig,
    *,
    device: torch.device | str,
    show_progress: bool = True,
) -> NoiseResults:
    """Train the complete pool independently at every noise level."""
    if sorted(noise_config.noise_levels) != list(noise_config.noise_levels):
        raise ValueError("noise_levels must be sorted")
    clean_data = _dataset(base_config, 0.0)
    rows = []
    high_noise_artifacts = None
    for noise_std in noise_config.noise_levels:
        config = replace(
            base_config,
            noise_std=noise_std,
            projection_epochs=noise_config.projection_epochs,
            neural_epochs=noise_config.neural_epochs,
            patience=noise_config.patience,
        )
        noisy_data = _dataset(config, noise_std)
        trained = train_methods_at_dimension(
            noisy_data,
            config,
            dimension=noise_config.dimension,
            device=device,
            show_progress=show_progress,
        )
        reconstructions, latents = _learned_outputs(
            trained.models, noisy_data, device=device
        )
        ssa_reconstructions, ssa_latents = _ssa_outputs(
            noisy_data, noise_config.dimension
        )
        reconstructions.update(ssa_reconstructions)
        latents.update(ssa_latents)
        clean_target = _clean_test_target(clean_data, noisy_data)
        aligned = {}
        for method, reconstruction in reconstructions.items():
            aligned[method], coordinate_metrics = align_and_score(
                *latents[method],
                noisy_data.train.states,
                noisy_data.test.states,
                dimension=noise_config.dimension,
            )
            rows.append(
                {
                    "noise_std": noise_std,
                    "method": method,
                    "noisy_reconstruction_error": float(
                        relative_error_per_object(
                            noisy_data.test.hankel, reconstruction
                        ).mean()
                    ),
                    "clean_reconstruction_error": float(
                        relative_error_per_object(
                            clean_target, reconstruction
                        ).mean()
                    ),
                    **coordinate_metrics,
                    "parameters": sum(
                        parameter.numel()
                        for parameter in trained.models.get(
                            method, torch.nn.Identity()
                        ).parameters()
                    ),
                    "fit_seconds": trained.fit_seconds.get(method, np.nan),
                }
            )
        if noise_std == max(noise_config.noise_levels):
            high_noise_artifacts = NoiseArtifacts(
                noise_std=noise_std,
                noisy_data=noisy_data,
                clean_test_hankel=clean_target,
                reconstructions=reconstructions,
                aligned_test_states=aligned,
                histories=trained.histories,
            )
    if high_noise_artifacts is None:
        raise RuntimeError("no noise levels were evaluated")
    metrics = pd.DataFrame(rows).sort_values(
        ["noise_std", "method"]
    ).reset_index(drop=True)
    return NoiseResults(metrics=metrics, high_noise=high_noise_artifacts)
