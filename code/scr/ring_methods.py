from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .losses import AutoencoderLoss, OrderedProjectionLoss
from .models import (
    EDED,
    EEDD,
    KoopmanAutoencoder,
    MLPAutoencoder,
    TCNAutoencoder,
    UNetAutoencoder,
    decode_with_basis,
    encode_with_basis,
)
from .ring_config import RingStudyConfig
from .ring_data import RingStudyDataset
from .ring_metrics import mean_relative_error
from .ring_ssa import (
    SpectralBasis,
    fit_functional_pooled_ssa,
    fit_pooled_ssa,
    fit_resampled_pooled_ssa,
    individual_ssa_outputs,
    resampled_coordinates_and_reconstruction,
    resampled_curve,
    spectral_coordinates,
    spectral_curve,
    spectral_reconstruction,
)
from .ring_training import CheckpointStore, fit_resumable


NEURAL_METHODS = ("MLP-AE", "U-Net", "TCN-AE", "Koopman-AE")
PROPOSED_METHODS = ("SHAPE-EDED", "SHAPE-EEDD")


class OrderedLinearAutoencoder(nn.Module):
    """One tied linear layer trained with the SHAPE prefix objective."""

    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.max_latent_dim = int(latent_dim)
        self.basis = nn.Parameter(torch.empty(input_dim, latent_dim))
        nn.init.orthogonal_(self.basis)

    @torch.no_grad()
    def initialize_from_basis(self, basis: torch.Tensor) -> None:
        self.basis.copy_(basis[:, : self.max_latent_dim].to(self.basis))

    def decode_latent(self, latent: torch.Tensor, dimension: int) -> torch.Tensor:
        return decode_with_basis(latent[:, :dimension], self.basis[:, :dimension])

    def forward(self, x: torch.Tensor) -> dict[str, object]:
        latent = encode_with_basis(x, self.basis)
        return {
            "latent": latent,
            "reconstruction": decode_with_basis(latent, self.basis),
            "final_basis": self.basis,
        }


@dataclass
class MethodPool:
    nested_models: dict[str, nn.Module]
    neural_models: dict[str, dict[int, nn.Module]]
    spectral_models: dict[str, SpectralBasis]
    histories: dict[str, Any]
    fit_seconds: dict[str, float]
    trainable_parameters: dict[str, int]
    stored_coefficients: dict[str, int]
    individual_rank: int | None = None


@dataclass
class MethodEvaluation:
    validation_curves: dict[str, np.ndarray]
    test_curves: dict[str, np.ndarray]
    train_latents: dict[str, torch.Tensor]
    validation_latents: dict[str, torch.Tensor]
    test_latents: dict[str, torch.Tensor]
    train_latents_by_dimension: dict[str, dict[int, torch.Tensor]]
    test_latents_by_dimension: dict[str, dict[int, torch.Tensor]]
    test_reconstructions: dict[str, dict[int, torch.Tensor]]
    inference_seconds: dict[str, float]


def _make_loaders(
    data: RingStudyDataset,
    config: RingStudyConfig,
    seed: int,
):
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(
        TensorDataset(data.train.hankel),
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation = DataLoader(
        TensorDataset(data.validation.hankel),
        batch_size=config.training.batch_size,
        shuffle=False,
    )
    return train, validation


def _eedd_dims(config: RingStudyConfig) -> tuple[int, ...]:
    prefix = tuple(rank for rank in config.model.block_ranks if rank > config.model.d_max)
    if not prefix:
        prefix = (max(config.model.d_max + 1, 2 * config.model.d_max),)
    return (*prefix, config.model.d_max)


def _make_nested_model(
    name: str,
    input_dim: int,
    config: RingStudyConfig,
) -> nn.Module:
    if name in {"SHAPE-EDED", "SHAPE-EDED (SSA, frozen)"}:
        return EDED(
            input_dim,
            config.model.block_ranks,
            config.model.d_max,
            initial_alpha=config.model.initial_alpha,
        )
    if name in {"SHAPE-EEDD", "SHAPE-EEDD (SSA, frozen)"}:
        return EEDD(input_dim, _eedd_dims(config))
    if name == "Ordered Linear AE":
        return OrderedLinearAutoencoder(input_dim, config.model.d_max)
    raise KeyError(name)


def _make_neural_model(
    name: str,
    input_dim: int,
    dimension: int,
    config: RingStudyConfig,
) -> nn.Module:
    if name == "MLP-AE":
        return MLPAutoencoder(input_dim, dimension, config.model.hidden_dims)
    if name == "U-Net":
        return UNetAutoencoder(input_dim, dimension, config.model.unet_channels)
    if name == "TCN-AE":
        return TCNAutoencoder(
            input_dim,
            dimension,
            hidden_channels=config.model.tcn_channels,
        )
    if name == "Koopman-AE":
        return KoopmanAutoencoder(input_dim, dimension, config.model.hidden_dims)
    raise KeyError(name)


def _ordered_criterion(name: str, config: RingStudyConfig) -> OrderedProjectionLoss:
    return OrderedProjectionLoss(
        block_nested_weight=(
            config.model.block_nested_weight if name == "SHAPE-EDED" else 0.0
        ),
        orthogonality_weight=config.model.orthogonality_weight,
        alpha_weight=config.model.alpha_weight if name == "SHAPE-EDED" else 0.0,
    )


def _neural_criterion(name: str, config: RingStudyConfig) -> AutoencoderLoss:
    return AutoencoderLoss(
        dynamics_weight=(
            config.model.koopman_dynamics_weight if name == "Koopman-AE" else 0.0
        ),
        prediction_weight=(
            config.model.koopman_prediction_weight if name == "Koopman-AE" else 0.0
        ),
    )


def _initialize_nested(
    model: nn.Module,
    basis: torch.Tensor,
) -> None:
    if hasattr(model, "initialize_from_basis"):
        model.initialize_from_basis(basis)
    else:
        raise TypeError(f"{type(model).__name__} cannot be initialized from SSA")


def fit_method_pool(
    data: RingStudyDataset,
    config: RingStudyConfig,
    *,
    methods: tuple[str, ...],
    experiment_id: str,
    checkpoint_root: Path,
    device: torch.device | str,
    seed: int | None = None,
) -> MethodPool:
    config.validate()
    run_seed = config.data.seed if seed is None else int(seed)
    store = CheckpointStore(checkpoint_root, config.fingerprint())
    input_dim = data.train.hankel.shape[1]
    standard_ssa = fit_pooled_ssa(
        data.train.hankel,
        max(config.model.d_max, max(config.model.block_ranks)),
    )
    nested_models: dict[str, nn.Module] = {}
    neural_models: dict[str, dict[int, nn.Module]] = {}
    spectral_models: dict[str, SpectralBasis] = {}
    histories: dict[str, Any] = {}
    fit_seconds: dict[str, float] = {}
    trainable_parameters: dict[str, int] = {}
    stored_coefficients: dict[str, int] = {}

    for method_index, name in enumerate(methods):
        method_seed = run_seed + 1000 * (method_index + 1)
        if name in {"Pooled SSA", "Weighted Pooled SSA"}:
            fitted = (
                standard_ssa
                if name == "Pooled SSA"
                else fit_pooled_ssa(
                    data.train.hankel,
                    config.model.d_max,
                    weighted_by_object=True,
                )
            )
            spectral_models[name] = SpectralBasis(
                name=name,
                basis=fitted.basis[:, : config.model.d_max],
                fit_seconds=fitted.fit_seconds,
                coefficients=fitted.basis[:, : config.model.d_max].numel(),
                weights=fitted.weights,
                reference_length=fitted.reference_length,
            )
            fit_seconds[name] = fitted.fit_seconds
            trainable_parameters[name] = 0
            stored_coefficients[name] = spectral_models[name].coefficients
            continue
        if name == "Functional Pooled SSA":
            grid = torch.linspace(0.0, 1.0, input_dim)
            fitted = fit_functional_pooled_ssa(
                data.train.hankel, grid, config.model.d_max
            )
            spectral_models[name] = fitted
            fit_seconds[name] = fitted.fit_seconds
            trainable_parameters[name] = 0
            stored_coefficients[name] = fitted.coefficients
            continue
        if name == "Resampled Pooled SSA":
            fitted = fit_resampled_pooled_ssa(
                data.train.hankel,
                config.model.d_max,
                reference_length=config.model.continuous_knots,
            )
            spectral_models[name] = fitted
            fit_seconds[name] = fitted.fit_seconds
            trainable_parameters[name] = 0
            stored_coefficients[name] = fitted.coefficients
            continue
        if name == "Individual SSA":
            fit_seconds[name] = 0.0
            trainable_parameters[name] = 0
            stored_coefficients[name] = 0
            continue
        if name in {
            "SHAPE-EDED",
            "SHAPE-EEDD",
            "Ordered Linear AE",
            "SHAPE-EDED (SSA, frozen)",
            "SHAPE-EEDD (SSA, frozen)",
        }:
            torch.manual_seed(method_seed)
            model = _make_nested_model(name, input_dim, config)
            _initialize_nested(model, standard_ssa.basis)
            nested_models[name] = model
            trainable_parameters[name] = sum(p.numel() for p in model.parameters())
            stored_coefficients[name] = trainable_parameters[name]
            if name.endswith("(SSA, frozen)"):
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                trainable_parameters[name] = 0
                histories[name] = {"frozen": True, "best_epoch": 0}
                fit_seconds[name] = standard_ssa.fit_seconds
                continue
            train_loader, validation_loader = _make_loaders(data, config, method_seed)
            checkpoint = store.path(
                experiment_id, name, seed=method_seed, dimension=config.model.d_max
            )
            history = fit_resumable(
                model,
                train_loader,
                validation_loader,
                _ordered_criterion(name, config),
                epochs=config.training.projection_epochs,
                learning_rate=config.training.learning_rate,
                weight_decay=config.training.weight_decay,
                patience=config.training.patience,
                gradient_clip=config.training.gradient_clip,
                checkpoint_every=config.training.checkpoint_every,
                checkpoint_path=checkpoint,
                configuration_id=config.fingerprint(),
                run_mode=config.run_mode,
                device=device,
                description=f"{experiment_id}: {name}",
                metadata={"seed": method_seed, "dimension": config.model.d_max},
                show_progress=config.training.show_progress,
            )
            model.cpu()
            histories[name] = history
            fit_seconds[name] = float(history["elapsed_seconds"])
            continue
        if name in NEURAL_METHODS:
            neural_models[name] = {}
            histories[name] = {}
            for dimension in range(1, config.model.d_max + 1):
                dimension_seed = method_seed + dimension
                torch.manual_seed(dimension_seed)
                model = _make_neural_model(name, input_dim, dimension, config)
                train_loader, validation_loader = _make_loaders(
                    data, config, dimension_seed
                )
                checkpoint = store.path(
                    experiment_id,
                    name,
                    seed=dimension_seed,
                    dimension=dimension,
                )
                history = fit_resumable(
                    model,
                    train_loader,
                    validation_loader,
                    _neural_criterion(name, config),
                    epochs=config.training.neural_epochs,
                    learning_rate=config.training.learning_rate,
                    weight_decay=config.training.weight_decay,
                    patience=config.training.patience,
                    gradient_clip=config.training.gradient_clip,
                    checkpoint_every=config.training.checkpoint_every,
                    checkpoint_path=checkpoint,
                    configuration_id=config.fingerprint(),
                    run_mode=config.run_mode,
                    device=device,
                    description=f"{experiment_id}: {name}, d={dimension}",
                    metadata={"seed": dimension_seed, "dimension": dimension},
                    show_progress=config.training.show_progress,
                )
                neural_models[name][dimension] = model.cpu()
                histories[name][dimension] = history
            fit_seconds[name] = float(
                sum(
                    history.get("elapsed_seconds", 0.0)
                    for history in histories[name].values()
                )
            )
            trainable_parameters[name] = sum(
                p.numel() for p in neural_models[name][config.model.d_max].parameters()
            )
            stored_coefficients[name] = sum(
                sum(p.numel() for p in model.parameters())
                for model in neural_models[name].values()
            )
            continue
        raise KeyError(f"unknown method: {name}")
    return MethodPool(
        nested_models,
        neural_models,
        spectral_models,
        histories,
        fit_seconds,
        trainable_parameters,
        stored_coefficients,
        config.model.d_max if "Individual SSA" in methods else None,
    )


@torch.no_grad()
def _model_output(model: nn.Module, hankel: torch.Tensor, device) -> dict[str, torch.Tensor]:
    original_device = next(model.parameters()).device
    model.eval().to(device)
    output = model(hankel.to(device))
    result = {
        key: value.detach().cpu()
        for key, value in output.items()
        if isinstance(value, torch.Tensor)
    }
    model.to(original_device)
    return result


@torch.no_grad()
def _nested_curve(model: nn.Module, hankel: torch.Tensor, device) -> np.ndarray:
    output = _model_output(model, hankel, device)
    latent = output["latent"]
    original_device = next(model.parameters()).device
    model.to(device)
    values = []
    for dimension in range(1, latent.shape[1] + 1):
        reconstruction = model.decode_latent(latent.to(device), dimension).cpu()
        values.append(mean_relative_error(hankel.cpu(), reconstruction))
    model.to(original_device)
    return np.asarray(values)


def evaluate_method_pool(
    data: RingStudyDataset,
    pool: MethodPool,
    config: RingStudyConfig,
    *,
    device: torch.device | str,
) -> MethodEvaluation:
    validation_curves: dict[str, np.ndarray] = {}
    test_curves: dict[str, np.ndarray] = {}
    train_latents: dict[str, torch.Tensor] = {}
    validation_latents: dict[str, torch.Tensor] = {}
    test_latents: dict[str, torch.Tensor] = {}
    train_latents_by_dimension: dict[str, dict[int, torch.Tensor]] = {}
    test_latents_by_dimension: dict[str, dict[int, torch.Tensor]] = {}
    reconstructions: dict[str, dict[int, torch.Tensor]] = {}
    inference_seconds: dict[str, float] = {}

    for name, model in pool.nested_models.items():
        started = perf_counter()
        validation_curves[name] = _nested_curve(model, data.validation.hankel, device)
        test_curves[name] = _nested_curve(model, data.test.hankel, device)
        train_output = _model_output(model, data.train.hankel, device)
        validation_output = _model_output(model, data.validation.hankel, device)
        test_output = _model_output(model, data.test.hankel, device)
        train_latents[name] = train_output["latent"]
        validation_latents[name] = validation_output["latent"]
        test_latents[name] = test_output["latent"]
        train_latents_by_dimension[name] = {
            dimension: train_output["latent"][:, :dimension]
            for dimension in range(1, config.model.d_max + 1)
        }
        test_latents_by_dimension[name] = {
            dimension: test_output["latent"][:, :dimension]
            for dimension in range(1, config.model.d_max + 1)
        }
        original_device = next(model.parameters()).device
        model.to(device)
        reconstructions[name] = {
            dimension: model.decode_latent(
                test_output["latent"].to(device), dimension
            ).detach().cpu()
            for dimension in range(1, config.model.d_max + 1)
        }
        model.to(original_device)
        inference_seconds[name] = perf_counter() - started

    for name, by_dimension in pool.neural_models.items():
        started = perf_counter()
        validation_values, test_values = [], []
        reconstructions[name] = {}
        train_latents_by_dimension[name] = {}
        test_latents_by_dimension[name] = {}
        for dimension, model in sorted(by_dimension.items()):
            train_output = _model_output(model, data.train.hankel, device)
            validation_output = _model_output(model, data.validation.hankel, device)
            test_output = _model_output(model, data.test.hankel, device)
            validation_values.append(
                mean_relative_error(
                    data.validation.hankel, validation_output["reconstruction"]
                )
            )
            test_values.append(
                mean_relative_error(data.test.hankel, test_output["reconstruction"])
            )
            reconstructions[name][dimension] = test_output["reconstruction"]
            train_latents_by_dimension[name][dimension] = train_output["latent"]
            test_latents_by_dimension[name][dimension] = test_output["latent"]
        validation_curves[name] = np.asarray(validation_values)
        test_curves[name] = np.asarray(test_values)
        max_dimension = max(by_dimension)
        train_latents[name] = _model_output(
            by_dimension[max_dimension], data.train.hankel, device
        )["latent"]
        validation_latents[name] = _model_output(
            by_dimension[max_dimension], data.validation.hankel, device
        )["latent"]
        test_latents[name] = _model_output(
            by_dimension[max_dimension], data.test.hankel, device
        )["latent"]
        inference_seconds[name] = perf_counter() - started

    for name, model in pool.spectral_models.items():
        started = perf_counter()
        curve_function = resampled_curve if name == "Resampled Pooled SSA" else spectral_curve
        validation_curves[name] = curve_function(data.validation.hankel, model)
        test_curves[name] = curve_function(data.test.hankel, model)
        if name == "Resampled Pooled SSA":
            train_latents[name] = resampled_coordinates_and_reconstruction(
                data.train.hankel, model, config.model.d_max
            )[0]
            validation_latents[name] = resampled_coordinates_and_reconstruction(
                data.validation.hankel, model, config.model.d_max
            )[0]
            test_latents[name] = resampled_coordinates_and_reconstruction(
                data.test.hankel, model, config.model.d_max
            )[0]
            reconstructions[name] = {
                dimension: resampled_coordinates_and_reconstruction(
                    data.test.hankel, model, dimension
                )[1]
                for dimension in range(1, config.model.d_max + 1)
            }
        else:
            train_latents[name] = spectral_coordinates(data.train.hankel, model)
            validation_latents[name] = spectral_coordinates(data.validation.hankel, model)
            test_latents[name] = spectral_coordinates(data.test.hankel, model)
            reconstructions[name] = {
                dimension: spectral_reconstruction(
                    data.test.hankel, model, dimension
                )[1]
                for dimension in range(1, config.model.d_max + 1)
            }
        train_latents_by_dimension[name] = {
            dimension: train_latents[name][:, :dimension]
            for dimension in range(1, config.model.d_max + 1)
        }
        test_latents_by_dimension[name] = {
            dimension: test_latents[name][:, :dimension]
            for dimension in range(1, config.model.d_max + 1)
        }
        inference_seconds[name] = perf_counter() - started

    if pool.individual_rank is not None:
        started = perf_counter()
        validation_curve, validation_coordinates, _ = individual_ssa_outputs(
            data.validation.hankel, pool.individual_rank
        )
        test_curve, test_coordinates, test_bases = individual_ssa_outputs(
            data.test.hankel, pool.individual_rank
        )
        _, train_coordinates, _ = individual_ssa_outputs(
            data.train.hankel, pool.individual_rank
        )
        validation_curves["Individual SSA"] = validation_curve
        test_curves["Individual SSA"] = test_curve
        train_latents["Individual SSA"] = train_coordinates
        validation_latents["Individual SSA"] = validation_coordinates
        test_latents["Individual SSA"] = test_coordinates
        train_latents_by_dimension["Individual SSA"] = {
            dimension: train_coordinates[:, :dimension]
            for dimension in range(1, pool.individual_rank + 1)
        }
        test_latents_by_dimension["Individual SSA"] = {
            dimension: test_coordinates[:, :dimension]
            for dimension in range(1, pool.individual_rank + 1)
        }
        reconstructions["Individual SSA"] = {}
        for dimension in range(1, pool.individual_rank + 1):
            reconstructions["Individual SSA"][dimension] = torch.stack(
                [
                    decode_with_basis(
                        test_coordinates[index : index + 1, :dimension],
                        basis[:, :dimension],
                    )[0]
                    for index, basis in enumerate(test_bases)
                ]
            )
        inference_seconds["Individual SSA"] = perf_counter() - started
    return MethodEvaluation(
        validation_curves,
        test_curves,
        train_latents,
        validation_latents,
        test_latents,
        train_latents_by_dimension,
        test_latents_by_dimension,
        reconstructions,
        inference_seconds,
    )
