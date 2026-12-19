from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import RingDataset, analytic_delay_basis, make_ring_dataset, set_seed
from .evaluation import (
    align_and_score,
    decode_latent_on_device,
    make_summary,
    model_outputs,
    neural_curve,
    projection_curve,
    subspace_distance,
)
from .losses import AutoencoderLoss, OrderedProjectionLoss, relative_error_per_object
from .models import (
    EDED,
    EEDD,
    KoopmanAutoencoder,
    MLPAutoencoder,
    TCNAutoencoder,
    UNetAutoencoder,
    pooled_left_singular_vectors,
)
from .ssa import (
    individual_ssa,
    pooled_ssa_basis,
    pooled_ssa_coordinates,
    pooled_ssa_curve,
)
from .training import fit_model


@dataclass(frozen=True)
class RingExperimentConfig:
    seed: int = 42
    sample_rate: float = 50.0
    duration: float = 12.0
    frequency: float = 0.5
    noise_std: float = 0.01
    window_seconds: float = 4.0
    state_step_seconds: float = 0.04
    n_train: int = 40
    n_validation: int = 12
    n_test: int = 12
    block_ranks: tuple[int, ...] = (12, 8, 5)
    d_max: int = 5
    batch_size: int = 10
    projection_epochs: int = 160
    neural_epochs: int = 140
    patience: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    initial_alpha: float = 0.1
    alpha_weight: float = 1e-3
    koopman_dynamics_weight: float = 0.2
    koopman_prediction_weight: float = 0.2


@dataclass
class TrainedMethods:
    proposed: dict[str, torch.nn.Module]
    neural: dict[str, dict[int, torch.nn.Module]]
    histories: dict[str, object]
    fit_seconds: dict[str, float]


@dataclass
class RingResults:
    curves: dict[str, dict[str, np.ndarray]]
    latents: dict[str, tuple[torch.Tensor, torch.Tensor]]
    aligned_test_states: dict[str, torch.Tensor]
    coordinate_metrics: dict[str, dict[str, float]]
    reconstructions_d3: dict[str, torch.Tensor]
    summary: object
    common_bases: dict[str, torch.Tensor]
    subspace_distances: dict[str, float]


@dataclass
class FixedDimensionMethods:
    models: dict[str, torch.nn.Module]
    histories: dict[str, dict[str, object]]
    fit_seconds: dict[str, float]


def prepare_data(config: RingExperimentConfig) -> RingDataset:
    set_seed(config.seed)
    return make_ring_dataset(
        n_train=config.n_train,
        n_validation=config.n_validation,
        n_test=config.n_test,
        sample_rate=config.sample_rate,
        duration=config.duration,
        frequency=config.frequency,
        noise_std=config.noise_std,
        window_seconds=config.window_seconds,
        state_step_seconds=config.state_step_seconds,
    )


def make_loaders(
    data: RingDataset,
    config: RingExperimentConfig,
    *,
    seed: int | None = None,
):
    """Build deterministic loaders; ``seed`` controls minibatch order."""
    generator = torch.Generator().manual_seed(
        config.seed if seed is None else seed
    )
    train_loader = DataLoader(
        TensorDataset(data.train.hankel),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        TensorDataset(data.validation.hankel),
        batch_size=config.batch_size,
        shuffle=False,
    )
    return train_loader, validation_loader


def train_proposed_methods(
    data: RingDataset,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
    show_progress: bool = True,
) -> tuple[dict[str, torch.nn.Module], dict[str, object], dict[str, float]]:
    models: dict[str, torch.nn.Module] = {
        "EDED": EDED(
            data.train.hankel.shape[1],
            config.block_ranks,
            config.d_max,
            initial_alpha=config.initial_alpha,
        ),
        "EEDD": EEDD(data.train.hankel.shape[1], config.block_ranks),
    }
    initialization_basis = pooled_left_singular_vectors(
        data.train.hankel, max(config.block_ranks)
    )
    for model in models.values():
        model.initialize_from_basis(initialization_basis)
    criteria = {
        "EDED": OrderedProjectionLoss(
            block_nested_weight=0.2,
            orthogonality_weight=1e-3,
            alpha_weight=config.alpha_weight,
        ),
        "EEDD": OrderedProjectionLoss(
            block_nested_weight=0.0,
            orthogonality_weight=1e-3,
            alpha_weight=0.0,
        ),
    }
    histories: dict[str, object] = {}
    seconds: dict[str, float] = {}
    for index, name in enumerate(("EDED", "EEDD")):
        set_seed(config.seed + index)
        # Recreate loaders so both models see the same deterministic
        # minibatch order instead of sharing an advanced generator state.
        train_loader, validation_loader = make_loaders(data, config)
        history = fit_model(
            models[name],
            train_loader,
            validation_loader,
            criteria[name],
            epochs=config.projection_epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            patience=config.patience,
            device=device,
            description=name,
            show_progress=show_progress,
        )
        histories[name] = history
        seconds[name] = float(history["elapsed_seconds"])
        models[name].cpu()
    return models, histories, seconds


def _make_neural_model(
    name: str, input_dim: int, latent_dim: int
) -> torch.nn.Module:
    if name == "MLP-AE":
        return MLPAutoencoder(input_dim, latent_dim)
    if name == "U-Net":
        return UNetAutoencoder(input_dim, latent_dim)
    if name == "TCN-AE":
        return TCNAutoencoder(input_dim, latent_dim)
    if name == "Koopman-AE":
        return KoopmanAutoencoder(input_dim, latent_dim)
    raise KeyError(name)


def train_neural_baselines(
    data: RingDataset,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
    show_progress: bool = True,
) -> tuple[
    dict[str, dict[int, torch.nn.Module]],
    dict[str, dict[int, dict[str, object]]],
    dict[str, float],
]:
    names = ("MLP-AE", "U-Net", "TCN-AE", "Koopman-AE")
    all_models: dict[str, dict[int, torch.nn.Module]] = {}
    all_histories: dict[str, dict[int, dict[str, object]]] = {}
    fit_seconds: dict[str, float] = {}
    for method_index, name in enumerate(names):
        models: dict[int, torch.nn.Module] = {}
        histories: dict[int, dict[str, object]] = {}
        started = perf_counter()
        for dimension in range(1, config.d_max + 1):
            set_seed(config.seed + 100 * (method_index + 1) + dimension)
            train_loader, validation_loader = make_loaders(data, config)
            model = _make_neural_model(
                name, data.train.hankel.shape[1], dimension
            )
            criterion = AutoencoderLoss(
                dynamics_weight=(
                    config.koopman_dynamics_weight if name == "Koopman-AE" else 0.0
                ),
                prediction_weight=(
                    config.koopman_prediction_weight if name == "Koopman-AE" else 0.0
                ),
            )
            history = fit_model(
                model,
                train_loader,
                validation_loader,
                criterion,
                epochs=config.neural_epochs,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                patience=config.patience,
                device=device,
                description=f"{name}, d={dimension}",
                show_progress=show_progress,
            )
            models[dimension] = model.cpu()
            histories[dimension] = history
        all_models[name] = models
        all_histories[name] = histories
        fit_seconds[name] = perf_counter() - started
    return all_models, all_histories, fit_seconds


def train_all_methods(
    data: RingDataset,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
    show_progress: bool = True,
) -> TrainedMethods:
    proposed, proposed_history, proposed_seconds = train_proposed_methods(
        data, config, device=device, show_progress=show_progress
    )
    neural, neural_history, neural_seconds = train_neural_baselines(
        data, config, device=device, show_progress=show_progress
    )
    return TrainedMethods(
        proposed=proposed,
        neural=neural,
        histories={**proposed_history, **neural_history},
        fit_seconds={**proposed_seconds, **neural_seconds},
    )


def train_methods_at_dimension(
    data,
    config: RingExperimentConfig,
    *,
    dimension: int,
    device: torch.device | str,
    show_progress: bool = True,
) -> FixedDimensionMethods:
    """Train every learned method once at one fixed latent dimension."""
    if not 1 <= dimension < config.block_ranks[-2]:
        raise ValueError("dimension must be positive and below the penultimate rank")
    input_dim = data.train.hankel.shape[1]
    models: dict[str, torch.nn.Module] = {
        "EDED": EDED(
            input_dim,
            config.block_ranks,
            dimension,
            initial_alpha=config.initial_alpha,
        ),
        "EEDD": EEDD(
            input_dim, (*config.block_ranks[:-1], dimension)
        ),
        "MLP-AE": MLPAutoencoder(input_dim, dimension),
        "U-Net": UNetAutoencoder(input_dim, dimension),
        "TCN-AE": TCNAutoencoder(input_dim, dimension),
        "Koopman-AE": KoopmanAutoencoder(input_dim, dimension),
    }
    initialization_basis = pooled_left_singular_vectors(
        data.train.hankel, max(config.block_ranks)
    )
    models["EDED"].initialize_from_basis(initialization_basis)
    models["EEDD"].initialize_from_basis(initialization_basis)
    criteria = {
        "EDED": OrderedProjectionLoss(
            block_nested_weight=0.2,
            orthogonality_weight=1e-3,
            alpha_weight=config.alpha_weight,
        ),
        "EEDD": OrderedProjectionLoss(
            block_nested_weight=0.0,
            orthogonality_weight=1e-3,
            alpha_weight=0.0,
        ),
    }
    for name in ("MLP-AE", "U-Net", "TCN-AE", "Koopman-AE"):
        criteria[name] = AutoencoderLoss(
            dynamics_weight=(
                config.koopman_dynamics_weight if name == "Koopman-AE" else 0.0
            ),
            prediction_weight=(
                config.koopman_prediction_weight if name == "Koopman-AE" else 0.0
            ),
        )
    histories: dict[str, dict[str, object]] = {}
    seconds: dict[str, float] = {}
    for method_index, name in enumerate(models):
        set_seed(config.seed + method_index)
        train_loader, validation_loader = make_loaders(data, config)
        epochs = (
            config.projection_epochs
            if name in {"EDED", "EEDD"}
            else config.neural_epochs
        )
        history = fit_model(
            models[name],
            train_loader,
            validation_loader,
            criteria[name],
            epochs=epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            patience=config.patience,
            device=device,
            description=f"{name}, d={dimension}",
            show_progress=show_progress,
        )
        histories[name] = history
        seconds[name] = float(history["elapsed_seconds"])
    return FixedDimensionMethods(models, histories, seconds)


def evaluate_methods(
    data: RingDataset,
    trained: TrainedMethods,
    config: RingExperimentConfig,
    *,
    device: torch.device | str,
    true_basis: torch.Tensor | None = None,
) -> RingResults:
    curves: dict[str, dict[str, np.ndarray]] = {}
    for name, model in trained.proposed.items():
        curves[name] = {
            "validation": projection_curve(
                model, data.validation.hankel, device=device
            ),
            "test": projection_curve(model, data.test.hankel, device=device),
        }
    for name, models in trained.neural.items():
        curves[name] = {
            "validation": neural_curve(
                models, data.validation.hankel, device=device
            ),
            "test": neural_curve(models, data.test.hankel, device=device),
        }

    pooled_basis = pooled_ssa_basis(data.train.hankel, config.d_max)
    curves["Pooled SSA"] = {
        "validation": pooled_ssa_curve(data.validation.hankel, pooled_basis),
        "test": pooled_ssa_curve(data.test.hankel, pooled_basis),
    }
    individual_train = individual_ssa(data.train.hankel, config.d_max)
    individual_validation = individual_ssa(data.validation.hankel, config.d_max)
    individual_test = individual_ssa(data.test.hankel, config.d_max)
    curves["Individual SSA"] = {
        "validation": individual_validation[0],
        "test": individual_test[0],
    }

    latents: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    reconstructions: dict[str, torch.Tensor] = {}
    for name, model in trained.proposed.items():
        train_output = model_outputs(model, data.train.hankel, device=device)
        test_output = model_outputs(model, data.test.hankel, device=device)
        latents[name] = (train_output["latent"], test_output["latent"])
        reconstructions[name] = decode_latent_on_device(
            model, test_output["latent"], 3, device=device
        )
    for name, models in trained.neural.items():
        train_output = model_outputs(models[3], data.train.hankel, device=device)
        test_output = model_outputs(models[3], data.test.hankel, device=device)
        latents[name] = (train_output["latent"], test_output["latent"])
        reconstructions[name] = test_output["reconstruction"]
    pooled_train = pooled_ssa_coordinates(data.train.hankel, pooled_basis)
    pooled_test = pooled_ssa_coordinates(data.test.hankel, pooled_basis)
    latents["Pooled SSA"] = (pooled_train, pooled_test)
    reconstructions["Pooled SSA"] = torch.einsum(
        "md,bdk->bmk", pooled_basis[:, :3], pooled_test[:, :3]
    )
    latents["Individual SSA"] = (individual_train[1], individual_test[1])
    # Recompute rank-three individual reconstructions because max-rank output
    # intentionally serves a different purpose.
    individual_test_d3 = individual_ssa(data.test.hankel, 3)
    reconstructions["Individual SSA"] = individual_test_d3[2]

    aligned: dict[str, torch.Tensor] = {}
    coordinate_metrics: dict[str, dict[str, float]] = {}
    for name, (train_latent, test_latent) in latents.items():
        aligned[name], coordinate_metrics[name] = align_and_score(
            train_latent,
            test_latent,
            data.train.states,
            data.test.states,
            dimension=3,
        )

    parameter_counts = {
        **{
            name: sum(parameter.numel() for parameter in model.parameters())
            for name, model in trained.proposed.items()
        },
        **{
            name: sum(
                parameter.numel() for parameter in models[3].parameters()
            )
            for name, models in trained.neural.items()
        },
    }
    summary = make_summary(
        curves=curves,
        coordinate_metrics=coordinate_metrics,
        parameter_counts=parameter_counts,
        fit_seconds=trained.fit_seconds,
        true_dimension=3,
    )
    summary["auxiliary_skip_error"] = np.nan
    unet_test_output = model_outputs(
        trained.neural["U-Net"][3], data.test.hankel, device=device
    )
    summary.loc["U-Net", "auxiliary_skip_error"] = float(
        relative_error_per_object(
            data.test.hankel, unet_test_output["skip_reconstruction"]
        ).mean()
    )
    if true_basis is None:
        true_basis = analytic_delay_basis(
            data.window_length,
            sample_rate=config.sample_rate,
            frequency=config.frequency,
        )
    common_bases = {
        "EDED": trained.proposed["EDED"].final_basis.detach().cpu(),
        "EEDD": trained.proposed["EEDD"].effective_basis().detach().cpu(),
        "Pooled SSA": pooled_basis,
    }
    distances = {
        name: subspace_distance(basis, true_basis)
        for name, basis in common_bases.items()
    }
    summary["subspace_distance_d3"] = [
        distances.get(name, np.nan) for name in summary.index
    ]
    return RingResults(
        curves=curves,
        latents=latents,
        aligned_test_states=aligned,
        coordinate_metrics=coordinate_metrics,
        reconstructions_d3=reconstructions,
        summary=summary,
        common_bases=common_bases,
        subspace_distances=distances,
    )
