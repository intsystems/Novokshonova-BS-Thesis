from __future__ import annotations

from dataclasses import dataclass, replace
from math import pi
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .continuous import (
    ContinuousEDED,
    ContinuousEEDD,
    continuous_curve,
    continuous_loss,
    interpolation_matrix,
    trapezoidal_weights,
)
from .multirate import (
    MultirateCase,
    MultirateConfig,
    MultirateDataset,
    evaluate_multirate,
    make_multirate_dataset,
    multigrid_loaders,
)
from .ring_config import RingStudyConfig
from .ring_io import project_paths, save_run_metadata, save_table
from .ring_training import atomic_torch_save, validate_checkpoint


CONTINUOUS_METHODS = ("ContinuousEDED", "ContinuousEEDD")


@dataclass
class SamplingRun:
    errors: pd.DataFrame
    consistency: pd.DataFrame
    irregular: pd.DataFrame
    durations: pd.DataFrame
    latents: dict[str, dict[str, dict[float, torch.Tensor]]]
    models: dict[str, dict[str, torch.nn.Module]]
    histories: dict[str, dict[str, Any]]
    paths: dict[str, Path]


def _models(config: RingStudyConfig) -> dict[str, torch.nn.Module]:
    prefix = tuple(rank for rank in config.model.block_ranks if rank > config.model.d_max)
    return {
        "ContinuousEDED": ContinuousEDED(
            config.model.block_ranks,
            config.model.d_max,
            n_knots=config.model.continuous_knots,
            initial_alpha=config.model.initial_alpha,
        ),
        "ContinuousEEDD": ContinuousEEDD(
            (*prefix, config.model.d_max), n_knots=config.model.continuous_knots
        ),
    }


def _safe_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _fit_continuous_resumable(
    model,
    train_cases,
    validation_cases,
    *,
    config: RingStudyConfig,
    checkpoint: Path,
    device,
    description: str,
) -> dict[str, Any]:
    """Continuous analogue of fit_resumable with periodic best/last states."""
    run_mode = config.run_mode
    payload = None
    if checkpoint.exists() and run_mode in {"load", "resume"}:
        payload = _safe_load(checkpoint)
        validate_checkpoint(
            payload,
            configuration_id=config.fingerprint(),
            model_class=type(model).__name__,
        )
    elif run_mode in {"load", "resume"}:
        raise FileNotFoundError(checkpoint)
    if run_mode == "load":
        model.load_state_dict(payload["best_model_state"])
        return {**payload["history"], "best_epoch": payload["best_epoch"], "elapsed_seconds": payload["elapsed_seconds"]}

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    history = {"train_loss": [], "validation_loss": []}
    best_loss, best_epoch, stale, start_epoch, elapsed = float("inf"), 0, 0, 1, 0.0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if payload is not None:
        model.load_state_dict(payload["last_model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        history = payload["history"]
        best_state = payload["best_model_state"]
        best_loss = float(payload["best_validation_loss"])
        best_epoch = int(payload["best_epoch"])
        stale = int(payload.get("stale_epochs", 0))
        start_epoch = int(payload["epoch"]) + 1
        elapsed = float(payload.get("elapsed_seconds", 0.0))
    started = perf_counter()

    def save(epoch: int):
        atomic_torch_save(
            {
                "checkpoint_version": 2,
                "configuration_id": config.fingerprint(),
                "model_class": type(model).__name__,
                "epoch": epoch,
                "last_model_state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "best_model_state": best_state,
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": {},
                "best_epoch": best_epoch,
                "best_validation_loss": best_loss,
                "stale_epochs": stale,
                "history": history,
                "elapsed_seconds": elapsed + perf_counter() - started,
                "versions": {"torch": torch.__version__},
                "device": str(device),
            },
            checkpoint,
        )

    from tqdm.auto import tqdm

    progress = tqdm(
        range(start_epoch, config.training.projection_epochs + 1),
        desc=description,
        disable=not config.training.show_progress,
        dynamic_ncols=True,
    )
    last_epoch = start_epoch - 1
    for epoch in progress:
        last_epoch = epoch
        for training, cases, key in (
            (True, train_cases, "train_loss"),
            (False, validation_cases, "validation_loss"),
        ):
            model.train(training)
            total, count = 0.0, 0
            for loader, grid in cases:
                for (batch,) in loader:
                    batch, grid_device = batch.to(device), grid.to(device)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training):
                        loss = continuous_loss(
                            model,
                            model(batch, grid_device),
                            batch,
                            block_weight=(config.model.block_nested_weight if isinstance(model, ContinuousEDED) else 0.0),
                            orthogonality_weight=config.model.orthogonality_weight,
                            alpha_weight=(config.model.alpha_weight if isinstance(model, ContinuousEDED) else 0.0),
                        )
                        if training:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip)
                            optimizer.step()
                    total += float(loss.detach()) * len(batch)
                    count += len(batch)
            history[key].append(total / max(count, 1))
        value = history["validation_loss"][-1]
        if value < best_loss - 1e-8:
            best_loss, best_epoch, stale = value, epoch, 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if epoch % config.training.checkpoint_every == 0:
            save(epoch)
        progress.set_postfix(val=f"{value:.3g}", best=best_epoch)
        if stale >= config.training.patience:
            break
    save(last_epoch)
    model.load_state_dict(best_state)
    model.cpu()
    return {**history, "best_epoch": best_epoch, "best_validation_loss": best_loss, "elapsed_seconds": elapsed + perf_counter() - started}


def _initialize(models, data: MultirateDataset, reference_rate: float) -> None:
    rate = min(data.train_cases, key=lambda value: abs(value - reference_rate))
    case = data.train_cases[rate]
    for model in models.values():
        model.initialize_from_ssa(case.hankel, case.grid)


def _fit_family(
    label: str,
    data: MultirateDataset,
    config: RingStudyConfig,
    checkpoint_root: Path,
    device,
):
    models = _models(config)
    _initialize(models, data, data.reference_rate)
    train_cases = multigrid_loaders(data.train_cases, batch_size=config.training.batch_size, shuffle=True, seed=config.data.seed)
    validation_cases = multigrid_loaders(data.validation_cases, batch_size=config.training.batch_size, shuffle=False, seed=config.data.seed)
    histories = {}
    for name, model in models.items():
        histories[name] = _fit_continuous_resumable(
            model,
            train_cases,
            validation_cases,
            config=config,
            checkpoint=checkpoint_root / label / f"{name.lower()}_{config.fingerprint()}.pt",
            device=device,
            description=f"06 {label}: {name}",
        )
    return models, histories


def _sampling_config(config: RingStudyConfig, *, one_rate: bool) -> MultirateConfig:
    train_rates = (config.reference_rate,) if one_rate else config.train_rates
    validation_rates = (config.reference_rate,) if one_rate else config.validation_rates
    return MultirateConfig(
        seed=config.data.seed,
        train_rates=train_rates,
        validation_rates=validation_rates,
        test_rates=config.test_rates,
        reference_rate=config.reference_rate,
        duration=config.data.duration,
        frequency=config.data.frequency,
        noise_std=config.data.noise_std,
        test_noise_std=0.0,
        window_seconds=config.data.window_seconds,
        state_step_seconds=0.1,
        n_train=config.data.n_train,
        n_validation=config.data.n_validation,
        n_test=config.data.n_test,
        batch_size=config.training.batch_size,
    )


def _functional_case(parameters, delays, starts, frequency, train_mean):
    times = starts[None, None, :] + delays[None, :, None]
    angle = 2.0 * pi * frequency * times + parameters.phase[:, None, None]
    return parameters.radius[:, None, None] * torch.cos(angle) + parameters.level[:, None, None] - train_mean


def _resample_lag(hankel: torch.Tensor, length: int) -> torch.Tensor:
    batch, _, states = hankel.shape
    values = hankel.permute(0, 2, 1).reshape(batch * states, 1, -1)
    resized = F.interpolate(values, size=length, mode="linear", align_corners=True)
    return resized.reshape(batch, states, length).permute(0, 2, 1)


def _fit_grid_baseline(data: MultirateDataset, rank: int, length: int) -> torch.Tensor:
    gram = torch.zeros(length, length)
    for case in data.train_cases.values():
        resized = _resample_lag(case.hankel, length)
        matrix = resized.permute(1, 0, 2).reshape(length, -1)
        gram += matrix @ matrix.T
    _, eigenvectors = torch.linalg.eigh(gram)
    return eigenvectors[:, -rank:].flip(1).contiguous()


@torch.no_grad()
def _grid_baseline_outputs(
    data: MultirateDataset,
    basis: torch.Tensor,
    *,
    functional: bool,
) -> tuple[pd.DataFrame, dict[float, torch.Tensor]]:
    rows, latents = [], {}
    for rate, case in data.test_cases.items():
        if functional:
            sampled = interpolation_matrix(
                case.grid, torch.linspace(0.0, 1.0, len(basis))
            ) @ basis
            weights = trapezoidal_weights(case.grid)
            weighted = weights.sqrt()[:, None] * sampled
            sampled = torch.linalg.qr(weighted, mode="reduced").Q / weights.sqrt()[:, None].clamp_min(1e-12)
            latent = torch.einsum("mr,bmk,m->brk", sampled, case.hankel, weights)
            reconstruct = lambda d: torch.einsum("mr,brk->bmk", sampled[:, :d], latent[:, :d])
        else:
            resized = _resample_lag(case.hankel, len(basis))
            latent = torch.einsum("mr,bmk->brk", basis, resized)
            reconstruct = lambda d: _resample_lag(
                torch.einsum("mr,brk->bmk", basis[:, :d], latent[:, :d]),
                case.hankel.shape[1],
            )
        latents[rate] = latent
        for dimension in range(1, basis.shape[1] + 1):
            reconstruction = reconstruct(dimension)
            error = (case.hankel - reconstruction).square().sum((1, 2)) / case.hankel.square().sum((1, 2)).clamp_min(1e-12)
            rows.append({"sample_rate": rate, "dimension": dimension, "error": float(error.mean())})
    return pd.DataFrame(rows), latents


@torch.no_grad()
def _irregular_evaluation(models, reference_case: MultirateCase, train_mean: torch.Tensor, config: RingStudyConfig, device):
    rows = []
    base_grid = reference_case.grid
    starts = torch.arange(reference_case.hankel.shape[-1], dtype=base_grid.dtype) * 0.1
    patterns = {"regular": base_grid}
    generator = torch.Generator().manual_seed(config.data.seed + 777)
    jitter = (torch.rand(base_grid.shape, generator=generator) - 0.5) * 0.5 / max(len(base_grid) - 1, 1)
    patterns["jitter"] = (base_grid + jitter).clamp(0, 1).sort().values
    for fraction in config.missing_fractions:
        keep = max(2, int(round((1.0 - fraction) * len(base_grid))))
        indices = torch.randperm(len(base_grid), generator=generator)[:keep].sort().values
        indices[0], indices[-1] = 0, len(base_grid) - 1
        patterns[f"missing_{fraction:g}"] = base_grid[indices.unique()]
    reference_latents = {}
    for pattern, normalized_grid in patterns.items():
        delays = normalized_grid * config.data.window_seconds
        hankel = _functional_case(
            reference_case.parameters,
            delays,
            starts,
            config.data.frequency,
            train_mean=train_mean,
        )
        for name, model in models.items():
            output = model(hankel.to(device), normalized_grid.to(device))
            latent = output["latent"].detach().cpu()
            if pattern == "regular":
                reference_latents[name] = latent
            common = min(latent.shape[-1], reference_latents.get(name, latent).shape[-1])
            reference = reference_latents.get(name, latent)[..., :common]
            coordinate_nrmse = torch.sqrt(
                (latent[..., :common] - reference).square().mean()
                / reference.square().mean().clamp_min(1e-12)
            )
            reconstruction_error = continuous_curve(model, hankel, normalized_grid, device=device)[2]
            rows.append(
                {"pattern": pattern, "method": name, "points": len(normalized_grid), "coordinate_NRMSE": float(coordinate_nrmse), "error_d3": float(reconstruction_error)}
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def _duration_evaluation(models, base: MultirateConfig, train_mean: torch.Tensor, config: RingStudyConfig, device):
    rows = []
    for duration in config.durations:
        current = make_multirate_dataset(replace(base, duration=duration, test_rates=(base.reference_rate,)))
        case = current.test_cases[base.reference_rate]
        case = replace(case, hankel=case.hankel + current.train_mean - train_mean)
        for name, model in models.items():
            curve = continuous_curve(model, case.hankel, case.grid, device=device)
            rows.append({"duration": duration, "method": name, "error_d3": float(curve[2]), "states": case.hankel.shape[-1]})
    return pd.DataFrame(rows)


def run_sampling_experiment(
    config: RingStudyConfig,
    *,
    project_root: Path,
    device: torch.device | str,
) -> SamplingRun:
    paths = project_paths(project_root, "06")
    errors, consistency, all_latents, all_models, all_histories = [], [], {}, {}, {}
    datasets = {}
    for label, one_rate in (("single_rate", True), ("multiple_rates", False)):
        sampling_config = _sampling_config(config, one_rate=one_rate)
        data = make_multirate_dataset(sampling_config)
        models, histories = _fit_family(label, data, config, paths["checkpoints"], device)
        result = evaluate_multirate(models, data, device=device, coordinate_dimension=3)
        baseline_basis = _fit_grid_baseline(data, config.model.d_max, config.model.continuous_knots)
        for baseline_name, functional in (("Functional Pooled SSA", True), ("Resampled Pooled SSA", False)):
            baseline_errors, baseline_latents = _grid_baseline_outputs(
                data, baseline_basis, functional=functional
            )
            baseline_errors.insert(0, "method", baseline_name)
            result.errors = pd.concat((result.errors, baseline_errors), ignore_index=True)
            result.latents[baseline_name] = baseline_latents
            reference_rate = min(baseline_latents, key=lambda value: abs(value - config.reference_rate))
            reference = baseline_latents[reference_rate][:, :3]
            denominator = reference.square().mean().clamp_min(1e-12)
            baseline_consistency = pd.DataFrame(
                {
                    "method": baseline_name,
                    "sample_rate": list(baseline_latents),
                    "coordinate_NRMSE": [
                        float(torch.sqrt((latent[:, :3] - reference).square().mean() / denominator))
                        for latent in baseline_latents.values()
                    ],
                }
            )
            result.consistency = pd.concat((result.consistency, baseline_consistency), ignore_index=True)
        result.errors.insert(0, "training_grid", label)
        result.consistency.insert(0, "training_grid", label)
        errors.append(result.errors)
        consistency.append(result.consistency)
        all_latents[label] = result.latents
        all_models[label] = models
        all_histories[label] = histories
        datasets[label] = (sampling_config, data)

    reference_case = datasets["multiple_rates"][1].test_cases[
        min(config.test_rates, key=lambda value: abs(value - config.reference_rate))
    ]
    irregular = _irregular_evaluation(
        all_models["multiple_rates"],
        reference_case,
        datasets["multiple_rates"][1].train_mean,
        config,
        device,
    )
    durations = _duration_evaluation(
        all_models["multiple_rates"],
        datasets["multiple_rates"][0],
        datasets["multiple_rates"][1].train_mean,
        config,
        device,
    )
    error_table = pd.concat(errors, ignore_index=True)
    consistency_table = pd.concat(consistency, ignore_index=True)
    save_table(error_table, paths["tables"], "sampling_errors")
    save_table(consistency_table, paths["tables"], "coordinate_consistency")
    save_table(irregular, paths["tables"], "irregular_grids")
    save_table(durations, paths["tables"], "duration_transfer")
    save_run_metadata(paths["metadata"], config=config, device=device)
    return SamplingRun(error_table, consistency_table, irregular, durations, all_latents, all_models, all_histories, paths)
