from __future__ import annotations

from dataclasses import dataclass
from math import pi

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .continuous import continuous_curve
from .data import RingParameters, hankelize


@dataclass(frozen=True)
class MultirateConfig:
    seed: int = 42
    train_rates: tuple[float, ...] = (40.0, 80.0, 160.0)
    validation_rates: tuple[float, ...] = (60.0, 120.0)
    test_rates: tuple[float, ...] = (40.0, 50.0, 80.0, 100.0, 160.0, 200.0)
    reference_rate: float = 100.0
    duration: float = 12.0
    frequency: float = 0.5
    noise_std: float = 0.01
    test_noise_std: float = 0.0
    window_seconds: float = 4.0
    state_step_seconds: float = 0.1
    n_train: int = 42
    n_validation: int = 18
    n_test: int = 12
    batch_size: int = 7


@dataclass(frozen=True)
class MultirateCase:
    sample_rate: float
    raw: torch.Tensor
    hankel: torch.Tensor
    grid: torch.Tensor
    parameters: RingParameters


@dataclass(frozen=True)
class MultirateDataset:
    train_cases: dict[float, MultirateCase]
    validation_cases: dict[float, MultirateCase]
    test_cases: dict[float, MultirateCase]
    assignments: dict[str, dict[float, torch.Tensor]]
    train_mean: torch.Tensor
    reference_rate: float


@dataclass
class MultirateResults:
    errors: pd.DataFrame
    consistency: pd.DataFrame
    latents: dict[str, dict[float, torch.Tensor]]


def _parameters(count: int, seed: int) -> RingParameters:
    generator = torch.Generator().manual_seed(seed)
    return RingParameters(
        0.65 + 1.15 * torch.rand(count, generator=generator),
        2.0 * pi * torch.rand(count, generator=generator),
        -1.25 + 2.5 * torch.rand(count, generator=generator),
    )


def _subset(parameters: RingParameters, indices: torch.Tensor) -> RingParameters:
    return RingParameters(
        parameters.radius[indices], parameters.phase[indices], parameters.level[indices]
    )


def _sample(parameters, rate, config, noise_seed, *, noise_std=None):
    time = torch.arange(int(round(config.duration * rate)) + 1) / rate
    angle = 2.0 * pi * config.frequency * time[None] + parameters.phase[:, None]
    clean = parameters.radius[:, None] * torch.cos(angle) + parameters.level[:, None]
    resolved_noise = config.noise_std if noise_std is None else float(noise_std)
    if resolved_noise == 0.0:
        return clean
    generator = torch.Generator().manual_seed(noise_seed)
    return clean + resolved_noise * torch.randn(clean.shape, generator=generator)


def _case(raw, parameters, rate, train_mean, config):
    window = int(round(config.window_seconds * rate)) + 1
    step_float = config.state_step_seconds * rate
    step = int(round(step_float))
    if abs(step - step_float) > 1e-6:
        raise ValueError("state_step_seconds * sample_rate must be an integer")
    return MultirateCase(
        sample_rate=rate,
        raw=raw,
        hankel=hankelize(raw - train_mean, window, step),
        grid=torch.linspace(0.0, 1.0, window),
        parameters=parameters,
    )


def _assigned_cases(count, rates, parameter_seed, assignment_seed, config, train_mean=None):
    parameters = _parameters(count, parameter_seed)
    permutation = torch.randperm(count, generator=torch.Generator().manual_seed(assignment_seed))
    raw_cases, assignments = {}, {}
    for index, rate in enumerate(rates):
        indices = permutation[index:: len(rates)].sort().values
        assignments[rate] = indices
        subset = _subset(parameters, indices)
        raw_cases[rate] = (
            _sample(subset, rate, config, assignment_seed + 1000 + index), subset
        )
    if train_mean is None:
        train_mean = torch.cat([raw.mean(1) for raw, _ in raw_cases.values()]).mean()
    cases = {
        rate: _case(raw, subset, rate, train_mean, config)
        for rate, (raw, subset) in raw_cases.items()
    }
    return cases, assignments, train_mean


def make_multirate_dataset(config: MultirateConfig) -> MultirateDataset:
    train, train_assignments, train_mean = _assigned_cases(
        config.n_train, config.train_rates, config.seed + 10, config.seed + 11, config
    )
    validation, validation_assignments, _ = _assigned_cases(
        config.n_validation,
        config.validation_rates,
        config.seed + 20,
        config.seed + 21,
        config,
        train_mean,
    )
    test_parameters = _parameters(config.n_test, config.seed + 30)
    test = {
        rate: _case(
            _sample(
                test_parameters,
                rate,
                config,
                config.seed + 3000 + index,
                noise_std=config.test_noise_std,
            ),
            test_parameters,
            rate,
            train_mean,
            config,
        )
        for index, rate in enumerate(config.test_rates)
    }
    return MultirateDataset(
        train, validation, test,
        {"train": train_assignments, "validation": validation_assignments},
        train_mean,
        config.reference_rate,
    )


def multigrid_loaders(cases, *, batch_size, shuffle, seed):
    result = []
    for index, rate in enumerate(sorted(cases)):
        generator = torch.Generator().manual_seed(seed + index)
        loader = DataLoader(
            TensorDataset(cases[rate].hankel),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator if shuffle else None,
        )
        result.append((loader, cases[rate].grid))
    return result


@torch.no_grad()
def evaluate_multirate(models, data, *, device, coordinate_dimension=3):
    errors = []
    latents = {name: {} for name in models}
    for rate, case in data.test_cases.items():
        for name, model in models.items():
            curve = continuous_curve(model, case.hankel, case.grid, device=device)
            model.eval().to(device)
            output = model(case.hankel.to(device), case.grid.to(device))
            latents[name][rate] = output["latent"].detach().cpu()
            for dimension, error in enumerate(curve, 1):
                errors.append(
                    {"method": name, "sample_rate": rate, "dimension": dimension, "error": error}
                )
    reference_rate = min(
        data.test_cases, key=lambda value: abs(value - data.reference_rate)
    )
    consistency = []
    for method, by_rate in latents.items():
        reference = by_rate[reference_rate][:, :coordinate_dimension]
        denominator = reference.square().mean().clamp_min(1e-12)
        for rate, latent in by_rate.items():
            nrmse = torch.sqrt(
                (latent[:, :coordinate_dimension] - reference).square().mean() / denominator
            )
            consistency.append(
                {"method": method, "sample_rate": rate, "coordinate_NRMSE": float(nrmse)}
            )
    return MultirateResults(pd.DataFrame(errors), pd.DataFrame(consistency), latents)
