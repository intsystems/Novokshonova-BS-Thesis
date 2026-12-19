from __future__ import annotations

from dataclasses import dataclass
from math import pi

import torch

from .data import hankelize
from .generic import TrajectoryDataset, TrajectorySplit


@dataclass(frozen=True)
class ComplexSystemConfig:
    seed: int = 42
    parameter_seed: int = 31
    noise_seed: int = 32
    sample_rate: float = 100.0
    duration: float = 18.0
    noise_std: float = 0.02
    n_train: int = 64
    n_validation: int = 16
    n_test: int = 16
    window_seconds: float = 3.0
    state_step_seconds: float = 0.04


def make_parameters(count: int, *, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)

    def uniform(low, high):
        return low + (high - low) * torch.rand(count, generator=generator)

    return {
        "slow_frequency": uniform(0.18, 0.38),
        "fast_frequency": uniform(0.85, 1.65),
        "modulation_frequency": uniform(0.025, 0.075),
        "slow_amplitude": uniform(0.7, 1.3),
        "fast_amplitude": uniform(0.15, 0.45),
        "phase_slow": uniform(0.0, 2.0 * pi),
        "phase_fast": uniform(0.0, 2.0 * pi),
        "phase_modulation": uniform(0.0, 2.0 * pi),
        "baseline": uniform(-0.3, 0.3),
    }


def sample_signals(
    parameters: dict[str, torch.Tensor],
    *,
    sample_rate: float,
    duration: float,
    noise_std: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    time = torch.arange(int(round(duration * sample_rate)) + 1) / sample_rate

    def column(name):
        return parameters[name][:, None]

    modulation = 2.0 * pi * column("modulation_frequency") * time + column("phase_modulation")
    slow_phase = 2.0 * pi * column("slow_frequency") * time + 0.35 * torch.sin(modulation) + column("phase_slow")
    fast_phase = 2.0 * pi * column("fast_frequency") * time + 0.12 * torch.sin(0.7 * modulation) + column("phase_fast")
    slow = column("slow_amplitude") * (1.0 + 0.12 * torch.sin(modulation)) * torch.sin(slow_phase)
    fast = column("fast_amplitude") * torch.sin(fast_phase)
    signal = column("baseline") + slow + fast + 0.08 * torch.sin(2.0 * slow_phase + 0.4)
    generator = torch.Generator().manual_seed(seed)
    signal = signal + noise_std * torch.randn(signal.shape, generator=generator)
    return time, signal


def make_complex_dataset(config: ComplexSystemConfig) -> TrajectoryDataset:
    count = config.n_train + config.n_validation + config.n_test
    parameters = make_parameters(count, seed=config.parameter_seed)
    _, raw = sample_signals(
        parameters,
        sample_rate=config.sample_rate,
        duration=config.duration,
        noise_std=config.noise_std,
        seed=config.noise_seed,
    )
    train_raw = raw[: config.n_train]
    validation_raw = raw[config.n_train : config.n_train + config.n_validation]
    test_raw = raw[-config.n_test :]
    train_mean = train_raw.mean()
    window_length = int(round(config.window_seconds * config.sample_rate)) + 1
    step = int(round(config.state_step_seconds * config.sample_rate))

    def split(values):
        centered = values - train_mean
        return TrajectorySplit(values, centered, hankelize(centered, window_length, step))

    return TrajectoryDataset(
        train=split(train_raw),
        validation=split(validation_raw),
        test=split(test_raw),
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        sample_rate=config.sample_rate,
    )
