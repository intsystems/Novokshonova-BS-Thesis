from __future__ import annotations

from dataclasses import dataclass
from math import pi

import torch

from .data import RingParameters, hankelize
from .lifted import block_diagonal_average, block_hankelize
from .ring_config import RingDataConfig


@dataclass(frozen=True)
class RingPopulation:
    time: torch.Tensor
    parameters: dict[str, RingParameters]
    standard_noise: dict[str, torch.Tensor]
    split_indices: dict[str, torch.Tensor]


@dataclass(frozen=True)
class RingStudySplit:
    clean: torch.Tensor
    noisy: torch.Tensor
    centered: torch.Tensor
    clean_centered: torch.Tensor
    hankel: torch.Tensor
    clean_hankel: torch.Tensor
    states: torch.Tensor
    parameters: RingParameters
    time: torch.Tensor
    state_times: torch.Tensor
    sample_rate: float
    split_indices: torch.Tensor


@dataclass(frozen=True)
class RingStudyDataset:
    train: RingStudySplit
    validation: RingStudySplit
    test: RingStudySplit
    train_mean: torch.Tensor
    window_length: int
    step: int
    true_delay_basis: torch.Tensor
    observed_dim: int
    mixing_matrix: torch.Tensor | None


def _sample_parameters(
    count: int,
    seed: int,
    *,
    radius_scale: float = 1.0,
    level_scale: float = 1.0,
) -> RingParameters:
    generator = torch.Generator().manual_seed(seed)
    return RingParameters(
        radius=radius_scale * (0.65 + 1.15 * torch.rand(count, generator=generator)),
        phase=2.0 * pi * torch.rand(count, generator=generator),
        level=level_scale * (-1.25 + 2.5 * torch.rand(count, generator=generator)),
    )


def _state_trajectory(
    parameters: RingParameters,
    time: torch.Tensor,
    frequency: float,
) -> torch.Tensor:
    angle = 2.0 * pi * frequency * time[None, :] + parameters.phase[:, None]
    first = parameters.radius[:, None] * torch.cos(angle)
    second = parameters.radius[:, None] * torch.sin(angle)
    third = parameters.level[:, None].expand_as(first)
    return torch.stack((first, second, third), dim=1)


def make_ring_population(config: RingDataConfig) -> RingPopulation:
    """Create independent realizations and reusable unit Gaussian noise.

    The same population can be materialized at several noise levels, which
    changes only the scale of the stored noise and not the clean trajectories.
    """
    sample_count = int(round(config.duration * config.sample_rate)) + 1
    time = torch.arange(sample_count, dtype=torch.float32) / config.sample_rate
    counts = {
        "train": config.n_train,
        "validation": config.n_validation,
        "test": config.n_test,
    }
    seed_offsets = {"train": 10, "validation": 20, "test": 30}
    parameters = {
        split: _sample_parameters(
            count,
            config.seed + seed_offsets[split],
            radius_scale=config.radius_scale,
            level_scale=config.level_scale,
        )
        for split, count in counts.items()
    }
    standard_noise = {}
    for split_index, (split, count) in enumerate(counts.items()):
        generator = torch.Generator().manual_seed(config.seed + 1000 + split_index)
        standard_noise[split] = torch.randn(
            count, sample_count, generator=generator
        )
    start = 0
    split_indices = {}
    for split, count in counts.items():
        split_indices[split] = torch.arange(start, start + count)
        start += count
    return RingPopulation(time, parameters, standard_noise, split_indices)


def scalar_clean_signal(
    parameters: RingParameters,
    time: torch.Tensor,
    frequency: float,
) -> torch.Tensor:
    states = _state_trajectory(parameters, time, frequency)
    return states[:, 0] + states[:, 2]


def analytic_scalar_delay_basis(
    window_length: int,
    sample_rate: float,
    frequency: float,
) -> torch.Tensor:
    delay = torch.arange(window_length, dtype=torch.float32) / sample_rate
    omega_delay = 2.0 * pi * frequency * delay
    span = torch.stack(
        (torch.cos(omega_delay), torch.sin(omega_delay), torch.ones_like(delay)),
        dim=1,
    )
    return torch.linalg.qr(span, mode="reduced").Q


def _scalar_split(
    population: RingPopulation,
    split: str,
    *,
    config: RingDataConfig,
    noise_std: float,
    train_mean: torch.Tensor,
    window_length: int,
    step: int,
    state_times: torch.Tensor,
) -> RingStudySplit:
    parameters = population.parameters[split]
    clean = scalar_clean_signal(parameters, population.time, config.frequency)
    noisy = clean + float(noise_std) * population.standard_noise[split]
    centered = noisy - train_mean
    clean_centered = clean - train_mean
    return RingStudySplit(
        clean=clean,
        noisy=noisy,
        centered=centered,
        clean_centered=clean_centered,
        hankel=hankelize(centered, window_length, step),
        clean_hankel=hankelize(clean_centered, window_length, step),
        states=_state_trajectory(parameters, state_times, config.frequency),
        parameters=parameters,
        time=population.time,
        state_times=state_times,
        sample_rate=config.sample_rate,
        split_indices=population.split_indices[split],
    )


def materialize_scalar_dataset(
    population: RingPopulation,
    config: RingDataConfig,
    *,
    train_noise_std: float | None = None,
    validation_noise_std: float | None = None,
    test_noise_std: float | None = None,
) -> RingStudyDataset:
    train_sigma = config.noise_std if train_noise_std is None else train_noise_std
    validation_sigma = (
        train_sigma if validation_noise_std is None else validation_noise_std
    )
    test_sigma = train_sigma if test_noise_std is None else test_noise_std
    train_clean = scalar_clean_signal(
        population.parameters["train"], population.time, config.frequency
    )
    train_noisy = train_clean + float(train_sigma) * population.standard_noise["train"]
    train_mean = train_noisy.mean()
    window_length = int(round(config.window_seconds * config.sample_rate)) + 1
    step_float = config.state_step_seconds * config.sample_rate
    step = int(round(step_float))
    if abs(step_float - step) > 1e-6:
        raise ValueError("state_step_seconds * sample_rate must be integral")
    state_count = (train_noisy.shape[-1] - window_length) // step + 1
    state_times = torch.arange(state_count, dtype=torch.float32) * step / config.sample_rate
    split_kwargs = dict(
        config=config,
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        state_times=state_times,
    )
    return RingStudyDataset(
        train=_scalar_split(
            population, "train", noise_std=train_sigma, **split_kwargs
        ),
        validation=_scalar_split(
            population, "validation", noise_std=validation_sigma, **split_kwargs
        ),
        test=_scalar_split(
            population, "test", noise_std=test_sigma, **split_kwargs
        ),
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        true_delay_basis=analytic_scalar_delay_basis(
            window_length, config.sample_rate, config.frequency
        ),
        observed_dim=1,
        mixing_matrix=None,
    )


def make_scalar_ring_dataset(config: RingDataConfig) -> RingStudyDataset:
    population = make_ring_population(config)
    return materialize_scalar_dataset(population, config)


def make_mixing_matrix(observed_dim: int, seed: int) -> torch.Tensor:
    if observed_dim == 1:
        return torch.tensor([[1.0, 0.0, 1.0]])
    if observed_dim < 3:
        raise ValueError("observed_dim must be one or at least three")
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(
        torch.randn(observed_dim, 3, generator=generator), mode="reduced"
    ).Q


def _block_true_basis(
    mixing_matrix: torch.Tensor,
    window_length: int,
    sample_rate: float,
    frequency: float,
) -> torch.Tensor:
    blocks = []
    for lag in range(window_length):
        angle = 2.0 * pi * frequency * lag / sample_rate
        c, s = torch.cos(torch.tensor(angle)), torch.sin(torch.tensor(angle))
        transition = torch.tensor(
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            dtype=mixing_matrix.dtype,
        )
        blocks.append(mixing_matrix @ transition)
    return torch.linalg.qr(torch.cat(blocks, dim=0), mode="reduced").Q


def make_multichannel_ring_dataset(
    config: RingDataConfig,
    observed_dim: int,
    *,
    mixing_seed: int = 2026,
) -> RingStudyDataset:
    population = make_ring_population(config)
    mixing = make_mixing_matrix(observed_dim, config.seed + mixing_seed)
    window_length = int(round(config.window_seconds * config.sample_rate)) + 1
    step_float = config.state_step_seconds * config.sample_rate
    step = int(round(step_float))
    if abs(step_float - step) > 1e-6:
        raise ValueError("state_step_seconds * sample_rate must be integral")
    full_states = {
        split: _state_trajectory(parameters, population.time, config.frequency)
        for split, parameters in population.parameters.items()
    }
    clean = {
        split: torch.einsum("pc,bct->bpt", mixing, states)
        for split, states in full_states.items()
    }
    noisy = {}
    for split_index, split in enumerate(("train", "validation", "test")):
        generator = torch.Generator().manual_seed(config.seed + 3000 + split_index)
        noisy[split] = clean[split] + config.noise_std * torch.randn(
            clean[split].shape, generator=generator
        )
    train_mean = noisy["train"].mean(dim=(0, 2), keepdim=True)
    state_count = (noisy["train"].shape[-1] - window_length) // step + 1
    state_times = torch.arange(state_count, dtype=torch.float32) * step / config.sample_rate

    def build(split: str) -> RingStudySplit:
        centered = noisy[split] - train_mean
        clean_centered = clean[split] - train_mean
        return RingStudySplit(
            clean=clean[split],
            noisy=noisy[split],
            centered=centered,
            clean_centered=clean_centered,
            hankel=block_hankelize(centered, window_length, step),
            clean_hankel=block_hankelize(clean_centered, window_length, step),
            states=_state_trajectory(
                population.parameters[split], state_times, config.frequency
            ),
            parameters=population.parameters[split],
            time=population.time,
            state_times=state_times,
            sample_rate=config.sample_rate,
            split_indices=population.split_indices[split],
        )

    return RingStudyDataset(
        train=build("train"),
        validation=build("validation"),
        test=build("test"),
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        true_delay_basis=_block_true_basis(
            mixing, window_length, config.sample_rate, config.frequency
        ),
        observed_dim=observed_dim,
        mixing_matrix=mixing,
    )


def reconstruct_series(
    hankel: torch.Tensor,
    dataset: RingStudyDataset,
) -> torch.Tensor:
    if dataset.observed_dim == 1:
        from .data import diagonal_average

        return diagonal_average(hankel, dataset.step)
    return block_diagonal_average(
        hankel,
        observed_dim=dataset.observed_dim,
        window_length=dataset.window_length,
        step=dataset.step,
    )
