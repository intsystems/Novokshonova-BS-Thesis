from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import RingParameters, make_ring_signals
from .experiment import RingExperimentConfig


@dataclass(frozen=True)
class LiftedRingSplit:
    raw: torch.Tensor
    centered: torch.Tensor
    hankel: torch.Tensor
    states: torch.Tensor
    parameters: RingParameters


@dataclass(frozen=True)
class LiftedRingDataset:
    train: LiftedRingSplit
    validation: LiftedRingSplit
    test: LiftedRingSplit
    time: torch.Tensor
    state_times: torch.Tensor
    train_mean: torch.Tensor
    mixing_matrix: torch.Tensor
    true_block_basis: torch.Tensor
    window_length: int
    step: int
    observed_dim: int


@dataclass(frozen=True)
class LiftedRingConfig(RingExperimentConfig):
    """Configuration for a three-dimensional system observed in R^p."""

    observed_dim: int = 15
    mixing_seed: int = 2026
    window_seconds: float = 1.0
    state_step_seconds: float = 0.04
    batch_size: int = 4
    projection_epochs: int = 140
    neural_epochs: int = 120
    patience: int = 20


def make_mixing_matrix(observed_dim: int, *, seed: int) -> torch.Tensor:
    """Return a well-conditioned p x 3 matrix with comparable channel scale."""
    if observed_dim < 3:
        raise ValueError("observed_dim must be at least three")
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(observed_dim, 3, generator=generator)
    orthonormal = torch.linalg.qr(gaussian, mode="reduced").Q
    return orthonormal * (observed_dim / 3.0) ** 0.5


def hidden_ring_trajectory(
    parameters: RingParameters,
    time: torch.Tensor,
    *,
    frequency: float,
) -> torch.Tensor:
    angle = 2.0 * torch.pi * frequency * time[None, :] + parameters.phase[:, None]
    first = parameters.radius[:, None] * torch.cos(angle)
    second = parameters.radius[:, None] * torch.sin(angle)
    third = parameters.level[:, None].expand_as(first)
    return torch.stack([first, second, third], dim=1)


def block_hankelize(
    signals: torch.Tensor, window_length: int, step: int
) -> torch.Tensor:
    """Stack p-channel delay vectors into [object, p*lag, state]."""
    if signals.ndim != 3:
        raise ValueError("signals must have shape [object, channel, time]")
    windows = signals.unfold(-1, window_length, step)
    # [B, p, K, m] -> [B, m, p, K] -> [B, m*p, K].
    return windows.permute(0, 3, 1, 2).reshape(
        signals.shape[0], window_length * signals.shape[1], windows.shape[2]
    )


def block_diagonal_average(
    hankel: torch.Tensor,
    *,
    observed_dim: int,
    window_length: int,
    step: int,
) -> torch.Tensor:
    """Invert a lag-major block-Hankel matrix to [object, channel, time]."""
    if hankel.shape[1] != observed_dim * window_length:
        raise ValueError("block-Hankel lag dimension is inconsistent")
    batch, _, positions = hankel.shape
    blocks = hankel.reshape(batch, window_length, observed_dim, positions)
    signal_length = (positions - 1) * step + window_length
    signal = hankel.new_zeros(batch, observed_dim, signal_length)
    counts = hankel.new_zeros(signal_length)
    position_ids = torch.arange(positions, device=hankel.device)
    for lag_index in range(window_length):
        indices = lag_index + step * position_ids
        signal.index_add_(2, indices, blocks[:, lag_index])
        counts.index_add_(0, indices, torch.ones_like(indices, dtype=hankel.dtype))
    return signal / counts.clamp_min(1.0)


def block_observability_basis(
    mixing_matrix: torch.Tensor,
    *,
    window_length: int,
    sample_rate: float,
    frequency: float,
) -> torch.Tensor:
    """Exact three-dimensional column space of clean block-delay vectors."""
    blocks = []
    for lag in range(window_length):
        angle = 2.0 * torch.pi * frequency * lag / sample_rate
        cosine = torch.cos(torch.as_tensor(angle))
        sine = torch.sin(torch.as_tensor(angle))
        transition = torch.tensor(
            [
                [cosine, -sine, 0.0],
                [sine, cosine, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=mixing_matrix.dtype,
        )
        blocks.append(mixing_matrix @ transition)
    observability = torch.cat(blocks, dim=0)
    return torch.linalg.qr(observability, mode="reduced").Q


def _sample_split(
    n_objects: int,
    *,
    object_seed: int,
    noise_seed: int,
    config: LiftedRingConfig,
    mixing_matrix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, RingParameters]:
    time, _, parameters = make_ring_signals(
        n_objects,
        sample_rate=config.sample_rate,
        duration=config.duration,
        frequency=config.frequency,
        noise_std=0.0,
        seed=object_seed,
    )
    states = hidden_ring_trajectory(
        parameters, time, frequency=config.frequency
    )
    clean = torch.einsum("pc,bcn->bpn", mixing_matrix, states)
    generator = torch.Generator().manual_seed(noise_seed)
    noisy = clean + config.noise_std * torch.randn(
        clean.shape, generator=generator, dtype=clean.dtype
    )
    return time, noisy, parameters


def _make_split(
    raw: torch.Tensor,
    parameters: RingParameters,
    *,
    train_mean: torch.Tensor,
    config: LiftedRingConfig,
    window_length: int,
    step: int,
    state_times: torch.Tensor,
) -> LiftedRingSplit:
    centered = raw - train_mean
    states = hidden_ring_trajectory(
        parameters, state_times, frequency=config.frequency
    )
    return LiftedRingSplit(
        raw=raw,
        centered=centered,
        hankel=block_hankelize(centered, window_length, step),
        states=states,
        parameters=parameters,
    )


def make_lifted_ring_dataset(config: LiftedRingConfig) -> LiftedRingDataset:
    mixing_matrix = make_mixing_matrix(
        config.observed_dim, seed=config.mixing_seed
    )
    time, train_raw, train_parameters = _sample_split(
        config.n_train,
        object_seed=10,
        noise_seed=110,
        config=config,
        mixing_matrix=mixing_matrix,
    )
    _, validation_raw, validation_parameters = _sample_split(
        config.n_validation,
        object_seed=20,
        noise_seed=120,
        config=config,
        mixing_matrix=mixing_matrix,
    )
    _, test_raw, test_parameters = _sample_split(
        config.n_test,
        object_seed=30,
        noise_seed=130,
        config=config,
        mixing_matrix=mixing_matrix,
    )
    train_mean = train_raw.mean(dim=(0, 2), keepdim=True)
    window_length = int(round(config.window_seconds * config.sample_rate)) + 1
    step = int(round(config.state_step_seconds * config.sample_rate))
    state_count = (train_raw.shape[-1] - window_length) // step + 1
    state_times = torch.arange(state_count, dtype=torch.float32) * step / config.sample_rate
    kwargs = dict(
        train_mean=train_mean,
        config=config,
        window_length=window_length,
        step=step,
        state_times=state_times,
    )
    true_basis = block_observability_basis(
        mixing_matrix,
        window_length=window_length,
        sample_rate=config.sample_rate,
        frequency=config.frequency,
    )
    return LiftedRingDataset(
        train=_make_split(train_raw, train_parameters, **kwargs),
        validation=_make_split(validation_raw, validation_parameters, **kwargs),
        test=_make_split(test_raw, test_parameters, **kwargs),
        time=time,
        state_times=state_times,
        train_mean=train_mean,
        mixing_matrix=mixing_matrix,
        true_block_basis=true_basis,
        window_length=window_length,
        step=step,
        observed_dim=config.observed_dim,
    )
