from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RingParameters:
    radius: torch.Tensor
    phase: torch.Tensor
    level: torch.Tensor


@dataclass(frozen=True)
class RingSplit:
    raw: torch.Tensor
    centered: torch.Tensor
    hankel: torch.Tensor
    states: torch.Tensor
    parameters: RingParameters


@dataclass(frozen=True)
class RingDataset:
    train: RingSplit
    validation: RingSplit
    test: RingSplit
    time: torch.Tensor
    state_times: torch.Tensor
    train_mean: torch.Tensor
    window_length: int
    step: int


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hankelize(signals: torch.Tensor, window_length: int, step: int) -> torch.Tensor:
    """Return Hankel matrices with shape [object, lag, state]."""
    if signals.ndim != 2:
        raise ValueError("signals must have shape [object, time]")
    if not 1 < window_length <= signals.shape[-1]:
        raise ValueError("invalid window_length")
    if step < 1:
        raise ValueError("step must be positive")
    return signals.unfold(-1, window_length, step).transpose(1, 2).contiguous()


def diagonal_average(hankel: torch.Tensor, step: int) -> torch.Tensor:
    """Map [object, lag, state] matrices back to time series."""
    if hankel.ndim != 3:
        raise ValueError("hankel must have shape [object, lag, state]")
    batch, lag, positions = hankel.shape
    signal_length = (positions - 1) * step + lag
    signal = hankel.new_zeros(batch, signal_length)
    counts = hankel.new_zeros(signal_length)
    position_ids = torch.arange(positions, device=hankel.device)
    for lag_index in range(lag):
        indices = lag_index + step * position_ids
        signal.index_add_(1, indices, hankel[:, lag_index, :])
        counts.index_add_(0, indices, torch.ones_like(indices, dtype=hankel.dtype))
    return signal / counts.clamp_min(1.0)


def make_ring_signals(
    n_objects: int,
    *,
    sample_rate: float,
    duration: float,
    frequency: float,
    noise_std: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, RingParameters]:
    """Generate oscillator-plus-level signals with paired clean mean zero."""
    if n_objects < 2 or n_objects % 2:
        raise ValueError("n_objects must be a positive even integer")
    generator = torch.Generator().manual_seed(seed)
    half = n_objects // 2
    radius = 0.65 + 1.15 * torch.rand(half, generator=generator)
    phase = 2.0 * torch.pi * torch.rand(half, generator=generator)
    level = -1.25 + 2.5 * torch.rand(half, generator=generator)

    radius = torch.cat([radius, radius])
    phase = torch.cat([phase, torch.remainder(phase + torch.pi, 2.0 * torch.pi)])
    level = torch.cat([level, -level])
    parameters = RingParameters(radius=radius, phase=phase, level=level)

    sample_count = int(round(duration * sample_rate)) + 1
    time = torch.arange(sample_count, dtype=torch.float32) / sample_rate
    angle = 2.0 * torch.pi * frequency * time[None, :] + phase[:, None]
    clean = radius[:, None] * torch.cos(angle) + level[:, None]
    noise = noise_std * torch.randn(clean.shape, generator=generator)
    return time, clean + noise, parameters


def ring_states(
    parameters: RingParameters,
    state_times: torch.Tensor,
    *,
    frequency: float,
    centering_mean: torch.Tensor,
) -> torch.Tensor:
    """True three-dimensional states [object, coordinate, time]."""
    angle = (
        2.0 * torch.pi * frequency * state_times[None, :]
        + parameters.phase[:, None]
    )
    first = parameters.radius[:, None] * torch.cos(angle)
    second = parameters.radius[:, None] * torch.sin(angle)
    third = (parameters.level - centering_mean).unsqueeze(1).expand_as(first)
    return torch.stack([first, second, third], dim=1)


def analytic_delay_basis(
    window_length: int,
    *,
    sample_rate: float,
    frequency: float,
) -> torch.Tensor:
    delay = torch.arange(window_length, dtype=torch.float32) / sample_rate
    angle = 2.0 * torch.pi * frequency * delay
    basis = torch.stack(
        [torch.cos(angle), torch.sin(angle), torch.ones_like(angle)], dim=1
    )
    return torch.linalg.qr(basis, mode="reduced").Q


def _build_split(
    raw: torch.Tensor,
    parameters: RingParameters,
    *,
    train_mean: torch.Tensor,
    window_length: int,
    step: int,
    state_times: torch.Tensor,
    frequency: float,
) -> RingSplit:
    centered = raw - train_mean
    return RingSplit(
        raw=raw,
        centered=centered,
        hankel=hankelize(centered, window_length, step),
        states=ring_states(
            parameters,
            state_times,
            frequency=frequency,
            centering_mean=train_mean,
        ),
        parameters=parameters,
    )


def make_ring_dataset(
    *,
    n_train: int = 40,
    n_validation: int = 12,
    n_test: int = 12,
    sample_rate: float = 50.0,
    duration: float = 12.0,
    frequency: float = 0.5,
    noise_std: float = 0.01,
    window_seconds: float = 4.0,
    state_step_seconds: float = 0.04,
    train_seed: int = 10,
    validation_seed: int = 20,
    test_seed: int = 30,
) -> RingDataset:
    time, train_raw, train_parameters = make_ring_signals(
        n_train,
        sample_rate=sample_rate,
        duration=duration,
        frequency=frequency,
        noise_std=noise_std,
        seed=train_seed,
    )
    _, validation_raw, validation_parameters = make_ring_signals(
        n_validation,
        sample_rate=sample_rate,
        duration=duration,
        frequency=frequency,
        noise_std=noise_std,
        seed=validation_seed,
    )
    _, test_raw, test_parameters = make_ring_signals(
        n_test,
        sample_rate=sample_rate,
        duration=duration,
        frequency=frequency,
        noise_std=noise_std,
        seed=test_seed,
    )
    train_mean = train_raw.mean()
    window_length = int(round(window_seconds * sample_rate)) + 1
    step = int(round(state_step_seconds * sample_rate))
    state_count = (train_raw.shape[1] - window_length) // step + 1
    state_times = torch.arange(state_count, dtype=torch.float32) * step / sample_rate
    kwargs = dict(
        train_mean=train_mean,
        window_length=window_length,
        step=step,
        state_times=state_times,
        frequency=frequency,
    )
    return RingDataset(
        train=_build_split(train_raw, train_parameters, **kwargs),
        validation=_build_split(validation_raw, validation_parameters, **kwargs),
        test=_build_split(test_raw, test_parameters, **kwargs),
        time=time,
        state_times=state_times,
        train_mean=train_mean,
        window_length=window_length,
        step=step,
    )
