from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .continuous import trapezoidal_weights
from .models import decode_with_basis, encode_with_basis
from .ring_metrics import mean_relative_error


@dataclass(frozen=True)
class SpectralBasis:
    name: str
    basis: torch.Tensor
    fit_seconds: float
    coefficients: int
    weights: torch.Tensor | None = None
    reference_length: int | None = None


def _leading_eigenvectors(covariance: torch.Tensor, rank: int) -> torch.Tensor:
    if rank > covariance.shape[0]:
        raise ValueError("rank exceeds the input dimension")
    _, vectors = torch.linalg.eigh(covariance.double().cpu())
    return vectors[:, -rank:].flip(1).float().contiguous()


def accumulated_gram(
    matrices: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    relative_object_weights: bool,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Accumulate X X^T without concatenating all trajectory matrices."""
    iterable = list(matrices) if not isinstance(matrices, torch.Tensor) else list(matrices)
    if not iterable:
        raise ValueError("at least one trajectory matrix is required")
    input_dim = iterable[0].shape[0]
    gram = torch.zeros(input_dim, input_dim, dtype=torch.float64)
    for matrix in iterable:
        current = matrix.detach().double().cpu()
        if current.shape[0] != input_dim:
            raise ValueError("all matrices must share the lag dimension")
        scale = current.square().sum() + eps if relative_object_weights else 1.0
        gram.addmm_(current, current.T, beta=1.0, alpha=float(1.0 / scale))
    return gram


def fit_pooled_ssa(
    train_hankel: torch.Tensor,
    rank: int,
    *,
    weighted_by_object: bool = False,
    eps: float = 1e-8,
) -> SpectralBasis:
    started = perf_counter()
    gram = accumulated_gram(
        train_hankel,
        relative_object_weights=weighted_by_object,
        eps=eps,
    )
    basis = _leading_eigenvectors(gram, rank)
    return SpectralBasis(
        name="Weighted Pooled SSA" if weighted_by_object else "Pooled SSA",
        basis=basis,
        fit_seconds=perf_counter() - started,
        coefficients=basis.numel(),
    )


def fit_functional_pooled_ssa(
    train_hankel: torch.Tensor,
    grid: torch.Tensor,
    rank: int,
    *,
    weighted_by_object: bool = False,
    eps: float = 1e-8,
) -> SpectralBasis:
    started = perf_counter()
    weights = trapezoidal_weights(grid.detach().cpu()).double()
    root = weights.sqrt()
    gram = accumulated_gram(
        train_hankel,
        relative_object_weights=weighted_by_object,
        eps=eps,
    )
    weighted_gram = root[:, None] * gram * root[None, :]
    weighted_modes = _leading_eigenvectors(weighted_gram, rank).double()
    basis = weighted_modes / root[:, None].clamp_min(eps)
    return SpectralBasis(
        name="Functional Pooled SSA",
        basis=basis.float(),
        fit_seconds=perf_counter() - started,
        coefficients=basis.numel(),
        weights=weights.float(),
        reference_length=len(grid),
    )


def spectral_coordinates(hankel: torch.Tensor, model: SpectralBasis) -> torch.Tensor:
    x = hankel.detach().cpu()
    basis = model.basis.cpu()
    if model.weights is None:
        return encode_with_basis(x, basis)
    return torch.einsum("mr,bmk,m->brk", basis, x, model.weights.cpu())


def spectral_reconstruction(
    hankel: torch.Tensor,
    model: SpectralBasis,
    dimension: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    coordinates = spectral_coordinates(hankel, model)
    reconstruction = decode_with_basis(
        coordinates[:, :dimension], model.basis[:, :dimension].cpu()
    )
    return coordinates, reconstruction


def spectral_curve(
    hankel: torch.Tensor,
    model: SpectralBasis,
) -> np.ndarray:
    coordinates = spectral_coordinates(hankel, model)
    values = []
    for dimension in range(1, model.basis.shape[1] + 1):
        reconstruction = decode_with_basis(
            coordinates[:, :dimension], model.basis[:, :dimension].cpu()
        )
        values.append(
            mean_relative_error(
                hankel.cpu(), reconstruction, weights=model.weights
            )
        )
    return np.asarray(values)


def _resample_lag(hankel: torch.Tensor, output_length: int) -> torch.Tensor:
    batch, lag, states = hankel.shape
    reshaped = hankel.permute(0, 2, 1).reshape(batch * states, 1, lag)
    sampled = F.interpolate(
        reshaped,
        size=output_length,
        mode="linear",
        align_corners=True,
    )
    return sampled.reshape(batch, states, output_length).permute(0, 2, 1)


def fit_resampled_pooled_ssa(
    train_hankel: torch.Tensor,
    rank: int,
    *,
    reference_length: int,
    weighted_by_object: bool = False,
) -> SpectralBasis:
    reference = _resample_lag(train_hankel.cpu(), reference_length)
    fitted = fit_pooled_ssa(
        reference, rank, weighted_by_object=weighted_by_object
    )
    return SpectralBasis(
        name="Resampled Pooled SSA",
        basis=fitted.basis,
        fit_seconds=fitted.fit_seconds,
        coefficients=fitted.coefficients,
        reference_length=reference_length,
    )


def resampled_coordinates_and_reconstruction(
    hankel: torch.Tensor,
    model: SpectralBasis,
    dimension: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model.reference_length is None:
        raise ValueError("reference_length is required for resampling")
    original_length = hankel.shape[1]
    reference = _resample_lag(hankel.cpu(), model.reference_length)
    coordinates = encode_with_basis(reference, model.basis.cpu())
    reconstruction_reference = decode_with_basis(
        coordinates[:, :dimension], model.basis[:, :dimension].cpu()
    )
    return coordinates, _resample_lag(reconstruction_reference, original_length)


def resampled_curve(hankel: torch.Tensor, model: SpectralBasis) -> np.ndarray:
    return np.asarray(
        [
            mean_relative_error(
                hankel.cpu(),
                resampled_coordinates_and_reconstruction(hankel, model, dimension)[1],
            )
            for dimension in range(1, model.basis.shape[1] + 1)
        ]
    )


def individual_ssa_outputs(
    hankel: torch.Tensor,
    max_rank: int,
) -> tuple[np.ndarray, torch.Tensor, list[torch.Tensor]]:
    curves, coordinates, bases = [], [], []
    for matrix in hankel.detach().cpu():
        left, singular, right_t = torch.linalg.svd(matrix, full_matrices=False)
        rank = min(max_rank, len(singular))
        bases.append(left[:, :rank])
        coordinates.append(singular[:rank, None] * right_t[:rank])
        object_curve = []
        for dimension in range(1, rank + 1):
            reconstruction = (
                left[:, :dimension] * singular[:dimension]
            ) @ right_t[:dimension]
            object_curve.append(
                mean_relative_error(matrix[None], reconstruction[None])
            )
        if rank < max_rank:
            object_curve.extend([object_curve[-1]] * (max_rank - rank))
            coordinates[-1] = F.pad(coordinates[-1], (0, 0, 0, max_rank - rank))
        curves.append(object_curve)
    return np.asarray(curves).mean(axis=0), torch.stack(coordinates), bases
