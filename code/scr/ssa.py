from __future__ import annotations

import numpy as np
import torch

from .losses import relative_error_per_object
from .models import decode_with_basis, encode_with_basis, pooled_left_singular_vectors


@torch.no_grad()
def pooled_ssa_basis(train_hankel: torch.Tensor, rank: int) -> torch.Tensor:
    return pooled_left_singular_vectors(train_hankel, rank)


@torch.no_grad()
def pooled_ssa_coordinates(hankel: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return encode_with_basis(hankel.cpu(), basis.cpu())


@torch.no_grad()
def pooled_ssa_curve(hankel: torch.Tensor, basis: torch.Tensor) -> np.ndarray:
    x = hankel.cpu()
    basis = basis.cpu()
    coordinates = encode_with_basis(x, basis)
    values = []
    for dimension in range(1, basis.shape[1] + 1):
        reconstruction = decode_with_basis(
            coordinates[:, :dimension], basis[:, :dimension]
        )
        values.append(float(relative_error_per_object(x, reconstruction).mean()))
    return np.asarray(values)


@torch.no_grad()
def individual_ssa(
    hankel: torch.Tensor, max_rank: int
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    """Return mean curve, coordinates and rank-max reconstructions."""
    curves = []
    coordinates = []
    reconstructions = []
    for matrix in hankel.detach().cpu():
        left, singular, right_t = torch.linalg.svd(matrix, full_matrices=False)
        coordinates.append(singular[:max_rank, None] * right_t[:max_rank])
        current_curve = []
        for dimension in range(1, max_rank + 1):
            reconstruction = (
                left[:, :dimension] * singular[:dimension]
            ) @ right_t[:dimension]
            current_curve.append(
                float(
                    relative_error_per_object(
                        matrix[None], reconstruction[None]
                    )[0]
                )
            )
        curves.append(current_curve)
        reconstructions.append(
            (left[:, :max_rank] * singular[:max_rank]) @ right_t[:max_rank]
        )
    return (
        np.asarray(curves).mean(axis=0),
        torch.stack(coordinates),
        torch.stack(reconstructions),
    )
