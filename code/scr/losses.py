from __future__ import annotations

import torch
from torch import nn

from .models import decode_with_basis


def relative_error_per_object(
    target: torch.Tensor, reconstruction: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    numerator = (target - reconstruction).square().sum(dim=(1, 2))
    denominator = target.square().sum(dim=(1, 2))
    return numerator / denominator.clamp_min(eps)


def relative_reconstruction_error(
    target: torch.Tensor, reconstruction: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    return relative_error_per_object(target, reconstruction, eps).mean()


def _column_orthogonality(basis: torch.Tensor) -> torch.Tensor:
    gram = basis.T @ basis
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    return (gram - identity).square().mean()


def _row_orthogonality(matrix: torch.Tensor) -> torch.Tensor:
    gram = matrix @ matrix.T
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    return (gram - identity).square().mean()


class OrderedProjectionLoss(nn.Module):
    """Nested loss used by the two proposed matrix architectures."""

    def __init__(
        self,
        *,
        block_nested_weight: float = 0.2,
        orthogonality_weight: float = 1e-3,
        alpha_weight: float = 1e-3,
    ) -> None:
        super().__init__()
        self.block_nested_weight = float(block_nested_weight)
        self.orthogonality_weight = float(orthogonality_weight)
        self.alpha_weight = float(alpha_weight)

    @staticmethod
    def prefix_errors(
        target: torch.Tensor,
        latent: torch.Tensor,
        basis: torch.Tensor,
    ) -> torch.Tensor:
        errors = []
        for dimension in range(1, latent.shape[1] + 1):
            reconstruction = decode_with_basis(
                latent[:, :dimension], basis[:, :dimension]
            )
            errors.append(relative_reconstruction_error(target, reconstruction))
        return torch.stack(errors)

    def forward(
        self, output: dict[str, object], target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        latent = output["latent"]
        basis = output["final_basis"]
        if not isinstance(latent, torch.Tensor) or not isinstance(basis, torch.Tensor):
            raise TypeError("invalid projection model output")
        per_dimension = self.prefix_errors(target, latent, basis)
        nested = per_dimension.mean()
        reconstruction = per_dimension[-1]

        block_terms = []
        for block_input, coordinates, block_basis in zip(
            output.get("block_inputs", []),
            output.get("block_coordinates", []),
            output.get("block_bases", []),
        ):
            block_terms.append(
                self.prefix_errors(block_input, coordinates, block_basis).mean()
            )
        zero = target.new_zeros(())
        block_nested = torch.stack(block_terms).mean() if block_terms else zero

        orthogonality_terms = [_column_orthogonality(basis)]
        orthogonality_terms.extend(
            _column_orthogonality(item)
            for item in output.get("block_bases", [])
        )
        orthogonality_terms.extend(
            _column_orthogonality(item)
            for item in output.get("quadrature_bases", [])
        )
        orthogonality_terms.extend(
            _row_orthogonality(item) for item in output.get("row_matrices", [])
        )
        orthogonality = torch.stack(orthogonality_terms).mean()

        alphas = output.get("skip_alphas")
        alpha_penalty = alphas.square().mean() if isinstance(alphas, torch.Tensor) else zero
        total = (
            nested
            + self.block_nested_weight * block_nested
            + self.orthogonality_weight * orthogonality
            + self.alpha_weight * alpha_penalty
        )
        return {
            "loss": total,
            "reconstruction": reconstruction,
            "nested": nested,
            "block_nested": block_nested,
            "orthogonality": orthogonality,
            "alpha": alpha_penalty,
            "per_dimension": per_dimension,
        }


class AutoencoderLoss(nn.Module):
    def __init__(
        self,
        *,
        dynamics_weight: float = 0.2,
        prediction_weight: float = 0.2,
        skip_reconstruction_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.dynamics_weight = float(dynamics_weight)
        self.prediction_weight = float(prediction_weight)
        self.skip_reconstruction_weight = float(skip_reconstruction_weight)

    def forward(
        self, output: dict[str, torch.Tensor], target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        reconstruction = relative_reconstruction_error(
            target, output["reconstruction"]
        )
        zero = target.new_zeros(())
        dynamics = zero
        prediction = zero
        skip_reconstruction = zero
        if "predicted_latent" in output:
            latent_next = output["latent"][:, :, 1:]
            dynamics = (
                (latent_next - output["predicted_latent"]).square().sum(dim=(1, 2))
                / latent_next.square().sum(dim=(1, 2)).clamp_min(1e-8)
            ).mean()
            prediction = relative_reconstruction_error(
                target[:, :, 1:], output["predicted_next"]
            )
        if "skip_reconstruction" in output:
            skip_reconstruction = relative_reconstruction_error(
                target, output["skip_reconstruction"]
            )
        total = (
            reconstruction
            + self.dynamics_weight * dynamics
            + self.prediction_weight * prediction
            + self.skip_reconstruction_weight * skip_reconstruction
        )
        return {
            "loss": total,
            "reconstruction": reconstruction,
            "dynamics": dynamics,
            "prediction": prediction,
            "skip_reconstruction": skip_reconstruction,
        }
