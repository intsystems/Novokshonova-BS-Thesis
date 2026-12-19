from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def encode_with_basis(x: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return torch.einsum("mr,bmk->brk", basis, x)


def decode_with_basis(z: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return torch.einsum("mr,brk->bmk", basis, z)


def _alpha_logit(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("initial_alpha must lie strictly between zero and one")
    return float(torch.logit(torch.tensor(value)))


class EDED(nn.Module):
    """Matrix EDED with convex skip mixing and an ordered final bottleneck."""

    def __init__(
        self,
        input_dim: int,
        block_ranks: Sequence[int],
        latent_dim: int,
        *,
        initial_alpha: float = 0.1,
        learnable_alpha: bool = True,
    ) -> None:
        super().__init__()
        ranks = tuple(int(rank) for rank in block_ranks)
        if not ranks or any(rank < 1 for rank in ranks):
            raise ValueError("block_ranks must contain positive integers")
        if any(right >= left for left, right in zip(ranks, ranks[1:])):
            raise ValueError("block_ranks must be strictly decreasing")
        if not 1 <= latent_dim <= ranks[-1]:
            raise ValueError("latent_dim must not exceed the last block rank")
        self.input_dim = int(input_dim)
        self.block_ranks = ranks
        self.max_latent_dim = int(latent_dim)
        self.block_bases = nn.ParameterList(
            nn.Parameter(torch.empty(input_dim, rank)) for rank in ranks
        )
        self.final_basis = nn.Parameter(torch.empty(input_dim, latent_dim))
        logits = torch.full((len(ranks),), _alpha_logit(initial_alpha))
        if learnable_alpha:
            self.alpha_logits = nn.Parameter(logits)
        else:
            self.register_buffer("alpha_logits", logits)
        self.reset_parameters()

    @property
    def skip_alphas(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logits)

    def reset_parameters(self) -> None:
        with torch.no_grad():
            for basis in [*self.block_bases, self.final_basis]:
                nn.init.orthogonal_(basis)

    @torch.no_grad()
    def initialize_from_ssa(self, train_hankel: torch.Tensor) -> None:
        basis = pooled_left_singular_vectors(
            train_hankel, max(*self.block_ranks, self.max_latent_dim)
        )
        self.initialize_from_basis(basis)

    @torch.no_grad()
    def initialize_from_basis(self, basis: torch.Tensor) -> None:
        if basis.shape[0] != self.input_dim:
            raise ValueError("basis and model input dimensions differ")
        for parameter, rank in zip(self.block_bases, self.block_ranks):
            parameter.copy_(basis[:, :rank].to(parameter))
        self.final_basis.copy_(basis[:, : self.max_latent_dim].to(self.final_basis))

    def decode_latent(self, latent: torch.Tensor, dimension: int) -> torch.Tensor:
        if not 1 <= dimension <= self.max_latent_dim:
            raise ValueError("invalid latent dimension")
        return decode_with_basis(
            latent[:, :dimension], self.final_basis[:, :dimension]
        )

    def forward(self, x: torch.Tensor) -> dict[str, object]:
        state = x
        block_inputs: list[torch.Tensor] = []
        block_coordinates: list[torch.Tensor] = []
        block_decoded: list[torch.Tensor] = []
        block_states: list[torch.Tensor] = []
        for basis, alpha in zip(self.block_bases, self.skip_alphas):
            block_inputs.append(state)
            coordinates = encode_with_basis(state, basis)
            decoded = decode_with_basis(coordinates, basis)
            # The projection is the main branch. The skip only retains an
            # alpha fraction of the part not represented by the projection.
            state = (1.0 - alpha) * decoded + alpha * state
            block_coordinates.append(coordinates)
            block_decoded.append(decoded)
            block_states.append(state)
        latent = encode_with_basis(state, self.final_basis)
        reconstruction = decode_with_basis(latent, self.final_basis)
        return {
            "latent": latent,
            "reconstruction": reconstruction,
            "block_inputs": block_inputs,
            "block_coordinates": block_coordinates,
            "block_decoded": block_decoded,
            "block_states": block_states,
            "block_bases": list(self.block_bases),
            "final_basis": self.final_basis,
            "skip_alphas": self.skip_alphas,
        }


class EEDD(nn.Module):
    """Matrix encoder stack followed by the transposed decoder stack."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int]) -> None:
        super().__init__()
        dims = tuple(int(value) for value in hidden_dims)
        if not dims or any(value < 1 for value in dims):
            raise ValueError("hidden_dims must contain positive integers")
        if any(right >= left for left, right in zip(dims, dims[1:])):
            raise ValueError("hidden_dims must be strictly decreasing")
        self.input_dim = int(input_dim)
        self.hidden_dims = dims
        self.max_latent_dim = dims[-1]
        self.first_basis = nn.Parameter(torch.empty(input_dim, dims[0]))
        self.encoder_matrices = nn.ParameterList(
            nn.Parameter(torch.empty(out_dim, in_dim))
            for in_dim, out_dim in zip(dims, dims[1:])
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.orthogonal_(self.first_basis)
            for matrix in self.encoder_matrices:
                nn.init.orthogonal_(matrix)

    @torch.no_grad()
    def initialize_from_ssa(self, train_hankel: torch.Tensor) -> None:
        basis = pooled_left_singular_vectors(train_hankel, self.hidden_dims[0])
        self.initialize_from_basis(basis)

    @torch.no_grad()
    def initialize_from_basis(self, basis: torch.Tensor) -> None:
        if basis.shape[0] != self.input_dim:
            raise ValueError("basis and model input dimensions differ")
        self.first_basis.copy_(basis.to(self.first_basis))
        for matrix in self.encoder_matrices:
            matrix.zero_()
            rows = matrix.shape[0]
            matrix[:, :rows].copy_(torch.eye(rows, device=matrix.device))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        current = encode_with_basis(x, self.first_basis)
        for matrix in self.encoder_matrices:
            current = torch.einsum("or,brk->bok", matrix, current)
        return current

    def effective_basis(self) -> torch.Tensor:
        basis = self.first_basis
        for matrix in self.encoder_matrices:
            basis = basis @ matrix.T
        return basis

    def decode_latent(self, latent: torch.Tensor, dimension: int) -> torch.Tensor:
        if not 1 <= dimension <= self.max_latent_dim:
            raise ValueError("invalid latent dimension")
        basis = self.effective_basis()[:, :dimension]
        return decode_with_basis(latent[:, :dimension], basis)

    def forward(self, x: torch.Tensor) -> dict[str, object]:
        latent = self.encode(x)
        basis = self.effective_basis()
        return {
            "latent": latent,
            "reconstruction": decode_with_basis(latent, basis),
            "final_basis": basis,
            "quadrature_bases": [self.first_basis],
            "row_matrices": list(self.encoder_matrices),
        }


def pooled_left_singular_vectors(hankel: torch.Tensor, rank: int) -> torch.Tensor:
    """SSA modes from the pooled covariance matrix, evaluated on CPU."""
    x = hankel.detach().cpu()
    pooled = x.permute(1, 0, 2).reshape(x.shape[1], -1)
    covariance = pooled @ pooled.T / max(pooled.shape[1], 1)
    _, eigenvectors = torch.linalg.eigh(covariance)
    return eigenvectors[:, -rank:].flip(1).contiguous()


class MLPAutoencoder(nn.Module):
    """Column-wise nonlinear autoencoder for delay vectors."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
    ) -> None:
        super().__init__()
        hidden = tuple(int(value) for value in hidden_dims)
        encoder_dims = (input_dim, *hidden, latent_dim)
        decoder_dims = (latent_dim, *reversed(hidden), input_dim)
        self.encoder = _mlp(encoder_dims, final_activation=False)
        self.decoder = _mlp(decoder_dims, final_activation=False)
        self.latent_dim = int(latent_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        vectors = x.transpose(1, 2)
        latent = self.encoder(vectors).transpose(1, 2)
        reconstruction = self.decoder(latent.transpose(1, 2)).transpose(1, 2)
        return {"latent": latent, "reconstruction": reconstruction}


class _UNetConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2),
            nn.GroupNorm(1, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNetAutoencoder(nn.Module):
    """1D U-Net whose reported reconstruction must pass through z.

    The standard long-skip reconstruction is returned only as an auxiliary
    diagnostic/training target. It is never used for dimension curves.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        channels: tuple[int, int, int] = (16, 32, 64),
    ) -> None:
        super().__init__()
        if input_dim < 8:
            raise ValueError("input_dim must be at least eight")
        first, second, bridge = channels
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.second_length = input_dim // 2
        self.bridge_length = self.second_length // 2
        self.pool = nn.AvgPool1d(2, 2)
        self.encoder_first = _UNetConvBlock(1, first)
        self.encoder_second = _UNetConvBlock(first, second)
        self.encoder_bridge = _UNetConvBlock(second, bridge)
        self.to_latent = nn.Linear(bridge, latent_dim)
        self.from_latent = nn.Linear(latent_dim, bridge * self.bridge_length)
        self.up_second = nn.ConvTranspose1d(bridge, second, 2, 2)
        self.decoder_second = _UNetConvBlock(2 * second, second)
        self.up_first = nn.ConvTranspose1d(second, first, 2, 2)
        self.decoder_first = _UNetConvBlock(2 * first, first)
        self.output = nn.Conv1d(first, 1, 1)

    def _encode(self, states: torch.Tensor):
        first = self.encoder_first(states)
        second = self.encoder_second(self.pool(first))
        bridge = self.encoder_bridge(self.pool(second))
        pooled = F.adaptive_avg_pool1d(bridge, 1).squeeze(-1)
        return self.to_latent(pooled), (first, second)

    def _decode(self, latent: torch.Tensor, skips=None) -> torch.Tensor:
        bridge_channels = self.up_second.in_channels
        current = self.from_latent(latent).reshape(
            len(latent), bridge_channels, self.bridge_length
        )
        current = self.up_second(current)
        current = F.interpolate(
            current, size=self.second_length, mode="linear", align_corners=False
        )
        if skips is None:
            first_skip = current.new_zeros(
                len(current), self.up_first.out_channels, self.input_dim
            )
            second_skip = torch.zeros_like(current)
        else:
            first_skip, second_skip = skips
        current = self.decoder_second(torch.cat([current, second_skip], dim=1))
        current = self.up_first(current)
        current = F.interpolate(
            current, size=self.input_dim, mode="linear", align_corners=False
        )
        current = self.decoder_first(torch.cat([current, first_skip], dim=1))
        return self.output(current)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, positions = x.shape
        states = x.permute(0, 2, 1).reshape(batch * positions, 1, self.input_dim)
        flat_latent, skips = self._encode(states)
        latent_only = self._decode(flat_latent, skips=None)
        skip_reconstruction = self._decode(flat_latent, skips=skips)
        latent = flat_latent.reshape(batch, positions, self.latent_dim).permute(0, 2, 1)
        reconstruction = latent_only.reshape(
            batch, positions, self.input_dim
        ).permute(0, 2, 1)
        full = skip_reconstruction.reshape(
            batch, positions, self.input_dim
        ).permute(0, 2, 1)
        return {
            "latent": latent,
            "reconstruction": reconstruction,
            "skip_reconstruction": full,
        }


def _mlp(dimensions: Sequence[int], *, final_activation: bool) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(left, right))
        is_last = index == len(dimensions) - 2
        if not is_last or final_activation:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, dilation: int = 1, **kwargs) -> None:
        super().__init__(*args, dilation=dilation, padding=0, **kwargs)
        self.left_padding = (self.kernel_size[0] - 1) * dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.left_padding, 0)))


class TemporalResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            CausalConv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
            ),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(
                channels,
                channels,
                kernel_size,
                dilation=dilation,
            ),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.network(x)


class TCNAutoencoder(nn.Module):
    """Causal TCN autoencoder with no skip path around the bottleneck."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        *,
        hidden_channels: int = 64,
        dilations: Sequence[int] = (1, 2, 4, 8),
        kernel_size: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(input_dim, hidden_channels, 1)
        self.encoder = nn.Sequential(
            *[
                TemporalResidualBlock(
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in dilations
            ]
        )
        self.to_latent = nn.Conv1d(hidden_channels, latent_dim, 1)
        self.from_latent = nn.Conv1d(latent_dim, hidden_channels, 1)
        self.decoder = nn.Sequential(
            *[
                TemporalResidualBlock(
                    hidden_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
                for dilation in reversed(tuple(dilations))
            ]
        )
        self.output_projection = nn.Conv1d(hidden_channels, input_dim, 1)
        self.latent_dim = int(latent_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.to_latent(self.encoder(self.input_projection(x)))
        reconstruction = self.output_projection(
            self.decoder(self.from_latent(latent))
        )
        return {"latent": latent, "reconstruction": reconstruction}


class KoopmanAutoencoder(nn.Module):
    """Column-wise autoencoder with one shared linear latent transition."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
    ) -> None:
        super().__init__()
        hidden = tuple(int(value) for value in hidden_dims)
        self.encoder = _mlp((input_dim, *hidden, latent_dim), final_activation=False)
        self.decoder = _mlp((latent_dim, *reversed(hidden), input_dim), final_activation=False)
        self.transition = nn.Parameter(torch.eye(latent_dim))
        self.latent_dim = int(latent_dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        vectors = x.transpose(1, 2)
        latent_time = self.encoder(vectors)
        reconstruction = self.decoder(latent_time).transpose(1, 2)
        latent = latent_time.transpose(1, 2)
        predicted_latent = torch.einsum(
            "ij,bjk->bik", self.transition, latent[:, :, :-1]
        )
        predicted_next = self.decoder(predicted_latent.transpose(1, 2)).transpose(1, 2)
        return {
            "latent": latent,
            "reconstruction": reconstruction,
            "predicted_latent": predicted_latent,
            "predicted_next": predicted_next,
        }
