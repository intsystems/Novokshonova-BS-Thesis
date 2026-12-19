from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from typing import Any


PRIMARY_METHODS = (
    "SHAPE-EDED",
    "SHAPE-EEDD",
    "Pooled SSA",
    "Weighted Pooled SSA",
    "Individual SSA",
    "MLP-AE",
    "U-Net",
    "TCN-AE",
    "Koopman-AE",
)

CONTROL_METHODS = (
    "Ordered Linear AE",
    "SHAPE-EDED (SSA, frozen)",
    "SHAPE-EEDD (SSA, frozen)",
    "Functional Pooled SSA",
    "Resampled Pooled SSA",
)

BASE_METHODS = PRIMARY_METHODS + (
    "Ordered Linear AE",
    "SHAPE-EDED (SSA, frozen)",
    "SHAPE-EEDD (SSA, frozen)",
)


@dataclass(frozen=True)
class RingDataConfig:
    seed: int = 42
    frequency: float = 0.5
    sample_rate: float = 50.0
    duration: float = 12.0
    window_seconds: float = 4.0
    state_step_seconds: float = 0.04
    noise_std: float = 0.01
    n_train: int = 40
    n_validation: int = 12
    n_test: int = 12
    radius_scale: float = 1.0
    level_scale: float = 1.0


@dataclass(frozen=True)
class ModelConfig:
    block_ranks: tuple[int, ...] = (12, 8, 5)
    d_max: int = 5
    initial_alpha: float = 0.1
    block_nested_weight: float = 0.2
    orthogonality_weight: float = 1e-3
    alpha_weight: float = 1e-3
    hidden_dims: tuple[int, ...] = (128, 64)
    tcn_channels: int = 64
    unet_channels: tuple[int, int, int] = (16, 32, 64)
    koopman_dynamics_weight: float = 0.2
    koopman_prediction_weight: float = 0.2
    continuous_knots: int = 64


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 10
    projection_epochs: int = 160
    neural_epochs: int = 140
    patience: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    checkpoint_every: int = 5
    gradient_clip: float = 5.0
    show_progress: bool = True


@dataclass(frozen=True)
class SelectionConfig:
    eta_threshold: float = 0.99
    eta_thresholds: tuple[float, ...] = (0.90, 0.95, 0.98, 0.99, 0.995)
    improvement_tolerance: float = 1e-8
    diagnostic_elbow: bool = True


@dataclass(frozen=True)
class FigureConfig:
    formats: tuple[str, ...] = ("pdf", "png")
    png_dpi: int = 300
    font_family: str = "DejaVu Serif"
    line_width: float = 2.0
    use_tex: bool = False
    copy_to_paper: bool = False


@dataclass(frozen=True)
class ExperimentSwitches:
    base: bool = True
    multichannel: bool = True
    noise: bool = True
    initialization: bool = True
    ablation: bool = True
    sampling: bool = True
    dimension_stability: bool = True


@dataclass(frozen=True)
class RingStudyConfig:
    profile: str = "overnight"
    run_mode: str = "load"
    data: RingDataConfig = field(default_factory=RingDataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    figures: FigureConfig = field(default_factory=FigureConfig)
    switches: ExperimentSwitches = field(default_factory=ExperimentSwitches)
    base_repeats: int = 3
    initialization_repeats: int = 5
    observed_dimensions: tuple[int, ...] = (1, 3, 5, 15, 50)
    noise_levels: tuple[float, ...] = (0.0, 0.01, 0.1, 0.25, 0.5, 1.0)
    train_rates: tuple[float, ...] = (40.0, 80.0, 160.0)
    validation_rates: tuple[float, ...] = (60.0, 120.0)
    test_rates: tuple[float, ...] = (10.0, 20.0, 40.0, 50.0, 80.0, 100.0, 160.0, 200.0)
    reference_rate: float = 100.0
    durations: tuple[float, ...] = (6.0, 8.0, 12.0, 16.0, 24.0)
    missing_fractions: tuple[float, ...] = (0.10, 0.25, 0.50)
    d_max_values: tuple[int, ...] = (5, 10, 20)
    train_object_counts: tuple[int, ...] = (10, 20, 40, 80)
    window_lengths: tuple[float, ...] = (1.0, 2.0, 4.0, 6.0)
    amplitude_ratios: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)

    def validate(self) -> None:
        if self.run_mode not in {"train", "load", "resume"}:
            raise ValueError("run_mode must be 'train', 'load' or 'resume'")
        if self.profile not in {"smoke", "overnight", "full"}:
            raise ValueError("profile must be 'smoke', 'overnight' or 'full'")
        if not 0.0 < self.selection.eta_threshold <= 1.0:
            raise ValueError("eta_threshold must lie in (0, 1]")
        if self.model.d_max < 1:
            raise ValueError("d_max must be positive")
        if self.data.state_step_seconds <= 0 or self.data.window_seconds <= 0:
            raise ValueError("window and state step must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        content = self.to_dict()
        # Execution and visualization choices do not change learned weights.
        for key in ("run_mode", "figures", "switches"):
            content.pop(key, None)
        payload = json.dumps(
            content, sort_keys=True, ensure_ascii=True, separators=(",", ":")
        )
        return sha256(payload.encode("utf-8")).hexdigest()[:12]


def profile_config(
    profile: str,
    *,
    run_mode: str = "load",
) -> RingStudyConfig:
    """Return a fully explicit execution profile.

    Smoke is a technical test and must not be used for article numbers.
    Overnight keeps all main branches but limits expensive sweeps. Full follows
    the complete protocol from the notebook.
    """
    base = RingStudyConfig(profile=profile, run_mode=run_mode)
    if profile == "smoke":
        return replace(
            base,
            data=replace(
                base.data,
                duration=6.0,
                window_seconds=1.0,
                n_train=8,
                n_validation=4,
                n_test=4,
            ),
            model=replace(base.model, block_ranks=(6, 4, 3), d_max=3, tcn_channels=8),
            training=replace(
                base.training,
                batch_size=4,
                projection_epochs=2,
                neural_epochs=2,
                patience=2,
                checkpoint_every=1,
                show_progress=False,
            ),
            base_repeats=1,
            initialization_repeats=1,
            observed_dimensions=(1, 3),
            noise_levels=(0.0, 0.1),
            test_rates=(20.0, 50.0, 100.0),
            durations=(6.0, 8.0),
            missing_fractions=(0.25,),
            d_max_values=(3, 5),
            train_object_counts=(8, 12),
            window_lengths=(1.0, 2.0),
            amplitude_ratios=(0.5, 1.0),
        )
    if profile == "overnight":
        return replace(
            base,
            observed_dimensions=(1, 3, 15),
            noise_levels=(0.0, 0.01, 0.1, 0.5, 1.0),
            d_max_values=(5, 10),
            train_object_counts=(20, 40),
            window_lengths=(2.0, 4.0),
            amplitude_ratios=(0.5, 1.0, 2.0),
        )
    if profile == "full":
        return base
    raise ValueError(f"unknown profile: {profile}")


def with_runtime_mode(config: RingStudyConfig, run_mode: str) -> RingStudyConfig:
    updated = replace(config, run_mode=run_mode)
    updated.validate()
    return updated
