"""GlassCNN-v3. A clip encoder for simultaneous resonance patterns in short impacts.

Frequency is position-sensitive. Time shares weights until the last reduction.
Each exported model has fixed F and T, with a dynamic batch. No upstream weights.
"""

from __future__ import annotations

import torch
from torch import nn


class _LocalBlock(nn.Module):
    """Mix nearby time-frequency cells, then mix learned channels."""

    def __init__(self, width: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch(x)


class _Pack(nn.Module):
    """Rearrange each 2x2 neighborhood into four channels per input channel.

    Duplicate a trailing edge when odd so no real bin or frame is dropped.
    The following learned projection can discard information, this step cannot.
    """

    def __init__(self, rows: int, frames: int):
        super().__init__()
        self.odd_f = rows % 2
        self.odd_t = frames % 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.odd_f:
            x = torch.cat((x, x[:, :, -1:, :]), dim=2)
        if self.odd_t:
            x = torch.cat((x, x[..., -1:]), dim=3)
        return nn.functional.pixel_unshuffle(x, 2)


def _reduce(width: int, rows: int, frames: int) -> nn.Sequential:
    return nn.Sequential(
        _Pack(rows, frames),
        nn.Conv2d(4 * width, 2 * width, 1, bias=False),
        nn.BatchNorm2d(2 * width),
        nn.SiLU(),
        _LocalBlock(2 * width),
    )


class _TemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch(x)


class _EventPool(nn.Module):
    """One time weighting for the whole spectral pattern, with a uniform control."""

    def __init__(self, width: int, pooling: str):
        super().__init__()
        if pooling not in ("attention", "mean"):
            raise ValueError("pooling must be attention or mean")
        self.score = nn.Conv1d(width, 1, 1, bias=False) if pooling == "attention" else None
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.score is None:
            return self.norm(x.mean(dim=-1))
        weights = self.score(x).softmax(dim=-1)
        return self.norm((x * weights).sum(dim=-1))


class GlassCNNv3(nn.Module):
    """4x time and frequency reduction, then position-specific spectral fusion."""

    def __init__(
        self,
        in_chans: int = 1,
        n_bands: int = 739,
        n_frames: int = 81,
        pretrained: bool = False,
        pooling: str = "attention",
        local_contrast: bool = True,
    ):
        super().__init__()
        if pretrained:
            raise ValueError("GlassCNN-v3 requires random or project parent initialization")
        if in_chans != 1 or not 32 <= n_bands <= 1024 or not 25 <= n_frames <= 201:
            raise ValueError("GlassCNN-v3 expects mono, 32..1024 frequency rows and 25..201 frames")
        self.n_bands = n_bands
        self.n_frames = n_frames
        self.local_contrast = local_contrast
        self.out_channels = 192
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            _LocalBlock(16),
        )
        self.half_resolution = _reduce(16, n_bands, n_frames)
        self.quarter_resolution = _reduce(32, (n_bands + 1) // 2, (n_frames + 1) // 2)
        self.detail = _LocalBlock(64)
        # Each frequency location keeps its own weights in the cross-band
        # projection. Never average time independently for distant resonances.
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 8, 1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
            nn.Flatten(1, 2),
            nn.Conv1d(8 * ((n_bands + 3) // 4), self.out_channels, 1, bias=False),
            nn.BatchNorm1d(self.out_channels),
            nn.SiLU(),
        )
        self.temporal = nn.Sequential(
            _TemporalBlock(self.out_channels, 1),
            _TemporalBlock(self.out_channels, 2),
        )
        self.pool = _EventPool(self.out_channels, pooling)

    def input_planes(self, x: torch.Tensor) -> torch.Tensor:
        tracing = torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()
        if not tracing and (x.ndim != 4 or tuple(x.shape[1:]) != (1, self.n_bands, self.n_frames)):
            raise ValueError(
                f"GlassCNN-v3 input must have shape (B,1,{self.n_bands},{self.n_frames})"
            )
        delta = nn.functional.relu(x[..., 1:] - x[..., :-1])
        onset = torch.cat((torch.zeros_like(x[..., :1]), delta), dim=-1)
        # A local log-power difference highlights weak, sharp peaks while the
        # raw plane still carries the level. Hold channel count fixed in controls.
        contrast = torch.zeros_like(x)
        if self.local_contrast:
            contrast = x - nn.functional.avg_pool2d(
                x, (9, 1), stride=1, padding=(4, 0), count_include_pad=False
            )
        return torch.cat((x, onset, contrast), dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Local map for the feature inspector and intermediate probes."""
        x = self.stem(self.input_planes(x))
        return self.detail(self.quarter_resolution(self.half_resolution(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fusion(self.forward_features(x))
        return self.pool(self.temporal(x))

    def fine_tune_stages(self) -> list[tuple[str, nn.Module]]:
        return list(self.named_children())
