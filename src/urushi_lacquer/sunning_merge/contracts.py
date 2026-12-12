"""Data contracts for deterministic lacquer film gradient reduction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Tuple


@dataclass(frozen=True)
class FilmModelWeights:
    """Two-head linear model weights predicting 60-deg gloss and pencil hardness."""

    gloss_weights: Tuple[float, float, float, float] = (3.2, 1.4, -0.8, 1.1)
    gloss_bias: float = 84.0
    hardness_weights: Tuple[float, float, float, float] = (0.65, 0.35, -0.15, 0.20)
    hardness_bias: float = 4.6

    def as_vector(self) -> Tuple[float, ...]:
        return (*self.gloss_weights, self.gloss_bias, *self.hardness_weights, self.hardness_bias)

    @classmethod
    def from_vector(cls, vec: Sequence[float]) -> "FilmModelWeights":
        if len(vec) != 10:
            raise ValueError(f"FilmModelWeights requires 10 parameters, got {len(vec)}")
        v = tuple(float(x) for x in vec)
        return cls((v[0], v[1], v[2], v[3]), v[4], (v[5], v[6], v[7], v[8]), v[9])

    def predict(self, f: Tuple[float, float, float, float]) -> Tuple[float, float]:
        gw, hw = self.gloss_weights, self.hardness_weights
        pred_g = gw[0] * f[0] + gw[1] * f[1] + gw[2] * f[2] + gw[3] * f[3] + self.gloss_bias
        pred_h = hw[0] * f[0] + hw[1] * f[1] + hw[2] * f[2] + hw[3] * f[3] + self.hardness_bias
        return pred_g, pred_h

    def checksum(self) -> str:
        formatted = [f"{v:.12f}" for v in self.as_vector()]
        return hashlib.sha256(json.dumps(formatted, separators=(",", ":")).encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, object]:
        return {
            "gloss_weights": list(self.gloss_weights), "gloss_bias": self.gloss_bias,
            "hardness_weights": list(self.hardness_weights), "hardness_bias": self.hardness_bias,
            "checksum": self.checksum(),
        }


@dataclass(frozen=True)
class SampleGradientRecord:
    """Per-sample gradient and residual diagnostics keyed by canonical sample_id."""

    sample_id: str
    vat_id: str
    weight: float
    loss_gloss: float
    loss_hardness: float
    grad_vector: Tuple[float, ...]
    gloss_target: float
    hardness_target: float
    residual_norm: float


@dataclass(frozen=True)
class ShardGradientBundle:
    """Exact fixed-point and tree-reduced gradient accumulator for a shard or microbatch."""

    shard_id: int
    vat_ids: Tuple[str, ...]
    rule_version: str
    valid_count: int
    masked_count: int
    weight_sum_int: int
    gloss_loss_num_int: int
    hardness_loss_num_int: int
    grad_num_ints: Tuple[int, ...]
    tree_grad_num: Tuple[float, ...]
    gloss_target_sum_int: int
    hardness_target_sum_int: int
    mean_loss_gloss: float
    mean_loss_hardness: float
    max_sample_residual: float


@dataclass(frozen=True)
class MergedGradient:
    """Finalized cross-shard normalized gradient ready for step accumulation."""

    rule_version: str
    valid_count: int
    masked_count: int
    effective_weight: float
    gradients: Tuple[float, ...]
    loss_gloss: float
    loss_hardness: float
    mean_gloss_target: float
    mean_hardness_target: float
    grad_l2_norm: float
    tree_parity_delta: float
    grad_digest: str
    weight_sum_int: int
    grad_num_ints: Tuple[int, ...]
    gloss_loss_num_int: int
    hardness_loss_num_int: int

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["gradients"] = list(self.gradients)
        return data
