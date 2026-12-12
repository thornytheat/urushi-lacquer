"""Data contracts for raw lacquer vat intake and microbatch partitioning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SapSample:
    """Single refining vat observation for gloss and film hardness modeling."""

    sample_id: str
    sap_lot: str
    vat_id: str
    stir_hour: float
    urushiol_pct: float
    laccase_unit: float
    vat_temp_c: float
    cure_rh_pct: float
    gloss_60deg: float
    film_hardness: float
    sample_weight: float = 1.0
    is_padding: bool = False
    is_retracted: bool = False

    def raw_feature_tuple(self) -> Tuple[float, float, float, float]:
        return (float(self.urushiol_pct), float(self.laccase_unit), float(self.vat_temp_c), float(self.cure_rh_pct))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SapSample":
        return cls(
            str(d["sample_id"]), str(d.get("sap_lot", "LOT-DEFAULT")), str(d.get("vat_id", "VAT-01")),
            float(d.get("stir_hour", 0.0)), float(d["urushiol_pct"]), float(d["laccase_unit"]),  # type: ignore[arg-type]
            float(d["vat_temp_c"]), float(d["cure_rh_pct"]), float(d["gloss_60deg"]),  # type: ignore[arg-type]
            float(d["film_hardness"]), float(d.get("sample_weight", 1.0)),  # type: ignore[arg-type]
            bool(d.get("is_padding", False)), bool(d.get("is_retracted", False)),
        )


@dataclass(frozen=True)
class StirWindow:
    """Half-open stirring refining window [start_hour, end_hour)."""

    start_hour: float
    end_hour: float

    def __post_init__(self) -> None:
        if self.end_hour <= self.start_hour:
            raise ValueError("StirWindow end_hour must exceed start_hour")

    def contains(self, stir_hour: float) -> bool:
        return self.start_hour <= stir_hour < self.end_hour


@dataclass(frozen=True)
class PartitionPlan:
    """Configuration for microbatch slicing, multi-vat sharding, and padding."""

    batch_size: int = 16
    num_shards: int = 1
    pad_to_batch: bool = False
    window: StirWindow | None = None
    deduplicate: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.num_shards <= 0:
            raise ValueError("batch_size and num_shards must be positive")


@dataclass(frozen=True)
class VatMicroBatch:
    """One microbatch inside a vat shard carrying explicit slot padding masks."""

    shard_id: int
    microbatch_index: int
    samples: Tuple[SapSample, ...]
    slot_masks: Tuple[float, ...]
    active_count: int
    padding_count: int


@dataclass(frozen=True)
class VatShardSlice:
    """All microbatches assigned to one logical sunning vat shard."""

    shard_id: int
    vat_ids: Tuple[str, ...]
    microbatches: Tuple[VatMicroBatch, ...]
    active_count: int
    padding_count: int


@dataclass(frozen=True)
class PartitionedVatBatch:
    """Result of windowing, deduplicating, sharding, and padding a lacquer intake."""

    batch_id: str
    sap_lot: str
    shards: Tuple[VatShardSlice, ...]
    total_input: int
    active_count: int
    dropped_out_of_window: int
    dropped_duplicates: int
    retracted_count: int
    padding_count: int
    payload_digest: str
