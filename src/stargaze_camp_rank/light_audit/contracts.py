"""Data contracts for reviewable light-pollution calibration evidence and confidence-band gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Evidence source markers documenting which scope governed each feature's frozen statistics.
EVIDENCE_SOURCE_GLOBAL_PRIOR = "global_prior_only"
EVIDENCE_SOURCE_SHRINKAGE_BLEND = "shrinkage_blend"

# Disposition reason codes emitted by the light-pollution confidence-band gate.
REASON_LIGHT_BAND_EXCEEDS_BORTLE = "LIGHT_BAND_EXCEEDS_BORTLE_LIMIT"
REASON_CALIBRATION_EVIDENCE_REVOKED = "CALIBRATION_EVIDENCE_REVOKED"


@dataclass(frozen=True)
class CalibrationSample:
    """One independently collected same-night light-pollution calibration reading.

    Samples come from a separate calibration ledger, never from the candidate
    batch itself, so one biased candidate cohort cannot move the same-night
    estimate that decides rejection for the same camp.
    """

    sample_id: str
    night_utc_date: str
    feature_name: str
    value: float
    source: str
    collected_at_epoch: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "night_utc_date": self.night_utc_date,
            "feature_name": self.feature_name,
            "value": self.value,
            "source": self.source,
            "collected_at_epoch": self.collected_at_epoch,
        }


@dataclass(frozen=True)
class CalibrationSampleRecord:
    """Ledger row for a calibration sample, including soft-revocation audit state."""

    sample_id: str
    night_utc_date: str
    feature_name: str
    value: float
    source: str
    collected_at_epoch: int
    is_revoked: bool
    revoked_reason: str
    registered_at_utc: str
    revoked_at_utc: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "night_utc_date": self.night_utc_date,
            "feature_name": self.feature_name,
            "value": self.value,
            "source": self.source,
            "collected_at_epoch": self.collected_at_epoch,
            "is_revoked": self.is_revoked,
            "revoked_reason": self.revoked_reason,
            "registered_at_utc": self.registered_at_utc,
            "revoked_at_utc": self.revoked_at_utc,
        }


@dataclass(frozen=True)
class FeatureCalibrationEvidence:
    """Reviewable per-feature calibration provenance attached to a ranking run.

    ``evidence_source`` adjudicates the scope of the global prior versus the
    same-night samples: when active nightly samples are below the configured
    minimum count the global policy prior governs; otherwise a shrinkage blend
    of prior and nightly Welford statistics governs. Every numeric input and
    output of that decision is captured so the run can be re-audited.
    """

    feature_name: str
    evidence_source: str
    prior_mean: float
    prior_std: float
    prior_effective_count: float
    nightly_sample_count: int
    nightly_mean: float
    nightly_variance: float
    shrinkage_weight_prior: float
    fused_mean: float
    fused_variance: float
    fused_std_safe: float
    active_sample_ids: tuple[str, ...]
    confidence_level: float
    band_enforceable: bool
    band_half_width: float
    band_lower: float
    band_upper: float
    band_degrees_of_freedom: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "evidence_source": self.evidence_source,
            "prior_mean": round(self.prior_mean, 9),
            "prior_std": round(self.prior_std, 9),
            "prior_effective_count": round(self.prior_effective_count, 6),
            "nightly_sample_count": self.nightly_sample_count,
            "nightly_mean": round(self.nightly_mean, 9),
            "nightly_variance": round(self.nightly_variance, 12),
            "shrinkage_weight_prior": round(self.shrinkage_weight_prior, 9),
            "fused_mean": round(self.fused_mean, 9),
            "fused_variance": round(self.fused_variance, 12),
            "fused_std_safe": round(self.fused_std_safe, 9),
            "active_sample_ids": list(self.active_sample_ids),
            "confidence_level": round(self.confidence_level, 6),
            "band_enforceable": self.band_enforceable,
            "band_half_width": round(self.band_half_width, 9),
            "band_lower": round(self.band_lower, 9),
            "band_upper": round(self.band_upper, 9),
            "band_degrees_of_freedom": round(self.band_degrees_of_freedom, 6),
        }


@dataclass(frozen=True)
class LightCalibrationEvidence:
    """Full calibration credential bundle for one ranking run, hash-addressable and replayable."""

    evidence_fingerprint: str
    night_utc_date: str
    min_nightly_samples: int
    confidence_level: float
    active_sample_count: int
    revoked_sample_ids: tuple[str, ...]
    feature_evidence: tuple[FeatureCalibrationEvidence, ...]
    bortle_sqm_floors: dict[str, float]
    generated_at_utc: str

    def feature_map(self) -> dict[str, FeatureCalibrationEvidence]:
        return {item.feature_name: item for item in self.feature_evidence}

    def sqm_evidence(self) -> FeatureCalibrationEvidence:
        return self.feature_map()["sqm_mag"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_fingerprint": self.evidence_fingerprint,
            "night_utc_date": self.night_utc_date,
            "min_nightly_samples": self.min_nightly_samples,
            "confidence_level": self.confidence_level,
            "active_sample_count": self.active_sample_count,
            "revoked_sample_ids": list(self.revoked_sample_ids),
            "feature_evidence": [item.to_dict() for item in self.feature_evidence],
            "bortle_sqm_floors": {k: round(v, 6) for k, v in sorted(self.bortle_sqm_floors.items())},
            "generated_at_utc": self.generated_at_utc,
        }


@dataclass(frozen=True)
class LightGateRejectedCamp:
    """Camp barred from the slate because its SQM confidence band crosses the Bortle light ceiling."""

    camp_id: str
    name: str
    terrain: str
    bortle_class: int
    sqm_mag: float
    sqm_band_lower: float
    sqm_band_upper: float
    bortle_sqm_floor: float
    confidence_level: float
    evidence_fingerprint: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "name": self.name,
            "terrain": self.terrain,
            "bortle_class": self.bortle_class,
            "sqm_mag": round(self.sqm_mag, 9),
            "sqm_band_lower": round(self.sqm_band_lower, 9),
            "sqm_band_upper": round(self.sqm_band_upper, 9),
            "bortle_sqm_floor": round(self.bortle_sqm_floor, 6),
            "confidence_level": round(self.confidence_level, 6),
            "evidence_fingerprint": self.evidence_fingerprint,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class LightAuditDecision:
    """Outcome of applying the light-pollution confidence-band gate to one candidate cohort."""

    evidence: LightCalibrationEvidence
    accepted_camp_ids: tuple[str, ...]
    rejected: tuple[LightGateRejectedCamp, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": self.evidence.to_dict(),
            "accepted_camp_ids": list(self.accepted_camp_ids),
            "rejected": [item.to_dict() for item in self.rejected],
            "rejected_count": len(self.rejected),
        }
