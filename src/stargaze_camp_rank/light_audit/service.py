"""Light-pollution calibration ledger service and confidence-band gate orchestration."""

from __future__ import annotations

import math
import threading
from datetime import datetime, timezone
from typing import Any, Sequence

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry
from stargaze_camp_rank.bortle_welford import FeatureStatsSummary, FrozenScalerStats
from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore, canonical_config_hash
from stargaze_camp_rank.light_audit.contracts import (
    REASON_LIGHT_BAND_EXCEEDS_BORTLE,
    CalibrationSample,
    CalibrationSampleRecord,
    FeatureCalibrationEvidence,
    LightAuditDecision,
    LightCalibrationEvidence,
    LightGateRejectedCamp,
)
from stargaze_camp_rank.light_audit.light_fusion import (
    DEFAULT_BORTLE_SQM_FLOORS,
    LightCalibrationFuser,
)


def _coerce_utc_date(raw: Any, field: str) -> str:
    """Validate a YYYY-MM-DD UTC night label (calendar date only, no timezone drift)."""
    if not isinstance(raw, str) or not raw.strip():
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message=f"{field} must be a non-empty YYYY-MM-DD UTC date string",
            http_status=400,
            details={"field": field},
        )
    text = raw.strip()
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message=f"{field} must use strict YYYY-MM-DD format, got {raw!r}",
            http_status=400,
            details={"field": field, "value": raw},
        ) from exc
    return text


def parse_calibration_sample(raw: dict[str, Any]) -> CalibrationSample:
    """Validate and normalize one inbound calibration sample payload."""
    if not isinstance(raw, dict):
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message="Calibration sample must be a JSON object",
            http_status=400,
        )
    sample_id = str(raw.get("sample_id", "")).strip()
    if not sample_id:
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message="sample_id must be a non-empty string",
            http_status=400,
        )
    night = _coerce_utc_date(raw.get("night_utc_date"), "night_utc_date")
    feature_name = str(raw.get("feature_name", "")).strip()
    if feature_name != "sqm_mag":
        # The light-pollution ledger governs the sky-quality channel; other features
        # keep their global policy priors to avoid cross-feature scope leakage.
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message=(
                "light_audit calibration ledger only accepts feature_name='sqm_mag', "
                f"got {feature_name!r}"
            ),
            http_status=400,
            details={"feature_name": feature_name},
        )
    value = raw.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message="value must be numeric",
            http_status=400,
            details={"sample_id": sample_id},
        )
    value_f = float(value)
    if not math.isfinite(value_f):
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message="value must be finite",
            http_status=400,
            details={"sample_id": sample_id},
        )
    collected = raw.get("collected_at_epoch")
    if isinstance(collected, bool) or not isinstance(collected, int):
        raise DarkSkyDomainError(
            code="ERR_INVALID_CALIBRATION_SAMPLE",
            message="collected_at_epoch must be an integer epoch second",
            http_status=400,
            details={"sample_id": sample_id},
        )
    source = str(raw.get("source", "")).strip() or "unknown-calibration-source"
    return CalibrationSample(
        sample_id=sample_id,
        night_utc_date=night,
        feature_name=feature_name,
        value=value_f,
        source=source,
        collected_at_epoch=collected,
    )


def _row_to_sample_record(row: Any) -> CalibrationSampleRecord:
    return CalibrationSampleRecord(
        sample_id=str(row["sample_id"]),
        night_utc_date=str(row["night_utc_date"]),
        feature_name=str(row["feature_name"]),
        value=float(row["value"]),
        source=str(row["source"]),
        collected_at_epoch=int(row["collected_at_epoch"]),
        is_revoked=bool(row["is_revoked"]),
        revoked_reason=str(row["revoked_reason"]),
        registered_at_utc=str(row["registered_at_utc"]),
        revoked_at_utc=(str(row["revoked_at_utc"]) if row["revoked_at_utc"] is not None else None),
    )


class LightAuditService:
    """Calibration sample ledger, shrinkage evidence builder, and Bortle band gate."""

    def __init__(self, store: DarkSkyWalStore) -> None:
        self.store = store
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ ledger
    def register_sample(self, raw_sample: dict[str, Any]) -> CalibrationSampleRecord:
        """Register one same-night calibration sample under a serialized WAL transaction."""
        sample = parse_calibration_sample(raw_sample)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.store.immediate_transaction() as conn:
            existing = conn.execute(
                "SELECT sample_id FROM light_calibration_samples WHERE sample_id = ?;",
                (sample.sample_id,),
            ).fetchone()
            if existing is not None:
                raise DarkSkyDomainError(
                    code="ERR_DUPLICATE_CALIBRATION_SAMPLE",
                    message=f"Calibration sample '{sample.sample_id}' is already registered",
                    http_status=409,
                    details={"sample_id": sample.sample_id},
                )
            conn.execute(
                """
                INSERT INTO light_calibration_samples
                    (sample_id, night_utc_date, feature_name, value, source,
                     collected_at_epoch, is_revoked, revoked_reason,
                     registered_at_utc, revoked_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, 0, '', ?, NULL);
                """,
                (
                    sample.sample_id,
                    sample.night_utc_date,
                    sample.feature_name,
                    sample.value,
                    sample.source,
                    sample.collected_at_epoch,
                    now_iso,
                ),
            )
            row = conn.execute(
                "SELECT * FROM light_calibration_samples WHERE sample_id = ?;",
                (sample.sample_id,),
            ).fetchone()
        return _row_to_sample_record(row)

    def revoke_sample(self, sample_id: str, reason: str) -> CalibrationSampleRecord:
        """Soft-revoke a calibration sample; its audit row is retained forever.

        New ranking runs can no longer use any evidence containing this sample;
        previously archived runs keep their own embedded evidence fingerprint.
        """
        sid = str(sample_id).strip()
        if not sid:
            raise DarkSkyDomainError(
                code="ERR_INVALID_CALIBRATION_SAMPLE",
                message="sample_id must be a non-empty string",
                http_status=400,
            )
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.store.immediate_transaction() as conn:
            row = conn.execute(
                "SELECT * FROM light_calibration_samples WHERE sample_id = ?;",
                (sid,),
            ).fetchone()
            if row is None:
                raise DarkSkyDomainError(
                    code="ERR_CALIBRATION_SAMPLE_NOT_FOUND",
                    message=f"Calibration sample '{sid}' does not exist",
                    http_status=404,
                    details={"sample_id": sid},
                )
            if not bool(row["is_revoked"]):
                conn.execute(
                    """
                    UPDATE light_calibration_samples
                    SET is_revoked = 1, revoked_reason = ?, revoked_at_utc = ?
                    WHERE sample_id = ?;
                    """,
                    (str(reason).strip() or "calibration_sample_revoked", now_iso, sid),
                )
            row = conn.execute(
                "SELECT * FROM light_calibration_samples WHERE sample_id = ?;",
                (sid,),
            ).fetchone()
        return _row_to_sample_record(row)

    def list_samples(
        self,
        night_utc_date: str | None = None,
        include_revoked: bool = True,
    ) -> list[CalibrationSampleRecord]:
        """List ledger rows, optionally filtered by night and revocation state."""
        with self.store.read_connection() as conn:
            if night_utc_date is not None:
                if include_revoked:
                    rows = conn.execute(
                        """
                        SELECT * FROM light_calibration_samples
                        WHERE night_utc_date = ?
                        ORDER BY collected_at_epoch ASC, sample_id ASC;
                        """,
                        (night_utc_date,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM light_calibration_samples
                        WHERE night_utc_date = ? AND is_revoked = 0
                        ORDER BY collected_at_epoch ASC, sample_id ASC;
                        """,
                        (night_utc_date,),
                    ).fetchall()
            elif include_revoked:
                rows = conn.execute(
                    "SELECT * FROM light_calibration_samples "
                    "ORDER BY night_utc_date ASC, collected_at_epoch ASC, sample_id ASC;"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM light_calibration_samples WHERE is_revoked = 0 "
                    "ORDER BY night_utc_date ASC, collected_at_epoch ASC, sample_id ASC;"
                ).fetchall()
        return [_row_to_sample_record(row) for row in rows]

    def _active_samples_for_night(self, night_utc_date: str) -> list[CalibrationSample]:
        with self.store.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM light_calibration_samples
                WHERE night_utc_date = ? AND is_revoked = 0 AND feature_name = 'sqm_mag'
                ORDER BY collected_at_epoch ASC, sample_id ASC;
                """,
                (night_utc_date,),
            ).fetchall()
        return [
            CalibrationSample(
                sample_id=str(r["sample_id"]),
                night_utc_date=str(r["night_utc_date"]),
                feature_name=str(r["feature_name"]),
                value=float(r["value"]),
                source=str(r["source"]),
                collected_at_epoch=int(r["collected_at_epoch"]),
            )
            for r in rows
        ]

    def _revoked_ids_for_night(self, night_utc_date: str) -> tuple[str, ...]:
        with self.store.read_connection() as conn:
            rows = conn.execute(
                "SELECT sample_id FROM light_calibration_samples "
                "WHERE night_utc_date = ? AND is_revoked = 1 ORDER BY sample_id ASC;",
                (night_utc_date,),
            ).fetchall()
        return tuple(str(r["sample_id"]) for r in rows)

    # --------------------------------------------------------------- evidence
    def build_evidence(
        self,
        night_utc_date: str,
        calibration_priors: dict[str, dict[str, float]],
        min_nightly_samples: int,
        prior_effective_count: float,
        confidence_level: float,
        welford_eps: float,
        bortle_sqm_floors: dict[int, float] | None = None,
    ) -> LightCalibrationEvidence:
        """Build the full reviewable credential bundle for one observation night."""
        night = _coerce_utc_date(night_utc_date, "night_utc_date")
        floors = dict(DEFAULT_BORTLE_SQM_FLOORS if bortle_sqm_floors is None else bortle_sqm_floors)
        fuser = LightCalibrationFuser(
            min_nightly_samples=min_nightly_samples,
            prior_effective_count=prior_effective_count,
            confidence_level=confidence_level,
            welford_eps=welford_eps,
        )
        with self._lock:
            nightly_sqm = self._active_samples_for_night(night)
            revoked_ids = self._revoked_ids_for_night(night)

            feature_evidence: list[FeatureCalibrationEvidence] = []
            for feature_name in (
                "sqm_mag",
                "cloud_cover_idx",
                "seeing_arcsec",
                "horizon_clearance_deg",
                "wind_gust_mps",
            ):
                prior = calibration_priors.get(feature_name)
                if not isinstance(prior, dict):
                    raise DarkSkyDomainError(
                        code="ERR_MISSING_CALIBRATION_PRIOR",
                        message=f"Missing calibration prior for feature '{feature_name}'",
                        http_status=400,
                    )
                samples = nightly_sqm if feature_name == "sqm_mag" else []
                feature_evidence.append(
                    fuser.fuse_feature(
                        feature_name=feature_name,
                        prior_mean=float(prior["mean"]),
                        prior_std=float(prior["std"]),
                        nightly_samples=samples,
                    )
                )

        fingerprint_payload = {
            "night_utc_date": night,
            "min_nightly_samples": int(min_nightly_samples),
            "confidence_level": float(confidence_level),
            "prior_effective_count": float(prior_effective_count),
            "bortle_sqm_floors": {str(k): float(v) for k, v in sorted(floors.items())},
            "active_samples": [s.to_dict() for s in nightly_sqm],
            "revoked_sample_ids": list(revoked_ids),
            "priors": {
                k: {"mean": float(v["mean"]), "std": float(v["std"])}
                for k, v in sorted(calibration_priors.items())
            },
        }
        evidence = LightCalibrationEvidence(
            evidence_fingerprint=canonical_config_hash(fingerprint_payload),
            night_utc_date=night,
            min_nightly_samples=int(min_nightly_samples),
            confidence_level=float(confidence_level),
            active_sample_count=len(nightly_sqm),
            revoked_sample_ids=revoked_ids,
            feature_evidence=tuple(feature_evidence),
            bortle_sqm_floors={str(k): float(v) for k, v in sorted(floors.items())},
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        return evidence

    def apply_light_gate(
        self,
        evidence: LightCalibrationEvidence,
        camps: Sequence[CampTelemetry],
    ) -> LightAuditDecision:
        """Reject camps whose SQM confidence band crosses their Bortle light ceiling."""
        sqm_ev = evidence.sqm_evidence()
        floors = {int(k): float(v) for k, v in evidence.bortle_sqm_floors.items()}
        fuser = LightCalibrationFuser(
            min_nightly_samples=evidence.min_nightly_samples,
            prior_effective_count=sqm_ev.prior_effective_count,
            confidence_level=evidence.confidence_level,
        )
        accepted: list[str] = []
        rejected: list[LightGateRejectedCamp] = []
        for camp in camps:
            if camp.is_padding:
                continue
            passes, floor = fuser.apply_bortle_band_gate(
                sqm_evidence=sqm_ev,
                bortle_class=camp.bortle_class,
                observed_sqm=camp.sqm_mag,
                bortle_sqm_floors=floors,
            )
            if passes:
                accepted.append(camp.camp_id)
            else:
                rejected.append(
                    LightGateRejectedCamp(
                        camp_id=camp.camp_id,
                        name=camp.name,
                        terrain=camp.terrain,
                        bortle_class=camp.bortle_class,
                        sqm_mag=camp.sqm_mag,
                        sqm_band_lower=sqm_ev.band_lower,
                        sqm_band_upper=sqm_ev.band_upper,
                        bortle_sqm_floor=floor,
                        confidence_level=evidence.confidence_level,
                        evidence_fingerprint=evidence.evidence_fingerprint,
                        reason_code=REASON_LIGHT_BAND_EXCEEDS_BORTLE,
                        detail=(
                            f"SQM confidence band [{sqm_ev.band_lower:.4f}, {sqm_ev.band_upper:.4f}] "
                            f"lower edge crosses Bortle class {camp.bortle_class} light ceiling "
                            f"{floor:.4f} mag/arcsec^2"
                        ),
                    )
                )
        return LightAuditDecision(
            evidence=evidence,
            accepted_camp_ids=tuple(accepted),
            rejected=tuple(rejected),
        )

    @staticmethod
    def evidence_to_frozen_stats(
        evidence: LightCalibrationEvidence,
        welford_eps: float,
    ) -> FrozenScalerStats:
        """Convert fused evidence into the exact frozen statistics the fine-ranker must consume."""
        summaries: list[FeatureStatsSummary] = []
        for item in evidence.feature_evidence:
            summaries.append(
                FeatureStatsSummary(
                    feature_name=item.feature_name,
                    count=item.nightly_sample_count,
                    mean=item.fused_mean,
                    variance=item.fused_variance,
                    std_safe=item.fused_std_safe,
                    zero_variance_clamped=item.fused_variance <= 1e-15,
                )
            )
        return FrozenScalerStats(
            eps=welford_eps,
            features=tuple(summaries),
            stats_source=f"light_audit_evidence:{evidence.evidence_fingerprint[:16]}",
        )
