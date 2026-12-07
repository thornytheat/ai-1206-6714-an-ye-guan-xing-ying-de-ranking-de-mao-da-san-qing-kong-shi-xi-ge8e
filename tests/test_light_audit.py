"""Unit tests for light-pollution calibration evidence, shrinkage fusion, and Bortle band gate."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from stargaze_camp_rank.astro_ctx_prep import CampTelemetry, HalfOpenUtcInterval
from stargaze_camp_rank.core import DarkSkyDomainError, DarkSkyWalStore
from stargaze_camp_rank.light_audit import (
    LightAuditService,
    LightCalibrationFuser,
    student_t_quantile,
)
from stargaze_camp_rank.light_audit.contracts import (
    EVIDENCE_SOURCE_GLOBAL_PRIOR,
    EVIDENCE_SOURCE_SHRINKAGE_BLEND,
)


def _make_camp(camp_id: str, bortle: int, sqm: float) -> CampTelemetry:
    iv = HalfOpenUtcInterval(
        start_epoch=1796562000,
        end_epoch=1796580000,
        start_iso="2026-12-06T13:00:00Z",
        end_iso="2026-12-06T18:00:00Z",
    )
    return CampTelemetry(
        camp_id=camp_id,
        name=camp_id,
        terrain="alpine",
        bortle_class=bortle,
        sqm_mag=sqm,
        cloud_cover_idx=0.1,
        seeing_arcsec=1.2,
        horizon_clearance_deg=80.0,
        wind_gust_mps=3.0,
        moonset_window=iv,
        clear_window=iv,
        elevation_m=3000.0,
    )


def _sample(sample_id: str, value: float, night: str = "2026-12-06", epoch: int = 1796560000) -> dict:
    return {
        "sample_id": sample_id,
        "night_utc_date": night,
        "feature_name": "sqm_mag",
        "value": value,
        "source": "field-sqm-meter",
        "collected_at_epoch": epoch,
    }


class TestStudentT(unittest.TestCase):
    def test_quantile_matches_tables_and_normal_limit(self) -> None:
        self.assertAlmostEqual(student_t_quantile(0.975, 5), 2.5706, places=3)
        self.assertAlmostEqual(student_t_quantile(0.975, 30), 2.0423, places=3)
        self.assertAlmostEqual(student_t_quantile(0.975, 100000), 1.95996, places=3)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(DarkSkyDomainError) as ctx_p:
            student_t_quantile(1.0, 5)
        self.assertEqual(ctx_p.exception.code, "ERR_INVALID_CONFIDENCE_LEVEL")
        with self.assertRaises(DarkSkyDomainError) as ctx_d:
            student_t_quantile(0.95, 0.0)
        self.assertEqual(ctx_d.exception.code, "ERR_INVALID_T_DOF")


class TestShrinkageFusion(unittest.TestCase):
    def setUp(self) -> None:
        self.priors = {
            "sqm_mag": {"mean": 21.35, "std": 0.55},
            "cloud_cover_idx": {"mean": 0.18, "std": 0.14},
            "seeing_arcsec": {"mean": 1.65, "std": 0.62},
            "horizon_clearance_deg": {"mean": 72.0, "std": 11.5},
            "wind_gust_mps": {"mean": 4.8, "std": 2.4},
        }
        self.fuser = LightCalibrationFuser(
            min_nightly_samples=3,
            prior_effective_count=10.0,
            confidence_level=0.95,
        )

    def test_global_prior_scope_when_nightly_below_minimum(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        sparse = [
            CalibrationSample("s1", "2026-12-06", "sqm_mag", 22.0, "m", 1),
            CalibrationSample("s2", "2026-12-06", "sqm_mag", 21.8, "m", 2),
        ]
        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, sparse)
        self.assertEqual(ev.evidence_source, EVIDENCE_SOURCE_GLOBAL_PRIOR)
        self.assertEqual(ev.nightly_sample_count, 2)
        self.assertEqual(ev.shrinkage_weight_prior, 1.0)
        self.assertEqual(ev.fused_mean, 21.35)
        self.assertFalse(ev.band_enforceable)

    def test_shrinkage_blend_scope_and_weights(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        nightly = [
            CalibrationSample(f"s{i}", "2026-12-06", "sqm_mag", v, "m", i)
            for i, v in enumerate((22.1, 22.0, 21.9, 22.05), start=1)
        ]
        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, nightly)
        self.assertEqual(ev.evidence_source, EVIDENCE_SOURCE_SHRINKAGE_BLEND)
        self.assertEqual(ev.nightly_sample_count, 4)
        # kappa=10 prior weight, n=4 nightly weight
        self.assertAlmostEqual(ev.shrinkage_weight_prior, 10.0 / 14.0, places=9)
        nightly_mean = (22.1 + 22.0 + 21.9 + 22.05) / 4.0
        expect_mean = (10.0 / 14.0) * 21.35 + (4.0 / 14.0) * nightly_mean
        self.assertAlmostEqual(ev.fused_mean, expect_mean, places=9)
        self.assertTrue(ev.band_enforceable)
        self.assertLess(ev.band_lower, ev.fused_mean)
        self.assertGreater(ev.band_upper, ev.fused_mean)
        self.assertEqual(len(ev.active_sample_ids), 4)

    def test_non_sqm_features_never_carry_enforceable_band(self) -> None:
        ev = self.fuser.fuse_feature("wind_gust_mps", 4.8, 2.4, [])
        self.assertFalse(ev.band_enforceable)
        self.assertEqual(ev.band_half_width, 0.0)

    def test_invalid_constructor_arguments(self) -> None:
        with self.assertRaises(DarkSkyDomainError):
            LightCalibrationFuser(0, 10.0, 0.95)
        with self.assertRaises(DarkSkyDomainError):
            LightCalibrationFuser(3, 0.0, 0.95)
        with self.assertRaises(DarkSkyDomainError):
            LightCalibrationFuser(3, 10.0, 1.5)


class TestBortleBandGate(unittest.TestCase):
    def setUp(self) -> None:
        self.fuser = LightCalibrationFuser(3, 10.0, 0.95)
        self.floors = {1: 21.75, 2: 21.55, 3: 21.25, 4: 20.75}

    def test_prior_only_credential_always_passes(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, [])
        # Even a nominally bright camp cannot be rejected without same-night evidence.
        passes, floor = self.fuser.apply_bortle_band_gate(ev, 1, 20.5, self.floors)
        self.assertTrue(passes)
        self.assertEqual(floor, 21.75)

    def test_band_crossing_ceiling_is_rejected(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        # Same-night readings centered low with spread -> lower band edge under Bortle-1 floor.
        nightly = [
            CalibrationSample(f"s{i}", "2026-12-06", "sqm_mag", v, "m", i)
            for i, v in enumerate((21.4, 21.2, 21.5, 21.3), start=1)
        ]
        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, nightly)
        self.assertTrue(ev.band_enforceable)
        passes, _ = self.fuser.apply_bortle_band_gate(ev, 1, 21.35, self.floors)
        self.assertFalse(passes)

    def test_dark_tight_band_passes(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        nightly = [
            CalibrationSample(f"s{i}", "2026-12-06", "sqm_mag", v, "m", i)
            for i, v in enumerate((22.2, 22.25, 22.18, 22.22), start=1)
        ]
        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, nightly)
        # Lower band edge ~20.29: a Bortle-4 ceiling (20.75) is crossed, a
        # Bortle-5 ceiling (20.0) is not, exercising the boundary both ways.
        fails_b4, _ = self.fuser.apply_bortle_band_gate(ev, 4, 22.2, self.floors)
        passes_b5, _ = self.fuser.apply_bortle_band_gate(
            ev, 5, 22.2, {**self.floors, 5: 20.0}
        )
        self.assertFalse(fails_b4)
        self.assertTrue(passes_b5)

    def test_missing_floor_raises(self) -> None:
        from stargaze_camp_rank.light_audit.contracts import CalibrationSample

        nightly = [CalibrationSample(f"s{i}", "2026-12-06", "sqm_mag", 22.0, "m", i) for i in range(1, 5)]
        ev = self.fuser.fuse_feature("sqm_mag", 21.35, 0.55, nightly)
        with self.assertRaises(DarkSkyDomainError) as ctx:
            self.fuser.apply_bortle_band_gate(ev, 9, 22.0, {1: 21.75})
        self.assertEqual(ctx.exception.code, "ERR_MISSING_BORTLE_SQM_FLOOR")


class TestLightAuditLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = DarkSkyWalStore(Path(self.tmp.name) / "light.sqlite3")
        self.service = LightAuditService(self.store)

    def test_register_list_revoke_lifecycle(self) -> None:
        rec = self.service.register_sample(_sample("S-1", 22.1))
        self.assertFalse(rec.is_revoked)
        self.assertEqual(rec.feature_name, "sqm_mag")

        # Duplicate registration is rejected under a distinct conflict code.
        with self.assertRaises(DarkSkyDomainError) as ctx_dup:
            self.service.register_sample(_sample("S-1", 22.1))
        self.assertEqual(ctx_dup.exception.code, "ERR_DUPLICATE_CALIBRATION_SAMPLE")
        self.assertEqual(ctx_dup.exception.http_status, 409)

        active = self.service.list_samples(night_utc_date="2026-12-06", include_revoked=False)
        self.assertEqual(len(active), 1)

        revoked = self.service.revoke_sample("S-1", "sensor drift suspected")
        self.assertTrue(revoked.is_revoked)
        self.assertEqual(revoked.revoked_reason, "sensor drift suspected")
        self.assertIsNotNone(revoked.revoked_at_utc)

        # Revocation is soft: the audit row remains but leaves the active set.
        still_listed = self.service.list_samples(night_utc_date="2026-12-06", include_revoked=True)
        self.assertEqual(len(still_listed), 1)
        self.assertEqual(self.service.list_samples("2026-12-06", include_revoked=False), [])

        # Revoking again is idempotent rather than an error.
        again = self.service.revoke_sample("S-1", "second note")
        self.assertTrue(again.is_revoked)

    def test_revoke_unknown_sample_404(self) -> None:
        with self.assertRaises(DarkSkyDomainError) as ctx:
            self.service.revoke_sample("NOPE", "x")
        self.assertEqual(ctx.exception.code, "ERR_CALIBRATION_SAMPLE_NOT_FOUND")
        self.assertEqual(ctx.exception.http_status, 404)

    def test_rejects_invalid_sample_payloads(self) -> None:
        with self.assertRaises(DarkSkyDomainError):
            self.service.register_sample({})
        with self.assertRaises(DarkSkyDomainError) as ctx_feat:
            self.service.register_sample(
                {
                    "sample_id": "x",
                    "night_utc_date": "2026-12-06",
                    "feature_name": "wind_gust_mps",
                    "value": 3.0,
                    "collected_at_epoch": 1,
                }
            )
        self.assertEqual(ctx_feat.exception.code, "ERR_INVALID_CALIBRATION_SAMPLE")
        with self.assertRaises(DarkSkyDomainError):
            self.service.register_sample(
                {
                    "sample_id": "y",
                    "night_utc_date": "12/06/2026",
                    "feature_name": "sqm_mag",
                    "value": 22.0,
                    "collected_at_epoch": 1,
                }
            )
        with self.assertRaises(DarkSkyDomainError):
            self.service.register_sample(
                {
                    "sample_id": "z",
                    "night_utc_date": "2026-12-06",
                    "feature_name": "sqm_mag",
                    "value": float("nan"),
                    "collected_at_epoch": 1,
                }
            )

    def test_evidence_excludes_revoked_and_is_deterministic(self) -> None:
        priors = {"sqm_mag": {"mean": 21.35, "std": 0.55}}
        for i, v in enumerate((22.1, 22.0, 21.95), start=1):
            self.service.register_sample(_sample(f"S-{i}", v, epoch=100 + i))
        self.service.register_sample(_sample("S-BAD", 18.0, epoch=200))
        self.service.revoke_sample("S-BAD", "anomalous glare")

        ev1 = self.service.build_evidence(
            night_utc_date="2026-12-06",
            calibration_priors={
                **{k: {"mean": 0.0, "std": 1.0} for k in
                ("cloud_cover_idx", "seeing_arcsec", "horizon_clearance_deg", "wind_gust_mps")},
                **priors,
            },
            min_nightly_samples=3,
            prior_effective_count=10.0,
            confidence_level=0.95,
            welford_eps=1e-8,
        )
        ev2 = self.service.build_evidence(
            night_utc_date="2026-12-06",
            calibration_priors={
                **{k: {"mean": 0.0, "std": 1.0} for k in
                ("cloud_cover_idx", "seeing_arcsec", "horizon_clearance_deg", "wind_gust_mps")},
                **priors,
            },
            min_nightly_samples=3,
            prior_effective_count=10.0,
            confidence_level=0.95,
            welford_eps=1e-8,
        )
        self.assertEqual(ev1.evidence_fingerprint, ev2.evidence_fingerprint)
        self.assertEqual(ev1.active_sample_count, 3)
        self.assertEqual(ev1.revoked_sample_ids, ("S-BAD",))
        sqm = ev1.sqm_evidence()
        self.assertEqual(set(sqm.active_sample_ids), {"S-1", "S-2", "S-3"})
        self.assertTrue(sqm.band_enforceable)

    def test_evidence_fingerprint_changes_after_revocation(self) -> None:
        priors = {
            "sqm_mag": {"mean": 21.35, "std": 0.55},
            "cloud_cover_idx": {"mean": 0.18, "std": 0.14},
            "seeing_arcsec": {"mean": 1.65, "std": 0.62},
            "horizon_clearance_deg": {"mean": 72.0, "std": 11.5},
            "wind_gust_mps": {"mean": 4.8, "std": 2.4},
        }
        for i, v in enumerate((22.1, 22.0, 21.9), start=1):
            self.service.register_sample(_sample(f"S-{i}", v, epoch=100 + i))
        before = self.service.build_evidence(
            "2026-12-06", priors, 3, 10.0, 0.95, 1e-8,
        )
        self.service.revoke_sample("S-3", "withdrawn")
        after = self.service.build_evidence(
            "2026-12-06", priors, 3, 10.0, 0.95, 1e-8,
        )
        self.assertNotEqual(before.evidence_fingerprint, after.evidence_fingerprint)
        self.assertEqual(after.sqm_evidence().evidence_source, EVIDENCE_SOURCE_GLOBAL_PRIOR)

    def test_apply_light_gate_rejects_and_accepts(self) -> None:
        priors = {
            "sqm_mag": {"mean": 21.35, "std": 0.55},
            "cloud_cover_idx": {"mean": 0.18, "std": 0.14},
            "seeing_arcsec": {"mean": 1.65, "std": 0.62},
            "horizon_clearance_deg": {"mean": 72.0, "std": 11.5},
            "wind_gust_mps": {"mean": 4.8, "std": 2.4},
        }
        for i, v in enumerate((21.4, 21.2, 21.45, 21.3), start=1):
            self.service.register_sample(_sample(f"S-{i}", v, epoch=100 + i))
        evidence = self.service.build_evidence(
            "2026-12-06", priors, 3, 10.0, 0.95, 1e-8,
        )
        # Fused lower band edge ~20.34: Bortle-4 ceiling (20.75) is crossed by
        # the first camp, while Bortle-6 ceiling (19.0) leaves the second inside.
        bright = _make_camp("BRIGHT-B4", 4, 21.3)
        dark = _make_camp("OK-B6", 6, 21.3)
        decision = self.service.apply_light_gate(evidence, [bright, dark])
        rejected_ids = {r.camp_id for r in decision.rejected}
        self.assertIn("BRIGHT-B4", rejected_ids)
        self.assertNotIn("OK-B6", rejected_ids)
        only = next(r for r in decision.rejected if r.camp_id == "BRIGHT-B4")
        self.assertEqual(only.reason_code, "LIGHT_BAND_EXCEEDS_BORTLE_LIMIT")
        self.assertEqual(only.evidence_fingerprint, evidence.evidence_fingerprint)

    def test_frozen_stats_match_evidence_exactly(self) -> None:
        priors = {
            "sqm_mag": {"mean": 21.35, "std": 0.55},
            "cloud_cover_idx": {"mean": 0.18, "std": 0.14},
            "seeing_arcsec": {"mean": 1.65, "std": 0.62},
            "horizon_clearance_deg": {"mean": 72.0, "std": 11.5},
            "wind_gust_mps": {"mean": 4.8, "std": 2.4},
        }
        for i, v in enumerate((22.1, 22.0, 21.9), start=1):
            self.service.register_sample(_sample(f"S-{i}", v, epoch=100 + i))
        evidence = self.service.build_evidence(
            "2026-12-06", priors, 3, 10.0, 0.95, 1e-8,
        )
        frozen = LightAuditService.evidence_to_frozen_stats(evidence, 1e-8)
        for item in frozen.features:
            src = evidence.feature_map()[item.feature_name]
            self.assertEqual(item.mean, src.fused_mean)
            self.assertEqual(item.variance, src.fused_variance)
            self.assertTrue(math.isfinite(item.std_safe))
        self.assertIn("light_audit_evidence", frozen.stats_source)


if __name__ == "__main__":
    unittest.main()
