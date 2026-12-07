"""Integration tests for reviewable light-pollution evidence, revocation, and rollback replay."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from stargaze_camp_rank.cli import StargazeRankRuntime
from stargaze_camp_rank.server import create_server

NIGHT = "2026-12-06"


def _sqm_sample(sample_id: str, value: float, epoch: int = 1796560000) -> dict:
    return {
        "sample_id": sample_id,
        "night_utc_date": NIGHT,
        "feature_name": "sqm_mag",
        "value": value,
        "source": "field-sqm-meter",
        "collected_at_epoch": epoch,
    }


class TestLightAuditIntegration(unittest.TestCase):
    @staticmethod
    def _project_root() -> Path:
        return Path(__file__).resolve().parents[1]

    def _load_nominal_inputs(self) -> tuple[dict, list[dict]]:
        sample_dir = self._project_root() / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))
        return expeditions["nominal_expedition"], camps

    def test_evidence_independent_of_candidate_cohort_composition(self) -> None:
        """Same-night samples come from the ledger, so changing the candidate batch
        composition must not change the fused calibration credential."""
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "indep.sqlite3")
            for i, v in enumerate((22.1, 22.0, 21.95, 22.05), start=1):
                runtime.register_calibration_sample(_sqm_sample(f"S-{i}", v, epoch=100 + i))

            full = runtime.execute_ranking_pipeline(expedition, camps)
            half = runtime.execute_ranking_pipeline(expedition, camps[: len(camps) // 2])
            self.assertEqual(
                full["light_audit"]["evidence"]["evidence_fingerprint"],
                half["light_audit"]["evidence"]["evidence_fingerprint"],
            )
            sqm_full = next(
                f for f in full["light_audit"]["evidence"]["feature_evidence"]
                if f["feature_name"] == "sqm_mag"
            )
            sqm_half = next(
                f for f in half["light_audit"]["evidence"]["feature_evidence"]
                if f["feature_name"] == "sqm_mag"
            )
            self.assertEqual(sqm_full["fused_mean"], sqm_half["fused_mean"])
            self.assertEqual(sqm_full["nightly_sample_count"], 4)

    def test_revocation_changes_credential_and_blocks_band_crossing_camp(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "rev.sqlite3")

            # No same-night evidence yet: prior-only credential, gate vacates, nobody blocked.
            before = runtime.execute_ranking_pipeline(expedition, camps)
            self.assertEqual(before["light_audit"]["rejected_count"], 0)
            prior_fp = before["light_audit"]["evidence"]["evidence_fingerprint"]

            # Register low, spread same-night readings so the shrinkage band lower
            # edge crosses the Bortle-4 light ceiling used by the nominal expedition.
            for i, v in enumerate((21.0, 20.8, 21.1, 20.9), start=1):
                runtime.register_calibration_sample(_sqm_sample(f"S-{i}", v, epoch=100 + i))
            blocked = runtime.execute_ranking_pipeline(expedition, camps)
            blocked_fp = blocked["light_audit"]["evidence"]["evidence_fingerprint"]
            self.assertNotEqual(prior_fp, blocked_fp)
            self.assertGreaterEqual(blocked["light_audit"]["rejected_count"], 1)
            rejected_codes = {r["reason_code"] for r in blocked["light_audit"]["rejected"]}
            self.assertEqual(rejected_codes, {"LIGHT_BAND_EXCEEDS_BORTLE_LIMIT"})
            # Rejected camps must never appear in the final slate.
            rejected_ids = {r["camp_id"] for r in blocked["light_audit"]["rejected"]}
            slate_ids = {c["camp_id"] for c in blocked["moonset_rerank"]["final_slate"]}
            self.assertTrue(rejected_ids.isdisjoint(slate_ids))

            # Revoke every active sample: new run falls back to prior-only scope and
            # must not reuse the withdrawn shrinkage credential.
            for i in range(1, 5):
                runtime.revoke_calibration_sample(f"S-{i}", "sensor batch recalled")
            after = runtime.execute_ranking_pipeline(expedition, camps)
            after_ev = after["light_audit"]["evidence"]
            self.assertEqual(after_ev["active_sample_count"], 0)
            self.assertEqual(after_ev["revoked_sample_ids"], ["S-1", "S-2", "S-3", "S-4"])
            self.assertNotEqual(after_ev["evidence_fingerprint"], blocked_fp)
            self.assertEqual(after["light_audit"]["rejected_count"], 0)
            sqm = next(f for f in after_ev["feature_evidence"] if f["feature_name"] == "sqm_mag")
            self.assertEqual(sqm["evidence_source"], "global_prior_only")
            self.assertFalse(sqm["band_enforceable"])

    def test_archive_embeds_same_credential_as_fine_ranker(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "arch.sqlite3")
            for i, v in enumerate((22.1, 22.0, 21.9), start=1):
                runtime.register_calibration_sample(_sqm_sample(f"S-{i}", v, epoch=100 + i))
            out = runtime.execute_ranking_pipeline(expedition, camps)

            fine_fp = out["fine_ranking"]["evidence_fingerprint"]
            archive_fp = out["archive_record"]["evidence_fingerprint"]
            evidence_fp = out["light_audit"]["evidence"]["evidence_fingerprint"]
            self.assertEqual(fine_fp, archive_fp)
            self.assertEqual(fine_fp, evidence_fp)

            archived_evidence = out["archive_record"]["calibration_evidence"]
            self.assertEqual(archived_evidence["evidence_fingerprint"], evidence_fp)
            archived_sqm = next(
                f for f in archived_evidence["feature_evidence"] if f["feature_name"] == "sqm_mag"
            )
            self.assertEqual(archived_sqm["active_sample_ids"], ["S-1", "S-2", "S-3"])

            # The log query returns the embedded credential as well.
            logs = runtime.query_logs(limit=5)
            record = logs["records"][0]
            self.assertEqual(record["evidence_fingerprint"], evidence_fp)
            self.assertIsNotNone(record["calibration_evidence"])

    def test_replay_returns_original_ranking_and_evidence_after_revocation(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "replay.sqlite3")
            for i, v in enumerate((21.0, 20.8, 21.1, 20.9), start=1):
                runtime.register_calibration_sample(_sqm_sample(f"S-{i}", v, epoch=100 + i))
            original = runtime.execute_ranking_pipeline(expedition, camps)
            run_id = original["run_id"]
            original_fp = original["light_audit"]["evidence"]["evidence_fingerprint"]
            original_ranking = [
                (c["camp_id"], c["final_rank"], c["final_score"])
                for c in original["moonset_rerank"]["final_slate"]
            ]

            # Withdraw the evidence and rerun; the new slate differs but replay stays frozen.
            for i in range(1, 5):
                runtime.revoke_calibration_sample(f"S-{i}", "recall")
            runtime.execute_ranking_pipeline(expedition, camps)

            replay = runtime.replay_slate_run(run_id)
            self.assertTrue(replay["replay"])
            self.assertEqual(replay["evidence_fingerprint"], original_fp)
            self.assertEqual(
                replay["calibration_evidence"]["evidence_fingerprint"],
                original_fp,
            )
            replay_ranking = [
                (c["camp_id"], c["final_rank"], c["final_score"])
                for c in replay["final_slate"]
            ]
            self.assertEqual(replay_ranking, original_ranking)

    def test_replay_unknown_run_returns_404(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "missing.sqlite3")
            from stargaze_camp_rank.core import DarkSkyDomainError

            with self.assertRaises(DarkSkyDomainError) as ctx:
                runtime.replay_slate_run("RUN-DOES-NOT-EXIST")
            self.assertEqual(ctx.exception.code, "ERR_SLATE_RUN_NOT_FOUND")
            self.assertEqual(ctx.exception.http_status, 404)

    def test_rollback_then_replay_restores_ranking_under_historical_policy(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "rollback.sqlite3")
            v1 = runtime.cfg_hub.get_active_policy()
            first = runtime.execute_ranking_pipeline(expedition, camps)
            first_run_id = first["run_id"]
            first_fp = first["config_hash"]
            first_ranking = [(c["camp_id"], c["final_score"]) for c in first["moonset_rerank"]["final_slate"]]

            # Publish v2 with a materially different temperature and decay alpha.
            payload_v2 = v1.to_payload_dict()
            payload_v2["temperature"] = 2.4
            payload_v2["clear_window_decay"]["decay_blend_alpha"] = 0.7
            runtime.publish_policy(expected_version=1, policy_payload=payload_v2, note="v2")
            second = runtime.execute_ranking_pipeline(expedition, camps)
            self.assertNotEqual(second["config_hash"], first_fp)

            # Concurrent rollback using a stale expected version must be rejected.
            from stargaze_camp_rank.core import DarkSkyDomainError

            with self.assertRaises(DarkSkyDomainError) as ctx_stale:
                runtime.rollback_policy(expected_version=1, target_version=1, note="stale")
            self.assertEqual(ctx_stale.exception.code, "ERR_STALE_POLICY_VERSION")

            # Correct optimistic rollback restores the v1 hash.
            rb = runtime.rollback_policy(expected_version=2, target_version=1, note="revert")
            self.assertEqual(rb["active_config_hash"], first_fp)

            # Replaying the original run returns the exact v1-era ranking and credential,
            # even though intervening runs happened under v2.
            replay = runtime.replay_slate_run(first_run_id)
            self.assertEqual(replay["archived_config_hash"], first_fp)
            self.assertTrue(replay["matches_active_policy"])
            replay_ranking = [(c["camp_id"], c["final_score"]) for c in replay["final_slate"]]
            self.assertEqual(replay_ranking, first_ranking)

            # A fresh run after rollback reproduces the original v1 ranking numbers.
            rerun = runtime.execute_ranking_pipeline(expedition, camps)
            self.assertEqual(rerun["config_hash"], first_fp)
            rerun_ranking = [(c["camp_id"], c["final_score"]) for c in rerun["moonset_rerank"]["final_slate"]]
            self.assertEqual(rerun_ranking, first_ranking)


class TestLightAuditHttp(unittest.TestCase):
    def _http_json(self, url: str, method: str = "GET", payload: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_calibration_and_replay_endpoints(self) -> None:
        root = Path(__file__).resolve().parents[1]
        sample_dir = root / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            server, runtime = create_server("127.0.0.1", 0, db_path=str(Path(tmp) / "http.sqlite3"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{port}"
                st, rec = self._http_json(
                    f"{base}/api/astro/calibration/register",
                    method="POST",
                    payload=_sqm_sample("W-1", 22.05),
                )
                self.assertEqual(st, 200)
                self.assertEqual(rec["sample_id"], "W-1")

                st, listing = self._http_json(f"{base}/api/astro/calibration/samples?night_utc_date={NIGHT}")
                self.assertEqual(st, 200)
                self.assertEqual(listing["total_returned"], 1)

                st, ranked = self._http_json(
                    f"{base}/api/astro/rank",
                    method="POST",
                    payload={"expedition": expeditions["nominal_expedition"], "candidates": camps},
                )
                self.assertEqual(st, 200)
                run_id = ranked["run_id"]
                self.assertTrue(ranked["light_audit"]["evidence"]["active_sample_count"] >= 1)

                st, replay = self._http_json(f"{base}/api/astro/replay?run_id={run_id}")
                self.assertEqual(st, 200)
                self.assertTrue(replay["replay"])
                self.assertEqual(replay["run_id"], run_id)
                self.assertEqual(
                    replay["evidence_fingerprint"],
                    ranked["light_audit"]["evidence"]["evidence_fingerprint"],
                )

                st, revoked = self._http_json(
                    f"{base}/api/astro/calibration/revoke",
                    method="POST",
                    payload={"sample_id": "W-1", "reason": "http revoke"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(revoked["is_revoked"])

                st, active_only = self._http_json(
                    f"{base}/api/astro/calibration/samples?night_utc_date={NIGHT}&active_only=true"
                )
                self.assertEqual(st, 200)
                self.assertEqual(active_only["total_returned"], 0)

                st, err = self._http_json(f"{base}/api/astro/replay")
                self.assertEqual(st, 400)
                self.assertEqual(err["error_code"], "ERR_INVALID_QUERY")
            finally:
                server.shutdown()
                server.server_close()


class TestLightAuditCacheAndPolicy(unittest.TestCase):
    @staticmethod
    def _project_root() -> Path:
        return Path(__file__).resolve().parents[1]

    def _load_nominal_inputs(self) -> tuple[dict, list[dict]]:
        sample_dir = self._project_root() / "sample_data"
        expeditions = json.loads((sample_dir / "expedition_requests.json").read_text(encoding="utf-8"))
        camps = json.loads((sample_dir / "camp_telemetry_nominal.json").read_text(encoding="utf-8"))
        return expeditions["nominal_expedition"], camps

    def test_revocation_invalidates_fine_ranker_cache_via_fingerprint(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "cache.sqlite3")
            for i, v in enumerate((22.1, 22.0, 21.9), start=1):
                runtime.register_calibration_sample(_sqm_sample(f"S-{i}", v, epoch=100 + i))

            first = runtime.execute_ranking_pipeline(expedition, camps)
            second = runtime.execute_ranking_pipeline(expedition, camps)
            # Same credential fingerprint -> fine ranker cache may serve the prior result.
            self.assertTrue(second["fine_ranking"]["cache_hit"])
            self.assertEqual(
                first["fine_ranking"]["evidence_fingerprint"],
                second["fine_ranking"]["evidence_fingerprint"],
            )

            runtime.revoke_calibration_sample("S-3", "recall")
            third = runtime.execute_ranking_pipeline(expedition, camps)
            # The fingerprint enters the cache key, so withdrawn evidence cannot hit the old entry.
            self.assertFalse(third["fine_ranking"]["cache_hit"])
            self.assertNotEqual(
                first["fine_ranking"]["evidence_fingerprint"],
                third["fine_ranking"]["evidence_fingerprint"],
            )

    def test_policy_light_audit_validation_and_defaults(self) -> None:
        from stargaze_camp_rank.core import DarkSkyDomainError
        from stargaze_camp_rank.darksky_cfg_hub.policy_registry import validate_policy_payload

        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "pol.sqlite3")
            active = runtime.cfg_hub.get_active_policy()
            # Seeded policy carries the validated light_audit section with defaults.
            self.assertEqual(active.light_audit["min_nightly_samples"], 3)
            self.assertEqual(active.light_audit["confidence_level"], 0.95)
            self.assertEqual(active.light_audit["bortle_sqm_floors"]["1"], 21.75)

            payload = active.to_payload_dict()
            valid = validate_policy_payload(payload)
            self.assertEqual(valid["light_audit"]["bortle_sqm_floors"]["4"], 20.75)

            bad_min = dict(payload)
            bad_min["light_audit"] = {**payload["light_audit"], "min_nightly_samples": 0}
            with self.assertRaises(DarkSkyDomainError):
                validate_policy_payload(bad_min)

            bad_conf = dict(payload)
            bad_conf["light_audit"] = {**payload["light_audit"], "confidence_level": 1.5}
            with self.assertRaises(DarkSkyDomainError):
                validate_policy_payload(bad_conf)

            bad_floor = dict(payload)
            bad_floor["light_audit"] = {
                **payload["light_audit"],
                "bortle_sqm_floors": {"1": 99.0},
            }
            with self.assertRaises(DarkSkyDomainError):
                validate_policy_payload(bad_floor)

    def test_legacy_policy_without_light_audit_gets_defaults(self) -> None:
        from stargaze_camp_rank.darksky_cfg_hub.policy_registry import validate_policy_payload

        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "legacy.sqlite3")
            payload = runtime.cfg_hub.get_active_policy().to_payload_dict()
            del payload["light_audit"]
            normalized = validate_policy_payload(payload)
            self.assertEqual(normalized["light_audit"]["min_nightly_samples"], 3)
            self.assertEqual(normalized["light_audit"]["confidence_level"], 0.95)

    def test_disabling_light_audit_keeps_legacy_pipeline_path(self) -> None:
        expedition, camps = self._load_nominal_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            runtime = StargazeRankRuntime(db_path=Path(tmp) / "disabled.sqlite3")
            runtime.register_calibration_sample(_sqm_sample("S-1", 20.8))
            out = runtime.execute_ranking_pipeline(
                expedition, camps, use_light_audit=False, use_batch_welford=True
            )
            self.assertNotIn("light_audit", out)
            self.assertEqual(out["fine_ranking"]["evidence_fingerprint"], "")
            self.assertEqual(out["archive_record"]["evidence_fingerprint"], "")
            self.assertNotIn("calibration_evidence", out["archive_record"])
            self.assertEqual(out["pool_status"], "OK")


if __name__ == "__main__":
    unittest.main()
