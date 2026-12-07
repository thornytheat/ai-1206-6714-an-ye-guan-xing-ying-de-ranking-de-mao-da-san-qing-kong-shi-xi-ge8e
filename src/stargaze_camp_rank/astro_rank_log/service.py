"""Public service facade for config-hash-bound slate archiving and JSON export."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from stargaze_camp_rank.astro_rank_log.contracts import (
    ArchivedSlateRecord,
    ArchiveQueryResponse,
    CampDecisionRecord,
)
from stargaze_camp_rank.astro_rank_log.slate_archive import (
    fetch_run_by_id,
    fetch_slate_runs,
    persist_slate_run,
)
from stargaze_camp_rank.core import DarkSkyWalStore
from stargaze_camp_rank.darksky_cfg_hub import DarkSkyPolicySnapshot
from stargaze_camp_rank.moonset_rerank import MoonsetRerankResult


class AstroRankLogService:
    """Audit archive service with config-hash cache invalidation and atomic export."""

    def __init__(self, store: DarkSkyWalStore) -> None:
        self.store = store
        self._lock = threading.RLock()
        self._query_cache: dict[tuple[str, int, str], ArchiveQueryResponse] = {}
        self._active_hash: str = ""
        store.invalidation_registry.register("astro_rank_log", self.invalidate_cache)

    def invalidate_cache(self, new_hash: str, new_version: int, reason: str) -> int:
        with self._lock:
            evicted = len(self._query_cache)
            self._query_cache.clear()
            self._active_hash = new_hash
            return evicted

    def cache_size(self) -> int:
        with self._lock:
            return len(self._query_cache)

    def archive_rerank_outcome(
        self,
        expedition_id: str,
        policy: DarkSkyPolicySnapshot,
        rerank_result: MoonsetRerankResult,
        quarantined_items: list[dict[str, Any]],
        ood_items: list[dict[str, Any]],
        diversity_metrics: dict[str, Any],
        export_path: str | Path | None = None,
        light_gate_items: list[dict[str, Any]] | None = None,
        calibration_evidence: dict[str, Any] | None = None,
    ) -> ArchivedSlateRecord:
        """Archive complete ranking slate, excluded candidates, and policy metadata.

        The calibration credential actually consumed by the fine-ranker is
        embedded in the same atomic row as the slate, so the archive always
        carries the same evidence the ranking was produced with.
        """
        light_gate_items = light_gate_items or []
        final_slate = [entry.to_dict() for entry in rerank_result.final_slate]
        blocked_items = [item.to_dict() for item in rerank_result.window_blocked]
        excluded = (
            list(quarantined_items)
            + list(ood_items)
            + list(light_gate_items)
            + blocked_items
        )

        decisions: list[CampDecisionRecord] = []
        for entry in rerank_result.final_slate:
            decisions.append(
                CampDecisionRecord(
                    camp_id=entry.camp_id,
                    terrain=entry.terrain,
                    bortle_class=entry.bortle_class,
                    disposition="RANKED",
                    reason_code=entry.placement_mode,
                    final_score=entry.final_score,
                    clear_overlap_minutes=entry.clear_overlap_minutes,
                )
            )
        for q_item in quarantined_items:
            decisions.append(
                CampDecisionRecord(
                    camp_id=str(q_item.get("camp_id", "unknown")),
                    terrain=str(q_item.get("terrain", "unknown")),
                    bortle_class=int(q_item.get("bortle_class", 9)),
                    disposition="QUARANTINED",
                    reason_code=str(q_item.get("reason_code", "QUARANTINED")),
                    final_score=0.0,
                    clear_overlap_minutes=0.0,
                )
            )
        for ood_item in ood_items:
            decisions.append(
                CampDecisionRecord(
                    camp_id=str(ood_item.get("camp_id", "unknown")),
                    terrain=str(ood_item.get("terrain", "unknown")),
                    bortle_class=int(ood_item.get("bortle_class", 9)),
                    disposition="OOD_REJECTED",
                    reason_code=str(ood_item.get("reason_code", "OOD_REJECTED")),
                    final_score=0.0,
                    clear_overlap_minutes=0.0,
                )
            )
        for lg_item in light_gate_items:
            decisions.append(
                CampDecisionRecord(
                    camp_id=str(lg_item.get("camp_id", "unknown")),
                    terrain=str(lg_item.get("terrain", "unknown")),
                    bortle_class=int(lg_item.get("bortle_class", 9)),
                    disposition="LIGHT_BAND_REJECTED",
                    reason_code=str(lg_item.get("reason_code", "LIGHT_BAND_EXCEEDS_BORTLE_LIMIT")),
                    final_score=0.0,
                    clear_overlap_minutes=0.0,
                )
            )
        for blk_item in rerank_result.window_blocked:
            decisions.append(
                CampDecisionRecord(
                    camp_id=blk_item.camp_id,
                    terrain=blk_item.terrain,
                    bortle_class=blk_item.bortle_class,
                    disposition="WINDOW_BLOCKED",
                    reason_code=blk_item.reason_code,
                    final_score=0.0,
                    clear_overlap_minutes=blk_item.overlap_minutes,
                )
            )

        metrics = {
            "final_count": len(rerank_result.final_slate),
            "quarantined_count": len(quarantined_items),
            "ood_rejected_count": len(ood_items),
            "light_band_rejected_count": len(light_gate_items),
            "window_blocked_count": len(rerank_result.window_blocked),
            "mean_final_score": round(rerank_result.mean_final_score, 9),
            "mean_overlap_minutes": round(rerank_result.mean_overlap_minutes, 3),
            "diversity": diversity_metrics,
        }
        record = persist_slate_run(
            store=self.store,
            expedition_id=expedition_id,
            config_hash=policy.config_hash,
            policy_version=policy.version,
            pool_status=rerank_result.pool_status,
            final_slate=final_slate,
            excluded=excluded,
            metrics=metrics,
            decisions=decisions,
            export_path=export_path,
            calibration_evidence=calibration_evidence,
        )
        with self._lock:
            self._query_cache.clear()
        return record

    def query_logs(
        self,
        policy: DarkSkyPolicySnapshot,
        limit: int = 20,
        expedition_id: str | None = None,
    ) -> ArchiveQueryResponse:
        """Query archived ranking runs with config-hash-bound caching."""
        exp_key = expedition_id or "*"
        cache_key = (policy.config_hash, int(limit), exp_key)
        with self._lock:
            if self._active_hash and self._active_hash != policy.config_hash:
                self._query_cache.clear()
            self._active_hash = policy.config_hash
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                return ArchiveQueryResponse(
                    active_config_hash=cached.active_config_hash,
                    active_policy_version=cached.active_policy_version,
                    cache_hit=True,
                    total_returned=cached.total_returned,
                    records=cached.records,
                )

        records = fetch_slate_runs(
            store=self.store,
            active_config_hash=policy.config_hash,
            limit=limit,
            expedition_id=expedition_id,
        )
        response = ArchiveQueryResponse(
            active_config_hash=policy.config_hash,
            active_policy_version=policy.version,
            cache_hit=False,
            total_returned=len(records),
            records=tuple(records),
        )
        with self._lock:
            self._query_cache[cache_key] = response
        return response

    def replay_run(self, run_id: str, active_policy: DarkSkyPolicySnapshot) -> dict[str, Any]:
        """Return the immutable archived ranking and its calibration credential by run_id.

        Replay reads the snapshot persisted at ranking time; it never reruns the
        pipeline. After a policy rollback or calibration-sample withdrawal the
        caller therefore gets back exactly the ranking and evidence in force
        when the original slate was produced.
        """
        record = fetch_run_by_id(self.store, run_id)
        return {
            "replay": True,
            "run_id": record.run_id,
            "expedition_id": record.expedition_id,
            "archived_policy_version": record.policy_version,
            "archived_config_hash": record.config_hash,
            "active_policy_version": active_policy.version,
            "active_config_hash": active_policy.config_hash,
            "matches_active_policy": record.config_hash == active_policy.config_hash,
            "pool_status": record.pool_status,
            "evidence_fingerprint": record.evidence_fingerprint,
            "calibration_evidence": record.calibration_evidence,
            "final_slate": record.final_slate,
            "excluded": record.excluded,
            "metrics": record.metrics,
            "created_at_utc": record.created_at_utc,
        }
