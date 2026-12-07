"""Light-pollution calibration evidence, nightly shrinkage fusion, and Bortle confidence-band gate."""

from __future__ import annotations

from stargaze_camp_rank.light_audit.contracts import (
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
    student_t_quantile,
)
from stargaze_camp_rank.light_audit.service import LightAuditService

__all__ = [
    "CalibrationSample",
    "CalibrationSampleRecord",
    "FeatureCalibrationEvidence",
    "LightAuditDecision",
    "LightAuditService",
    "LightCalibrationEvidence",
    "LightCalibrationFuser",
    "LightGateRejectedCamp",
    "DEFAULT_BORTLE_SQM_FLOORS",
    "student_t_quantile",
]
