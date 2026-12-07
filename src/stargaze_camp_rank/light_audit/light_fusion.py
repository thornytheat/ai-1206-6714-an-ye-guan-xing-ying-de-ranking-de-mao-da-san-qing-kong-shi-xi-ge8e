"""Shrinkage fusion of global policy priors and same-night calibration samples.

The fuser adjudicates the *scope* of two evidence sources:

* ``global_prior_only`` — when fewer than ``min_nightly_samples`` active
  same-night readings exist for a feature, the policy calibration prior
  governs the frozen normalization statistics unchanged.
* ``shrinkage_blend`` — once enough independent same-night readings exist,
  the prior mean/variance and the nightly Welford mean/variance are combined
  with a precision-style shrinkage weight, so late samples pull the estimate
  toward the actual night without letting any single candidate cohort
  dominate (calibration samples live in their own ledger, never in the
  candidate batch).

Only the sky-quality feature ``sqm_mag`` carries a confidence band used by
the light-pollution Bortle gate. The band critical value is a Student-t
quantile computed with the regularized incomplete beta function implemented
from the standard library (no third-party numeric dependency).
"""

from __future__ import annotations

import math
from typing import Sequence

from stargaze_camp_rank.core import DarkSkyDomainError
from stargaze_camp_rank.light_audit.contracts import (
    EVIDENCE_SOURCE_GLOBAL_PRIOR,
    EVIDENCE_SOURCE_SHRINKAGE_BLEND,
    CalibrationSample,
    FeatureCalibrationEvidence,
)

# Conventional Bortle-class sky-quality (mag/arcsec^2) lower bounds.
# A sky darker than the floor (higher SQM) is consistent with the class;
# a confidence band whose lower edge dips below the floor is not.
DEFAULT_BORTLE_SQM_FLOORS: dict[int, float] = {
    1: 21.75,
    2: 21.55,
    3: 21.25,
    4: 20.75,
    5: 20.00,
    6: 19.00,
    7: 18.50,
    8: 18.00,
    9: 17.00,
}


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz-style continued fraction for the incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 401):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def betainc_regularized(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) via beta CFT, valid for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log1p(-x) * b - log_beta) / a
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x)
    # Symmetry relation for the upper tail.
    return 1.0 - (
        math.exp(math.log1p(-x) * b + math.log(x) * a - log_beta) / b
    ) * _beta_continued_fraction(b, a, 1.0 - x)


def student_t_cdf(t: float, degrees_of_freedom: float) -> float:
    """CDF of Student's t distribution built only on the regularized beta function."""
    if degrees_of_freedom <= 0.0:
        raise DarkSkyDomainError(
            code="ERR_INVALID_T_DOF",
            message=f"Student-t degrees of freedom must be positive, got {degrees_of_freedom}",
            http_status=400,
        )
    nu = degrees_of_freedom
    x = nu / (nu + t * t)
    tail = 0.5 * betainc_regularized(nu / 2.0, 0.5, x)
    return 1.0 - tail if t > 0.0 else tail


def student_t_quantile(p: float, degrees_of_freedom: float) -> float:
    """Two-sided bisection inverse of :func:`student_t_cdf` (positive quantile for p > 0.5)."""
    if not (0.0 < p < 1.0):
        raise DarkSkyDomainError(
            code="ERR_INVALID_CONFIDENCE_LEVEL",
            message=f"Probability must lie strictly inside (0, 1), got {p}",
            http_status=400,
        )
    if degrees_of_freedom <= 0.0:
        raise DarkSkyDomainError(
            code="ERR_INVALID_T_DOF",
            message=f"Student-t degrees of freedom must be positive, got {degrees_of_freedom}",
            http_status=400,
        )
    lo, hi = 0.0, 1.0
    # Expand the upper bracket until the target CDF is enclosed.
    while student_t_cdf(hi, degrees_of_freedom) < p:
        lo, hi = hi, hi * 2.0
        if hi > 1e6:
            raise DarkSkyDomainError(
                code="ERR_T_QUANTILE_NO_BRACKET",
                message="Student-t quantile search failed to bracket the target probability",
                http_status=500,
            )
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, degrees_of_freedom) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    return 0.5 * (lo + hi)


def _nightly_welford(values: Sequence[float]) -> tuple[float, float]:
    """Return single-pass Welford (mean, population variance) for same-night readings."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for value in values:
        count += 1
        delta = value - mean
        mean += delta / count
        delta2 = value - mean
        m2 += delta * delta2
    if count == 0:
        return 0.0, 0.0
    return mean, max(0.0, m2 / count)


class LightCalibrationFuser:
    """Stateless shrinkage fusion producing per-feature reviewable evidence."""

    def __init__(
        self,
        min_nightly_samples: int,
        prior_effective_count: float,
        confidence_level: float,
        welford_eps: float = 1e-8,
    ) -> None:
        if min_nightly_samples < 1:
            raise DarkSkyDomainError(
                code="ERR_INVALID_LIGHT_AUDIT_CONFIG",
                message=f"min_nightly_samples must be >= 1, got {min_nightly_samples}",
                http_status=400,
            )
        if prior_effective_count <= 0.0:
            raise DarkSkyDomainError(
                code="ERR_INVALID_LIGHT_AUDIT_CONFIG",
                message=f"prior_effective_count must be positive, got {prior_effective_count}",
                http_status=400,
            )
        if not (0.0 < confidence_level < 1.0):
            raise DarkSkyDomainError(
                code="ERR_INVALID_LIGHT_AUDIT_CONFIG",
                message=f"confidence_level must lie inside (0, 1), got {confidence_level}",
                http_status=400,
            )
        if welford_eps <= 0.0:
            raise DarkSkyDomainError(
                code="ERR_INVALID_LIGHT_AUDIT_CONFIG",
                message=f"welford_eps must be positive, got {welford_eps}",
                http_status=400,
            )
        self.min_nightly_samples = int(min_nightly_samples)
        self.prior_effective_count = float(prior_effective_count)
        self.confidence_level = float(confidence_level)
        self.welford_eps = float(welford_eps)

    def fuse_feature(
        self,
        feature_name: str,
        prior_mean: float,
        prior_std: float,
        nightly_samples: Sequence[CalibrationSample],
    ) -> FeatureCalibrationEvidence:
        """Fuse one feature's prior with its active same-night samples and record full provenance."""
        values = [float(s.value) for s in nightly_samples]
        active_ids = tuple(s.sample_id for s in nightly_samples)
        n = len(values)
        prior_var = max(0.0, float(prior_std) * float(prior_std))

        if n < self.min_nightly_samples:
            # Global prior governs alone: no same-night evidence is strong enough yet.
            # The prior supplies frozen normalization statistics but does NOT emit an
            # enforcement confidence band — without same-night readings there is no
            # light-pollution credential to reject a camp on, so the band gate vacates.
            std_safe = math.sqrt(prior_var + self.welford_eps)
            return FeatureCalibrationEvidence(
                feature_name=feature_name,
                evidence_source=EVIDENCE_SOURCE_GLOBAL_PRIOR,
                prior_mean=float(prior_mean),
                prior_std=float(prior_std),
                prior_effective_count=self.prior_effective_count,
                nightly_sample_count=n,
                nightly_mean=0.0,
                nightly_variance=0.0,
                shrinkage_weight_prior=1.0,
                fused_mean=float(prior_mean),
                fused_variance=prior_var,
                fused_std_safe=std_safe,
                active_sample_ids=active_ids,
                confidence_level=self.confidence_level,
                band_enforceable=False,
                band_half_width=0.0,
                band_lower=float(prior_mean),
                band_upper=float(prior_mean),
                band_degrees_of_freedom=0.0,
            )

        nightly_mean, nightly_var = _nightly_welford(values)
        kappa = self.prior_effective_count
        total_weight = kappa + n
        w_prior = kappa / total_weight
        w_night = n / total_weight
        fused_mean = w_prior * float(prior_mean) + w_night * nightly_mean
        # Law of total variance: within-component spread plus between-component disagreement.
        within = w_prior * prior_var + w_night * nightly_var
        between = w_prior * w_night * (float(prior_mean) - nightly_mean) ** 2
        fused_var = max(0.0, within + between)
        fused_std_safe = math.sqrt(fused_var + self.welford_eps)

        # Pooled effective degrees of freedom for the shrinkage posterior band.
        dof = kappa + n - 1.0
        band_half = 0.0
        band_lower = fused_mean
        band_upper = fused_mean
        enforceable = False
        if feature_name == "sqm_mag":
            enforceable = True
            critical = student_t_quantile(0.5 + self.confidence_level / 2.0, dof)
            band_half = critical * fused_std_safe
            band_lower = fused_mean - band_half
            band_upper = fused_mean + band_half

        return FeatureCalibrationEvidence(
            feature_name=feature_name,
            evidence_source=EVIDENCE_SOURCE_SHRINKAGE_BLEND,
            prior_mean=float(prior_mean),
            prior_std=float(prior_std),
            prior_effective_count=kappa,
            nightly_sample_count=n,
            nightly_mean=nightly_mean,
            nightly_variance=nightly_var,
            shrinkage_weight_prior=w_prior,
            fused_mean=fused_mean,
            fused_variance=fused_var,
            fused_std_safe=fused_std_safe,
            active_sample_ids=active_ids,
            confidence_level=self.confidence_level,
            band_enforceable=enforceable,
            band_half_width=band_half,
            band_lower=band_lower,
            band_upper=band_upper,
            band_degrees_of_freedom=dof,
        )

    def apply_bortle_band_gate(
        self,
        sqm_evidence: FeatureCalibrationEvidence,
        bortle_class: int,
        observed_sqm: float,
        bortle_sqm_floors: dict[int, float],
    ) -> tuple[bool, float]:
        """Return (passes_gate, bortle_sqm_floor).

        When the credential is not enforceable (global prior alone, i.e. not
        enough same-night readings to form a shrinkage band) every camp passes:
        the prior is used for normalization but cannot adjudicate light
        pollution. Once a same-night shrinkage band exists, the camp passes
        only when the lower band edge stays at or above the Bortle-class light
        ceiling, so the whole uncertainty interval is consistent with a sky
        dark enough for the claimed class.
        """
        floor = bortle_sqm_floors.get(int(bortle_class))
        if floor is None:
            raise DarkSkyDomainError(
                code="ERR_MISSING_BORTLE_SQM_FLOOR",
                message=f"No SQM floor configured for Bortle class {bortle_class}",
                http_status=400,
                details={"bortle_class": bortle_class},
            )
        if not sqm_evidence.band_enforceable:
            return True, float(floor)
        passes = sqm_evidence.band_lower >= floor
        return passes, float(floor)
