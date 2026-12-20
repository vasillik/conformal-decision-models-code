"""Fit-only error strata, held-out selective tests, and paired cost comparisons.

Formal binomial interpretations require fresh iid audit draws and fixed policies.
The archived benchmark replay is exploratory. One sample per query does not
remove dependence between requests from the same author.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy
from scipy.stats import beta, binom

from cdm.conformal.calibrate import conformal_quantile


@dataclass(frozen=True)
class ErrorModel:
    center: np.ndarray
    scale: np.ndarray
    intercept: float
    coef: np.ndarray

    @classmethod
    def train(cls, x, wrong):
        """Ridge logistic loss, unit penalty in standardized coordinates."""
        if x.ndim != 2 or not len(x) or wrong.shape != (len(x),):
            raise ValueError("Incompatible training arrays")
        if not np.isfinite(x).all() or not np.isin(wrong, [0, 1]).all():
            raise ValueError("Invalid features or targets")
        mean, sd = x.mean(axis=0), x.std(axis=0)
        scale = np.where(sd < 1e-10, 1.0, sd)
        z = (x - mean) / scale
        initial = np.zeros(x.shape[1] + 1)
        initial[0] = np.log((wrong.sum() + 0.5) / (len(x) - wrong.sum() + 0.5))
        if wrong.min() == wrong.max():
            return cls(mean, scale, float(initial[0]), initial[1:])

        def loss(w):
            a = z @ w[1:] + w[0]
            r = expit(a) - wrong
            return float(np.logaddexp(0.0, a).sum() - a @ wrong + 0.5 * w[1:] @ w[1:]), np.r_[
                r.sum(), z.T @ r + w[1:]
            ]

        res = minimize(
            loss, initial, jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 500}
        )
        if not res.success or not np.isfinite(res.x).all():
            raise RuntimeError(f"Unable to fit risk score: {res.message}")
        return cls(mean, scale, float(res.x[0]), res.x[1:])

    def predict(self, x):
        return expit((x - self.center) / self.scale @ self.coef + self.intercept)


def error_features(probs, k, retrieval_top, bge):
    """No ID or gold-derived covariate. K is inferred from the offered list."""
    if len(probs) != len(k) or retrieval_top.shape != (len(k), 2) or np.any(k < 2):
        raise ValueError("Invalid ranking inputs")
    runner, winner = np.sort(probs, axis=1)[:, -2:].T
    entropy = -xlogy(probs, probs).sum(axis=1) / np.log(k)
    conf = np.column_stack(
        [np.log1p(-np.minimum(winner, 1 - 1e-12)), winner - runner, entropy, np.log(k)]
    )
    gap = retrieval_top[:, 0] - retrieval_top[:, 1]
    if np.any(gap < 0):
        raise ValueError("Unsorted retrieval scores")
    full = np.column_stack(
        [conf, bge, retrieval_top[:, 0], gap, bge * gap, bge * retrieval_top[:, 0]]
    )
    return conf, full


def strata(risk, k, fit):
    """The median split is fitted separately within each observed K."""
    level = np.zeros(len(k), dtype=int)
    for size in np.unique(k):
        ref = risk[fit[k[fit] == size]]
        if not len(ref):
            raise ValueError(f"No fit examples for K={size}")
        take = k == size
        level[take] = 2 * size + (risk[take] > np.median(ref)).astype(int)
    return level


def thresholds(gold, groups, cal, test, alpha=0.1):
    """Missing gold is encoded as inf and never enters a calibration order statistic."""
    found = cal[np.isfinite(gold[cal])]
    q = {
        int(g): float(conformal_quantile(gold[found[groups[found] == g]], alpha))
        for g in np.unique(groups[test])
    }
    cut = np.full(len(test), np.inf)
    for g, v in q.items():
        cut[groups[test] == g] = v
    return cut, q


def error_test(wrong, accepted, target):
    """Exact lower tail for the null that accepted risk is at least target."""
    n = int(accepted.sum())
    e = int((wrong & accepted).sum())
    return n, e, float(binom.cdf(e, n, target)) if n else 1.0


def gate_grid(score, eligible, fit, audit, wrong, target, delta):
    """Choose using audit evidence only. Ties are accepted as a block."""
    cut = np.r_[np.quantile(score[fit], np.arange(1, 10) / 10, method="higher"), np.inf]
    trials = []
    for i, t in enumerate(cut):
        ok = (score[audit] <= t) & eligible[audit]
        n, e, p = error_test(wrong[audit], ok, target)
        trials.append(
            dict(
                decile=i + 1,
                cutoff=float(t) if np.isfinite(t) else None,
                accepted=n,
                errors=e,
                p_value=p,
                passed=p <= delta,
            )
        )
    passed = [r for r in trials if r["passed"]]
    if not passed:
        return np.zeros(len(score), dtype=bool), 0, trials
    chosen = max(passed, key=lambda r: (r["accepted"], r["decile"]))["decile"]
    return (score <= cut[chosen - 1]) & eligible, chosen, trials


def switch_bounds(changed, harmful, added, delta):
    """Allocate delta/2 to harmful switches and delta/2 to direction of switch."""
    if not 0 <= harmful <= changed or not 0 <= added <= changed or not 0 < delta < 1:
        raise ValueError("Invalid change counts or error budget")
    b = 1.0 if harmful == changed else float(beta.isf(delta / 2, harmful + 1, changed - harmful))
    lo = 0.0 if added == 0 else float(beta.ppf(delta / 4, added, changed - added + 1))
    hi = 1.0 if added == changed else float(beta.isf(delta / 4, added + 1, changed - added))
    return b, lo, hi


def switch_cost(harmful, added, c):
    """Signed cost difference per changed decision, new minus old."""
    return harmful - 0.5 + (0.5 - c) * (2 * added - 1)


def paired_cost(old, new, wrong, delta, prices=(0.1, 0.5)):
    """Both rules use the same winner. Only changes require an error label."""
    if not (old.shape == new.shape == wrong.shape and old.ndim == 1):
        raise ValueError("Unpaired policies")
    if any(x.dtype != np.bool_ for x in (old, new, wrong)):
        raise ValueError("Expected boolean policies")
    added = new & ~old
    removed = old & ~new
    m = int((added | removed).sum())
    h = int((added & wrong).sum() + (removed & ~wrong).sum())
    a = int(added.sum())
    b, lo, hi = switch_bounds(m, h, a, delta)
    upper = [switch_cost(b, hi if c <= 0.5 else lo, c) for c in prices]
    return dict(
        n=len(old),
        changed=m,
        harmful=h,
        added=a,
        removed=m - a,
        added_errors=int((added & wrong).sum()),
        removed_errors=int((removed & wrong).sum()),
        harm_upper=b,
        added_lower=lo,
        added_upper=hi,
        upper_left=upper[0],
        upper_right=upper[1],
        passes=bool(m and max(upper) <= 0),
    )
