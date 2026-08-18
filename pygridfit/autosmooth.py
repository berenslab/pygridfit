"""pygridfit/autosmooth.py

Choose gridfit's smoothness parameter from the data by generalized
cross-validation, instead of requiring the caller to guess it.

gridfit's normal equations are

    M(lambda) = A'A + lambda^2 * Areg'Areg

so the smoothness moves only the values of M, never its sparsity pattern. One
symbolic Cholesky analysis serves every candidate, and each candidate costs a
numeric refactorization plus one solve.

The GCV score is

    GCV(lambda) = n * RSS(lambda) / (n - gamma * tr(H))^2,   H = A M^-1 A'

with ``tr(H) = tr(M^-1 A'A)`` estimated by Hutchinson probes. The probe vectors
are drawn once and reused at every lambda, so the estimated score is a smooth
function of lambda. ``exact_edf`` replaces the probes with a selected inverse
of M, which is exact and costs orders of magnitude more per candidate.

``gamma`` inflates the effective degrees of freedom in the denominator; the
default of 1.2 follows Kim & Gu. Where the fit interpolates, ``tr(H)``
approaches ``n`` and the denominator at ``gamma = 1`` approaches zero. Under
the probes the score there is set by their error rather than by the data. An
exact trace removes that error but not the cancellation: ``n - edf`` is a
difference of nearly equal doubles, and wherever it falls below roughly
``sqrt(eps) * n`` the computed denominator carries no digits and the score is
meaningless whatever the trace. Larger ``gamma`` holds the denominator away from
zero and smooths more, which is the only mitigation that does not depend on the
system.
"""

import warnings
from typing import Any

import numpy as np
import scipy.sparse
from hea.sparse import PatternPlan, cho_factor

__all__ = ["GAMMA_DEFAULT", "select_smoothness"]

#: Kim & Gu's inflation of the effective degrees of freedom, shared by
#: `GridFit(smoothness="auto")` and `select_smoothness`.
GAMMA_DEFAULT = 1.2


def _lambda_scale(A: scipy.sparse.spmatrix, Areg: scipy.sparse.spmatrix) -> float:
    """gridfit's own ``lambda = smoothness * NA / NR`` normalisation factor."""
    NA = float(np.asarray(np.abs(A).sum(axis=0)).max())
    NR = float(np.asarray(np.abs(Areg).sum(axis=0)).max())
    if NR == 0.0 or NA == 0.0 or not np.isfinite(NR) or not np.isfinite(NA):
        return 0.0
    return NA / NR


class _Scorer:
    """Holds everything independent of lambda so each candidate is one refactorize."""

    def __init__(
        self,
        A,
        Areg,
        z,
        n_probe: int,
        seed: int,
        gamma: float,
        exact_edf: bool = False,
    ):
        self.A = A.tocsr()
        self.z = np.asarray(z, dtype=float)
        self.n = self.A.shape[0]
        self.gamma = float(gamma)
        self.exact_edf = bool(exact_edf)
        self.scale = _lambda_scale(A, Areg)

        AtA = (self.A.T @ self.A).tocsc()
        RtR = (Areg.T @ Areg).tocsc()
        self.AtA = AtA
        self.Atz = self.A.T @ self.z

        if self.exact_edf:
            self.U = None
            self.AtAU = None
        else:
            rng = np.random.default_rng(seed)
            p = self.A.shape[1]
            self.U = rng.integers(0, 2, size=(p, n_probe)).astype(float) * 2.0 - 1.0
            self.AtAU = AtA @ self.U

        # Both operands on one shared pattern, so stepping lambda writes .data
        # instead of rebuilding M. The pattern must come from PatternPlan and
        # not from AtA + RtR, which prunes entries that cancel. M is
        # materialized at lambda = 1 rather than at zeros because cho_factor
        # requires a positive definite input.
        plan = PatternPlan.union(AtA, RtR)
        self.AtA_d = plan.scatter(AtA)
        self.RtR_d = plan.scatter(RtR)
        self.M = plan.materialize(self.AtA_d + self.RtR_d)

        self.factor = cho_factor(self.M)
        self.n_factorizations = 0

    def score(self, smoothness: float) -> tuple[float, np.ndarray, float]:
        """GCV score, coefficients and effective degrees of freedom at one smoothness."""
        lam = smoothness * self.scale
        self.M.data = self.AtA_d + (lam * lam) * self.RtR_d
        self.factor.factorize(self.M)
        self.n_factorizations += 1

        if self.exact_edf:
            # tr(M^-1 A'A) reads M^-1 only where A'A has entries, and A'A is a
            # summand of M, so the selected inverse covers all of them.
            beta = self.factor.solve(self.Atz)
            edf = float(self.factor.selected_inverse().multiply(self.AtA).sum())
            # An exact trace has no spread, so the guard below reduces to
            # rejecting a non-positive denominator.
            se = 0.0
        else:
            # beta and every trace probe ride in one multi-column solve
            sol = self.factor.solve(np.column_stack([self.Atz, self.AtAU]))
            beta = sol[:, 0]
            traces = np.sum(self.U * sol[:, 1:], axis=0)
            edf = float(np.mean(traces))
            # Standard error of the trace estimate. One probe carries no spread,
            # so the guard below falls back to rejecting a non-positive
            # denominator.
            se = (
                float(np.std(traces, ddof=1) / np.sqrt(traces.size))
                if traces.size > 1
                else 0.0
            )

        resid = self.z - self.A @ beta
        rss = float(resid @ resid)
        denom = self.n - self.gamma * edf
        # Where the fit interpolates, edf approaches n and the denominator is a
        # difference of nearly equal numbers. Within the probe standard error it
        # carries no signal, so the score is not set by the data.
        if denom <= self.gamma * se:
            return np.inf, beta, edf
        return self.n * rss / (denom * denom), beta, edf


def select_smoothness(
    A: scipy.sparse.spmatrix,
    Areg: scipy.sparse.spmatrix,
    z: np.ndarray,
    bounds: tuple[float, float] = (1e-4, 1e4),
    tol: float = 0.2,
    gamma: float = GAMMA_DEFAULT,
    n_probe: int = 8,
    seed: int = 0,
    exact_edf: bool = False,
) -> tuple[float, dict[str, Any]]:
    """Find the GCV-optimal smoothness by golden-section search in log10 space.

    Parameters
    ----------
    A : scipy.sparse.spmatrix
        Interpolation matrix, shape (nData, nGrid).
    Areg : scipy.sparse.spmatrix
        Regularizer matrix, built at any scalar smoothness -- only its
        anisotropy ratio depends on that argument, not its magnitude.
    z : np.ndarray
        Observed data values, length nData.
    bounds : tuple of float, optional
        Smoothness search bracket. Default (1e-4, 1e4).
    tol : float, optional
        Bracket width to stop at, in log10 units. Default 0.2.
    gamma : float, optional
        Inflation of the effective degrees of freedom in the GCV denominator.
        Default 1.2. Larger values smooth more; values at or below 1.0 leave
        the denominator near zero where the fit interpolates. The criterion
        counts every residual as independent evidence, so spatially correlated
        residuals make it undersmooth and want a larger value.
    n_probe : int, optional
        Hutchinson probe vectors for the trace estimate. Default 8. Ignored
        when `exact_edf` is True.
    seed : int, optional
        Seed for the probe vectors. Default 0. Ignored when `exact_edf` is
        True.
    exact_edf : bool, optional
        Take the effective degrees of freedom from a selected inverse of M
        instead of from Hutchinson probes. Default False. The result no longer
        depends on `seed` or `n_probe`.

        It does not make `gamma` at or below 1.0 safe. The denominator
        `n - edf` still cancels, and wherever it falls below roughly
        `sqrt(eps) * n` the computed value carries no digits, so the score at
        that end is meaningless whatever the trace. Whether `bounds[0]` reaches
        that region is a property of the system rather than of the value: where
        there are many nodes per datum the fit interpolates at the low end, and
        the default `bounds[0]` can already be inside it. Golden-section never
        evaluates the endpoints, so a search can return an interior minimum
        while the bracket end scores lower than everything it looked at.

        Every candidate costs a full sweep over the Cholesky factor rather than
        one extra multi-column solve, which is orders of magnitude more work per
        candidate and grows with the node count.

    Returns
    -------
    smoothness : float
        The selected smoothness.
    info : dict
        ``gcv`` (score at the optimum), ``edf`` (effective degrees of freedom),
        ``iterations``, ``factorizations``, and ``at_bound`` -- ``None`` when the
        minimum is interior, otherwise ``"lower"`` or ``"upper"``.

    Warns
    -----
    UserWarning
        When the search reaches an end of `bounds`. The returned value is that
        edge rather than a minimum, and moves with the bracket.
    """
    lo, hi = bounds
    if not (0 < lo < hi):
        raise ValueError(f"bounds must satisfy 0 < lo < hi, got {bounds}")

    scorer = _Scorer(
        A, Areg, z, n_probe=n_probe, seed=seed, gamma=gamma, exact_edf=exact_edf
    )
    if scorer.scale == 0.0:
        # A degenerate regularizer means no smoothness has any effect.
        return 1.0, {
            "gcv": np.nan,
            "edf": np.nan,
            "iterations": 0,
            "factorizations": 0,
            "at_bound": None,
        }

    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = np.log10(lo), np.log10(hi)
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc = scorer.score(10.0**c)[0]
    fd = scorer.score(10.0**d)[0]

    iterations = 0
    while b - a > tol and iterations < 60:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = scorer.score(10.0**c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = scorer.score(10.0**d)[0]
        iterations += 1

    # `a` and `b` only ever move inward, so an endpoint still sitting where it
    # started means the score was monotone across the whole bracket and there
    # is no minimum in it.
    lo_log, hi_log = np.log10(lo), np.log10(hi)
    at_bound = None
    if hi_log - lo_log > tol:
        if a == lo_log:
            at_bound = "lower"
        elif b == hi_log:
            at_bound = "upper"

    smoothness = 10.0 ** ((a + b) / 2.0)
    gcv, _, edf = scorer.score(smoothness)

    if at_bound is not None:
        edge = lo if at_bound == "lower" else hi
        warnings.warn(
            f"GCV had no minimum inside bounds={bounds}: the score was still "
            f"falling at the {at_bound} end, so the returned smoothness "
            f"{smoothness:.3g} is that end of the bracket and not a selection "
            f"(it moves with the bracket). edf {edf:.0f} of {scorer.n} data "
            f"points"
            + (
                f". At gamma={gamma:g} the denominator approaches zero where "
                f"the fit interpolates, so the score there is set by probe "
                f"error; try a larger gamma, or exact_edf=True"
                if at_bound == "lower" and gamma <= 1.0 and not exact_edf
                else f". Widen bounds past {edge:g} if that is really wanted"
            ),
            UserWarning,
            stacklevel=2,
        )

    return smoothness, {
        "gcv": gcv,
        "edf": edf,
        "iterations": iterations,
        "factorizations": scorer.n_factorizations,
        "at_bound": at_bound,
    }
