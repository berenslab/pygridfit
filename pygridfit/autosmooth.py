"""pygridfit/autosmooth.py

Choose gridfit's smoothness parameter from the data by generalized
cross-validation, instead of requiring the caller to guess it.

The search is cheap because of the shape of the problem. gridfit's normal
equations are

    M(lambda) = A'A + lambda^2 * Areg'Areg

so the smoothness moves only the *values* of M, never its sparsity pattern.
One symbolic Cholesky analysis therefore serves every candidate, and each
candidate costs a numeric refactorization plus one solve -- roughly a third of
a from-scratch fit. The whole search lands at a handful of times the cost of a
single fixed-smoothness fit.

The GCV score is

    GCV(lambda) = n * RSS(lambda) / (n - gamma * tr(H))^2,   H = A M^-1 A'

with ``tr(H) = tr(M^-1 A'A)`` estimated by Hutchinson probes. The probe vectors
are drawn once and reused at every lambda, so the estimated score is a smooth
function of lambda and its minimiser is stable even though each individual
trace carries Monte-Carlo error.

``gamma`` inflates the effective degrees of freedom in the denominator. Plain
GCV (``gamma = 1``) undersmooths badly whenever the grid carries far more nodes
than the data has points, which is the normal situation for gridfit; the
default of 1.2 follows Kim & Gu and costs nothing.

How badly, measured on a real problem in that regime -- two retinal depth
surfaces, 191,844 nodes against 37,730 points, 5.1 nodes per datum:

* ``gamma = 1`` has no interior minimum at all. The score falls monotonically
  onto the bottom of the bracket, where the fit interpolates (edf 37,702 of
  37,730 points) and the answer is whatever ``bounds[0]`` happened to be. It is
  also not repeatable -- across probe seeds the returned value ranged over four
  orders of magnitude, because the flat score's argmin is decided by the
  Monte-Carlo error in the trace rather than by the data.
* ``gamma = 1.2`` is stable: the same value from every probe count and seed
  tried, and unmoved by which fifth of the columns was held out.

What it selects is a *scale*. Against held-out columns the choice at 1.2 was
the optimum for predicting a 25 um gap; predicting across 100-200 um wanted
roughly 2-5x more smoothing. So raise ``gamma`` when the surface has to carry
beyond its data -- the value that is best where the data is dense is not the
value that extrapolates best.
"""

import warnings
from typing import Any, Dict, Tuple

import numpy as np
import scipy.sparse
from hea.sparse import cho_factor

__all__ = ["select_smoothness", "GAMMA_DEFAULT"]

#: Kim & Gu's inflation of the effective degrees of freedom. Named rather than
#: repeated so `GridFit(smoothness="auto")` and a bare `select_smoothness` call
#: cannot drift apart.
GAMMA_DEFAULT = 1.2


def _lambda_scale(A: scipy.sparse.spmatrix, Areg: scipy.sparse.spmatrix) -> float:
    """gridfit's own ``lambda = smoothness * NA / NR`` normalisation factor."""
    NA = float(np.asarray(np.abs(A).sum(axis=0)).max())
    NR = float(np.asarray(np.abs(Areg).sum(axis=0)).max())
    if NR == 0.0 or NA == 0.0 or not np.isfinite(NR) or not np.isfinite(NA):
        return 0.0
    return NA / NR


def _linear_index(M: scipy.sparse.csc_matrix) -> np.ndarray:
    """``col * nrow + row`` for every stored entry, ascending."""
    cols = np.repeat(np.arange(M.shape[1], dtype=np.int64), np.diff(M.indptr))
    return M.indices.astype(np.int64) + M.shape[0] * cols


def _scatter(B: scipy.sparse.spmatrix, nnz: int, lin_pattern: np.ndarray) -> np.ndarray:
    """``B``'s values laid out on the shared pattern, zero in the slots it lacks."""
    B = B.tocsc()
    B.sort_indices()
    out = np.zeros(nnz, dtype=float)
    out[np.searchsorted(lin_pattern, _linear_index(B))] = B.data
    return out


class _Scorer:
    """Holds everything independent of lambda so each candidate is one refactorize."""

    def __init__(self, A, Areg, z, n_probe: int, seed: int, gamma: float):
        self.A = A.tocsr()
        self.z = np.asarray(z, dtype=float)
        self.n = self.A.shape[0]
        self.gamma = float(gamma)
        self.scale = _lambda_scale(A, Areg)

        AtA = (self.A.T @ self.A).tocsc()
        RtR = (Areg.T @ Areg).tocsc()
        self.AtA = AtA
        self.Atz = self.A.T @ self.z

        rng = np.random.default_rng(seed)
        p = self.A.shape[1]
        self.U = rng.integers(0, 2, size=(p, n_probe)).astype(float) * 2.0 - 1.0
        self.AtAU = AtA @ self.U

        # Both operands on one shared pattern, so stepping lambda is a vector op
        # on .data rather than a fresh sparse add. scipy prunes explicit zeros,
        # so the union has to come from |AtA| + |RtR|, where nothing can cancel.
        pattern = (abs(AtA) + abs(RtR)).tocsc()
        pattern.sort_indices()
        lin = _linear_index(pattern)
        self.M = pattern.copy()
        self.AtA_d = _scatter(AtA, pattern.nnz, lin)
        self.RtR_d = _scatter(RtR, pattern.nnz, lin)

        self.factor = cho_factor(self.M)
        self.n_factorizations = 0

    def score(self, smoothness: float) -> Tuple[float, np.ndarray, float]:
        """GCV score, coefficients and effective degrees of freedom at one smoothness."""
        lam = smoothness * self.scale
        self.M.data = self.AtA_d + (lam * lam) * self.RtR_d
        self.factor.factorize(self.M)
        self.n_factorizations += 1

        # beta and every trace probe ride in one multi-column solve
        sol = self.factor.solve(np.column_stack([self.Atz, self.AtAU]))
        beta = sol[:, 0]
        edf = float(np.mean(np.sum(self.U * sol[:, 1:], axis=0)))

        resid = self.z - self.A @ beta
        rss = float(resid @ resid)
        denom = self.n - self.gamma * edf
        if denom <= 0.0:
            return np.inf, beta, edf
        return self.n * rss / (denom * denom), beta, edf


def select_smoothness(
    A: scipy.sparse.spmatrix,
    Areg: scipy.sparse.spmatrix,
    z: np.ndarray,
    bounds: Tuple[float, float] = (1e-4, 1e4),
    tol: float = 0.2,
    gamma: float = GAMMA_DEFAULT,
    n_probe: int = 8,
    seed: int = 0,
) -> Tuple[float, Dict[str, Any]]:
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
        Bracket width to stop at, in log10 units. The GCV curve is flat near its
        minimum, so the default of 0.2 costs nothing in accuracy.
    gamma : float, optional
        Inflation of the effective degrees of freedom in the GCV denominator,
        which is in effect the length scale the fit is asked to predict over.
        Default 1.2. Values at or below 1.0 risk severe undersmoothing; raise it
        when the surface has to reach well past its data. See the module
        docstring for what each end of that range was measured to do.
    n_probe : int, optional
        Hutchinson probe vectors for the trace estimate. Default 8.
    seed : int, optional
        Seed for the probe vectors. Default 0.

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
        When the search reaches an end of `bounds`. The GCV score was still
        falling there, so the returned value is the edge of the bracket rather
        than a minimum: it would move if the bracket did. A run of `gamma` at or
        below 1.0 in a nodes >> data problem is the usual cause.
    """
    lo, hi = bounds
    if not (0 < lo < hi):
        raise ValueError(f"bounds must satisfy 0 < lo < hi, got {bounds}")

    scorer = _Scorer(A, Areg, z, n_probe=n_probe, seed=seed, gamma=gamma)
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
    # started means every comparison pushed that way -- the score was monotone
    # across the whole bracket and there is no minimum in it. Reporting that
    # matters because the returned number looks like a selection either way,
    # and this one is really just `bounds`.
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
                f". gamma={gamma:g} is too small for this problem -- with "
                f"{A.shape[1]:,} nodes to {scorer.n:,} points, plain GCV runs "
                f"to the interpolating fit; try a larger gamma"
                if at_bound == "lower" and gamma <= 1.0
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
