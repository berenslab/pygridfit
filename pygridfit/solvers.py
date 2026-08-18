"""pygridfit/solvers.py"""

import warnings
from typing import Any

import numpy as np
import scipy.sparse
from hea.sparse import cho_factor, cho_solve, lsqr


def _combine(
    A: scipy.sparse.spmatrix,
    Areg: scipy.sparse.spmatrix,
    zvals: np.ndarray,
    smoothness: float | np.ndarray,
) -> tuple[scipy.sparse.spmatrix, np.ndarray]:
    """Stack A over a rescaled Areg into one least-squares system.

    The regularizer is weighted by ``lam = smoothness * NA / NR``, where NA and
    NR are the largest absolute column sums of A and Areg. A non-finite or zero
    NA or NR gives ``lam = 0``.

    Returns the stacked matrix and the right-hand side padded with zeros to
    match it.
    """
    if np.isscalar(smoothness):
        smoothparam = float(smoothness)
    else:
        arr = np.asarray(smoothness, dtype=float)
        smoothparam = np.sqrt(np.prod(arr))

    # convert from numpy.matrix to plain float scalars
    NA = float(np.asarray(np.abs(A).sum(axis=0)).max())
    NR = float(np.asarray(np.abs(Areg).sum(axis=0)).max())

    if NR == 0.0 or not np.isfinite(NR) or NA == 0.0 or not np.isfinite(NA):
        lam = 0.0
    else:
        lam = smoothparam * NA / NR

    A_combined = scipy.sparse.vstack([A, Areg * lam]).tocsr()
    rhs_combined = np.concatenate([zvals, np.zeros(Areg.shape[0])])
    return A_combined, rhs_combined


def solve_system(
    A: scipy.sparse.spmatrix,
    Areg: scipy.sparse.spmatrix,
    data: dict[str, Any],
    smoothness: float | np.ndarray = 1.0,
    solver: str = "normal",
    maxiter: int | None = None,
    tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Combine A and Areg with the chosen smoothing, then solve the system
    using either normal equations or LSQR for a least-squares solution.

    Parameters
    ----------
    A : scipy.sparse.spmatrix
        Data-fitting matrix of shape (nData, nGrid).
    Areg : scipy.sparse.spmatrix
        Regularizer matrix of shape (nReg, nGrid).
    data : dict
        Dictionary containing required fields:
          - 'z' (np.ndarray): Observed data values, length nData
          - 'xnodes' (np.ndarray): X-coordinates on the grid
          - 'ynodes' (np.ndarray): Y-coordinates on the grid
          - 'nx' (int): Number of grid points in X direction
          - 'ny' (int): Number of grid points in Y direction
    smoothness : float or np.ndarray, optional
          - Smoothing parameter. Default is 1.0.
    solver : {'normal', 'lsqr'}, optional
        Which solver to use. 'normal' solves normal equations (A^T A)x = A^T b;
        'lsqr' calls an iterative least-squares solver. lsqr stops on tests
        relative to estimates it builds as it runs, so a converged result can
        still differ from the 'normal' solution.
    maxiter : int, optional
        Maximum number of iterations for lsqr. If None, lsqr uses its default.
    tol : float, optional
        Tolerance for lsqr. If None, a default is derived from data range.

    Returns
    -------
    zgrid : np.ndarray
        The fitted surface, shape (ny, nx), in column-major order (Fortran-like)
        to match MATLAB indexing.
    xgrid : np.ndarray
        X-coordinates mesh, shape (ny, nx).
    ygrid : np.ndarray
        Y-coordinates mesh, shape (ny, nx).
    """
    zvals = data["z"]
    xnodes = data["xnodes"]
    ynodes = data["ynodes"]
    nx, ny = data["nx"], data["ny"]

    A_combined, rhs_combined = _combine(A, Areg, zvals, smoothness)

    if solver.lower() == "normal":
        # solve normal equations: (A^T A) x = A^T b.
        # A^T A is symmetric positive definite, so a sparse Cholesky applies and
        # is several times faster than a general LU (scipy's spsolve).
        lhs = A_combined.T @ A_combined
        rhs = A_combined.T @ rhs_combined
        zgrid_flat = cho_solve(lhs, rhs)

    elif solver == "lsqr":
        # Directly solve A_combined x = rhs_combined with lsqr
        # (least-squares solution to rectangular system)
        if tol is None:
            zrange = abs(zvals.max() - zvals.min()) if zvals.size else 1.0
            tol = zrange * 1e-13
        zgrid_flat, istop, itn = lsqr(
            A_combined, rhs_combined, atol=tol, btol=tol, iter_lim=maxiter
        )[:3]
        # istop 0-2 and 4-5 are convergence, 3 and 6 are conditioning limits,
        # and 7 is the iteration limit.
        if istop == 7:
            warnings.warn(
                f"lsqr hit its iteration limit at {itn} iterations without "
                f"reaching atol=btol={tol:g}; the result is not converged.",
                UserWarning,
                stacklevel=2,
            )
        elif istop in (3, 6):
            warnings.warn(
                f"lsqr stopped after {itn} iterations because the estimated "
                f"condition number exceeded its limit (istop={istop}).",
                UserWarning,
                stacklevel=2,
            )

    else:
        raise ValueError(f"Unknown solver '{solver}'. Choose from ['normal','lsqr'].")

    zgrid = zgrid_flat.reshape(ny, nx, order="F")  # To be consistent with MATLAB
    xgrid, ygrid = np.meshgrid(xnodes, ynodes, indexing="xy")

    return zgrid, xgrid, ygrid


def solve_system_se(
    A: scipy.sparse.spmatrix,
    Areg: scipy.sparse.spmatrix,
    data: dict[str, Any],
    smoothness: float | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Solve the normal equations and also return pointwise standard errors and
    the effective degrees of freedom.

    The standard error at each node is

        se = sigma * sqrt(diag(M^-1)),   M = A'A + lam^2 * Areg'Areg

    with ``sigma^2 = RSS / (n - edf)`` over the nData rows of A, and
    ``edf = tr(M^-1 A'A)``. Both come from one selected inverse of M -- the
    entries of ``M^-1`` on the pattern of ``L + L'`` -- so `edf` is exact
    rather than a stochastic estimate.

    That sweep is scalar where the numeric factorization is blocked and
    threaded, and its work is the factorization's flop count rather than its
    nonzero count. It costs orders of magnitude more than the solve it
    accompanies, and its share of the fit grows with the node count.

    These are the ridge-posterior standard errors of the penalized fit. They
    describe the surface where the data constrain it; on the thin-plate null
    space the regularizer leaves unpenalized they grow without bounding how far
    the surface travels, so off the data they flag extrapolation rather than
    limit it.

    Parameters
    ----------
    A, Areg, data, smoothness
        As `solve_system`. Only the normal-equation route is available here,
        since the standard errors come from its Cholesky factor.

    Returns
    -------
    zgrid : np.ndarray
        The fitted surface, shape (ny, nx), in column-major order.
    xgrid, ygrid : np.ndarray
        Coordinate meshes, shape (ny, nx).
    se_grid : np.ndarray
        Standard error of the fitted surface, same shape and order as `zgrid`.
        All-NaN when `n - edf` is not positive.
    edf : float
        Effective degrees of freedom, ``tr(M^-1 A'A)``.

    Warns
    -----
    UserWarning
        When ``n - edf`` is not positive. The fit then interpolates its data
        and has no residual degrees of freedom left to estimate sigma from, so
        no standard error is defined.
    """
    zvals = data["z"]
    xnodes = data["xnodes"]
    ynodes = data["ynodes"]
    nx, ny = data["nx"], data["ny"]

    A_combined, rhs_combined = _combine(A, Areg, zvals, smoothness)

    lhs = A_combined.T @ A_combined
    rhs = A_combined.T @ rhs_combined
    factor = cho_factor(lhs)
    zgrid_flat = factor.solve(rhs)

    # tr(M^-1 A'A) touches M^-1 only where A'A has entries, and A'A is a
    # summand of M, so the selected inverse covers every one of them.
    Minv = factor.selected_inverse()
    AtA = (A.T @ A).tocsc()
    edf = float(Minv.multiply(AtA).sum())

    resid = zvals - A @ zgrid_flat
    rss = float(resid @ resid)
    n = A.shape[0]
    denom = n - edf

    if denom <= 0:
        warnings.warn(
            f"no residual degrees of freedom: edf {edf:.4g} of {n} data points, "
            f"so n - edf = {denom:.4g} and sigma is undefined. se_grid is NaN. "
            f"The fit interpolates; refit at a larger smoothness.",
            UserWarning,
            stacklevel=2,
        )
        se_flat = np.full(lhs.shape[0], np.nan)
    else:
        sigma = np.sqrt(rss / denom)
        se_flat = sigma * np.sqrt(Minv.diagonal())

    zgrid = zgrid_flat.reshape(ny, nx, order="F")
    se_grid = se_flat.reshape(ny, nx, order="F")
    xgrid, ygrid = np.meshgrid(xnodes, ynodes, indexing="xy")

    return zgrid, xgrid, ygrid, se_grid, edf
