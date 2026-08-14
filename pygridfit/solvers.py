"""pygridfit/solvers.py"""

import warnings
from typing import Any

import numpy as np
import scipy.sparse
from hea.sparse import cho_solve
from scipy.sparse.linalg import lsqr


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
        'lsqr' calls scipy.sparse.linalg.lsqr for an iterative least-squares
        solver. lsqr stops on tests relative to estimates it builds as it runs,
        so a converged result can still differ from the 'normal' solution.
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

    # figure out smoothing parameter
    if np.isscalar(smoothness):
        smoothparam = float(smoothness)
    else:
        arr = np.asarray(smoothness, dtype=float)
        smoothparam = np.sqrt(np.prod(arr))

    # compute NA, NR (convert from numpy.matrix to plain float scalars)
    NA = float(np.asarray(np.abs(A).sum(axis=0)).max())
    NR = float(np.asarray(np.abs(Areg).sum(axis=0)).max())

    if NR == 0.0 or not np.isfinite(NR) or NA == 0.0 or not np.isfinite(NA):
        lam = 0.0
    else:
        lam = smoothparam * NA / NR

    # combine
    nreg = Areg.shape[0]
    A_combined = scipy.sparse.vstack([A, Areg * lam]).tocsr()
    rhs_combined = np.concatenate([zvals, np.zeros(nreg)])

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
