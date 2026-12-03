"""pygridfit/gam.py

A GAM engine for scattered-data gridding, as an alternative to :class:`GridFit`.

Where :class:`~pygridfit.gridfit.GridFit` makes the output grid *be* the model
-- one unknown per node, penalized by finite differences, at a smoothness the
caller fixes -- this fits a penalized regression spline in ``k`` basis functions
with the smoothing parameter chosen by REML, and then evaluates it on the grid.
Three consequences follow:

* the smoothing parameter is learned, not supplied;
* the model does not change when the output resolution does, so the grid can be
  refined without refitting;
* the fit carries a covariance matrix, so every node gets a standard error.

The fit is delegated to ``hea``, a port of mgcv. Two fitters are available and
they define the same model, differing only in algorithm: ``bam`` (the default)
builds the QR factor in chunks and never materializes the full design matrix;
``gam`` is the direct fitter and is kept as a reference path.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import utils

__all__ = ["GamFit", "GridSurface"]

_METHOD_DEFAULT = {"bam": "fREML", "gam": "REML"}


def _confint(zgrid, se_grid, level):
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    from scipy.stats import norm

    crit = float(norm.ppf(0.5 + level / 2.0))
    return zgrid - crit * se_grid, zgrid + crit * se_grid


def _as_nodes(nodes, reference, name):
    """Nodes to evaluate on: an array, or a count spanning `reference`'s range."""
    if np.isscalar(nodes):
        count = int(nodes)
        if count < 2:
            raise ValueError(f"{name} must be at least 2, got {count}")
        return np.linspace(reference[0], reference[-1], count)
    arr = np.asarray(nodes, dtype=float).ravel()
    if arr.size < 2:
        raise ValueError(f"{name} needs at least 2 nodes, got {arr.size}")
    if not np.all(np.diff(arr) > 0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr


@dataclass(frozen=True)
class GridSurface:
    """A fitted surface read out on one grid.

    Returned by :meth:`GamFit.predict`. Carries the same four arrays
    :class:`GamFit` exposes after :meth:`~GamFit.fit`, so the two are
    interchangeable at a plotting call.
    """

    zgrid: np.ndarray
    se_grid: np.ndarray
    xgrid: np.ndarray
    ygrid: np.ndarray

    def confint(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise confidence band, as :meth:`GamFit.confint`."""
        return _confint(self.zgrid, self.se_grid, level)


class GamFit:
    """Scattered data gridding by a penalized regression spline, with standard errors.

    Attributes
    ----------
    data : dict
        Validated inputs and node arrays, as :class:`GridFit` builds them.
    zgrid : np.ndarray
        Fitted surface, shape (ny, nx). Available after :meth:`fit`.
    se_grid : np.ndarray
        Standard error of the fitted surface, same shape as `zgrid`.
    xgrid, ygrid : np.ndarray
        Coordinate meshes, same shape as `zgrid`.
    edf : float
        Effective degrees of freedom of the whole model, intercept included.
    smooth_edf : float
        Effective degrees of freedom of the smooth alone. Compare this against
        `basis_dim`: if it comes close, the basis is saturated and `k` should
        be raised. :meth:`summary` flags that case.
    basis_dim : int
        Columns the smooth actually got. Not `k`: a tensor product multiplies
        its margins, and either basis loses one column to the identifiability
        constraint.
    lam : np.ndarray
        The selected smoothing parameter(s) -- one for `bs="tp"`, one per
        direction for `bs="te"`.
    model : hea.models.gam.gam
        The underlying fitted model, for anything not surfaced here.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        xnodes: np.ndarray | int,
        ynodes: np.ndarray | int,
        k: int = 200,
        bs: str = "tp",
        engine: str = "bam",
        method: str | None = None,
        discrete: bool = True,
        extend: str = "warning",
        gamma: float = 1.0,
    ) -> None:
        """
        Parameters
        ----------
        x, y, z : np.ndarray
            Scattered data coordinates and values. Must be 1D and the same
            length. NaNs are removed.
        xnodes, ynodes : np.ndarray or int
            Output grid. If array-like, strictly increasing nodes; if int, that
            many nodes spanning min -> max of x or y.
        k : int or (int, int), default=200
            Basis dimension of the smooth. This is the model's complexity, and
            is unrelated to the output grid size.

            Under `bs="tp"` it must be a single number: a thin-plate basis
            spans both covariates at once and has only one dimension.

            Under `bs="te"` it is the dimension *per margin*, so a scalar `k`
            builds a basis of k**2 columns -- pass a much smaller number there.
            A pair `(kx, ky)` sizes the two directions separately, which is
            what a surface that is rough along one axis and smooth along the
            other actually wants: it buys the same accuracy for far fewer
            coefficients than raising a scalar `k` until the rough direction
            is resolved.
        bs : {"tp", "te"}, default="tp"
            Basis. "tp" is a thin-plate regression spline, isotropic in x and y.
            "te" builds a tensor product, giving each direction its own
            smoothing parameter -- the analogue of :class:`GridFit`'s
            two-element `smoothness`, and the better choice when the surface is
            genuinely rougher along one axis.
        engine : {"bam", "gam"}, default="bam"
            Which fitter to use. Same model either way; "bam" is chunked and
            scales to large samples, "gam" is the direct reference path.
        method : str, optional
            Smoothing parameter selection criterion. Defaults to "fREML" for
            `engine="bam"` and "REML" for `engine="gam"`.
        discrete : bool, default=True
            `engine="bam"` only. Round and deduplicate covariates so the fit
            works on a compressed representation. This is what makes large
            samples cheap; it leaves small fits unchanged. If the compressed
            fit fails to converge -- which happens on strongly anisotropic
            `bs="te"` fits -- it is silently redone uncompressed, and
            :meth:`summary` reports that under `discrete_fallback`.
        extend : {"never", "warning", "always", "drop", "clamp"}, default="warning"
            Behaviour for data lying outside the provided node ranges:
            - "never" raises an error 
            - "warning" and "always" move the boundary nodes out to enclose the data,
                with or without raising a warning
            - "drop" keeps the nodes and discards the points outside them
            - "clamp" keeps the nodes and moves each outside point onto the nearest boundary
                e.g. (0.5, 1.2) on a unit-square grid is fitted as (0.5, 1.0)
        gamma : float, default=1.0
            Multiplier on the effective degrees of freedom in the selection
            criterion. Values above 1 give smoother fits.

        Raises
        ------
        ValueError
            If the inputs are invalid, or `bs`/`engine` is not recognized.
        """
        if bs not in ("tp", "te"):
            raise ValueError(f"bs must be 'tp' or 'te', got {bs!r}")
        if engine not in ("bam", "gam"):
            raise ValueError(f"engine must be 'bam' or 'gam', got {engine!r}")

        if isinstance(k, (tuple, list, np.ndarray)):
            k = tuple(int(v) for v in np.ravel(k))
            if bs != "te":
                raise ValueError(
                    f"a per-margin k needs bs='te'; bs={bs!r} spans both "
                    f"covariates with a single basis, so k must be one number"
                )
            if len(k) != 2:
                raise ValueError(f"k must have one entry per margin (2), got {len(k)}")
        else:
            k = int(k)
        if np.any(np.asarray(k) < 3):
            raise ValueError(f"k must be at least 3, got {k}")

        # Reuse gridfit's own input handling: NaN removal, node generation,
        # boundary extension. The interp/regularizer/solver arguments play no
        # part in a GAM fit and are only here to satisfy the validator.
        self.params, self.data = utils.validate_inputs(
            x=x,
            y=y,
            z=z,
            xnodes=xnodes,
            ynodes=ynodes,
            smoothness=1.0,
            maxiter=None,
            extend=extend,
            autoscale="on",
            xscale=1.0,
            yscale=1.0,
            interp="triangle",
            regularizer="gradient",
            solver="normal",
        )
        self.k = k
        self.bs = bs
        self.engine = engine
        self.method = method if method is not None else _METHOD_DEFAULT[engine]
        self.discrete = bool(discrete)
        self.gamma = float(gamma)

        self.zgrid: np.ndarray | None = None
        self.se_grid: np.ndarray | None = None
        self.xgrid: np.ndarray | None = None
        self.ygrid: np.ndarray | None = None
        self.model: Any = None
        self.edf: float | None = None
        self.lam: np.ndarray | None = None
        self.basis_dim: int | None = None
        self.smooth_edf: float | None = None
        self.discrete_fallback = False

    def fit(self) -> "GamFit":
        """Fit the smooth and evaluate it, with standard errors, on the grid.

        Modifies the instance in place and returns it.
        """
        import polars as pl

        data = self.data
        df = pl.DataFrame({"x": data["x"], "y": data["y"], "z": data["z"]})
        term = "s" if self.bs == "tp" else "te"
        basis = "" if self.bs == "te" else ", bs='tp'"
        # a per-margin k reaches the formula parser as R's c(...), not a tuple
        k = f"c({self.k[0]}, {self.k[1]})" if isinstance(self.k, tuple) else self.k
        formula = f"z ~ {term}(x, y{basis}, k={k})"

        self.discrete_fallback = False
        if self.engine == "bam":
            from hea.models.bam import bam

            if self.discrete:
                # The discrete path can fail to converge on a strongly
                # anisotropic tensor-product fit, and when it does it returns a
                # badly wrong edf rather than raising. Catch that and redo the
                # fit on the uncompressed path, which handles those cases.
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self.model = bam(
                        formula, df, method=self.method, gamma=self.gamma, discrete=True
                    )
                if any("did not converge" in str(c.message) for c in caught):
                    self.discrete_fallback = True
                    self.model = bam(
                        formula,
                        df,
                        method=self.method,
                        gamma=self.gamma,
                        discrete=False,
                    )
                else:
                    for c in caught:  # anything else still deserves to surface
                        warnings.warn_explicit(
                            c.message, c.category, c.filename, c.lineno
                        )
            else:
                self.model = bam(
                    formula, df, method=self.method, gamma=self.gamma, discrete=False
                )
        else:
            from hea.models.gam import gam

            self.model = gam(formula, df, method=self.method, gamma=self.gamma)

        surface = self._evaluate(data["xnodes"], data["ynodes"])
        self.zgrid = surface.zgrid
        self.se_grid = surface.se_grid
        self.xgrid = surface.xgrid
        self.ygrid = surface.ygrid
        self.edf = float(self.model.edf_total)
        self.lam = np.asarray(self.model.full_sp, dtype=float).ravel()
        # The columns the smooth actually got, which is not `k`: a tensor
        # product multiplies its margins, and either basis loses one column to
        # the identifiability constraint that the intercept absorbs.
        self.basis_dim = int(np.ravel(self.model.coef).size) - 1
        # The smooth's own edf, so that it and basis_dim count the same
        # coefficients -- `edf` includes the intercept and basis_dim does not,
        # which would put their ratio just above 1 on a saturated fit.
        self.smooth_edf = float(sum(self.model.edf_by_smooth.values()))
        return self

    def confint(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise confidence band for the fitted surface.

        These are the Bayesian intervals mgcv reports, so their nominal level is
        an average over the surface rather than a guarantee at any single node.

        Parameters
        ----------
        level : float, default=0.95
            Confidence level, strictly between 0 and 1.

        Returns
        -------
        lower, upper : np.ndarray
            Bounds, each of shape (ny, nx).

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.zgrid is None or self.se_grid is None:
            raise RuntimeError("call fit() before confint()")
        return _confint(self.zgrid, self.se_grid, level)

    def _evaluate(self, xnodes: np.ndarray, ynodes: np.ndarray) -> "GridSurface":
        """Read the fitted smooth out on one grid. No refit."""
        import polars as pl

        xgrid, ygrid = np.meshgrid(xnodes, ynodes, indexing="xy")
        newdata = pl.DataFrame({"x": xgrid.ravel(), "y": ygrid.ravel()})
        # se_fit widens the returned frame to (fit, se.fit)
        pred = np.asarray(self.model.predict(newdata, se_fit=True))
        return GridSurface(
            zgrid=pred[:, 0].reshape(xgrid.shape),
            se_grid=pred[:, 1].reshape(xgrid.shape),
            xgrid=xgrid,
            ygrid=ygrid,
        )

    def predict(
        self,
        xnodes: np.ndarray | int,
        ynodes: np.ndarray | int,
    ) -> "GridSurface":
        """Read the same fit out on a different grid, without refitting.

        The model is `k` basis functions, not the grid, so the output
        resolution is only an evaluation -- `edf` and the selected smoothing
        parameter do not depend on it. That is what separates this from
        :class:`~pygridfit.gridfit.GridFit`, where the grid *is* the model and a
        new resolution means a new fit at a new best `smoothness`.

        Parameters
        ----------
        xnodes, ynodes : np.ndarray or int
            The grid to evaluate on. If array-like, strictly increasing nodes;
            if int, that many nodes spanning the range the model was fitted
            over. Neither has to match the grid passed to the constructor, and
            they need not be evenly spaced.

        Returns
        -------
        GridSurface
            `zgrid`, `se_grid`, `xgrid`, `ygrid`, and a `confint` method.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        ValueError
            If the nodes are not 1-D and strictly increasing.
        """
        if self.model is None:
            raise RuntimeError("call fit() before predict()")
        return self._evaluate(
            _as_nodes(xnodes, self.data["xnodes"], "xnodes"),
            _as_nodes(ynodes, self.data["ynodes"], "ynodes"),
        )

    def summary(self) -> dict[str, Any]:
        """Basis size, selected smoothing parameter, edf and fit diagnostics.

        Raises
        ------
        RuntimeError
            If called before :meth:`fit`.
        """
        if self.model is None:
            raise RuntimeError("call fit() before summary()")
        return {
            "k": self.k,
            "bs": self.bs,
            "engine": self.engine,
            "method": self.method,
            "discrete_fallback": self.discrete_fallback,
            "edf": self.edf,
            "smooth_edf": self.smooth_edf,
            "basis_dim": self.basis_dim,
            "lambda": self.lam,
            "n": int(self.data["x"].size),
            "deviance_explained": float(self.model.deviance_explained),
            "basis_saturated": self.smooth_edf > 0.95 * self.basis_dim,
        }
