"""pygridfit/gridfit.py"""

import numpy as np

from . import autosmooth, interpolation, regularizers, solvers, utils


class GridFit:
    """
    Main class for scattered data gridding with optional smoothness regularization.

    This class replicates functionality similar to MATLAB's gridfit: given scattered
    data points (x, y, z), it interpolates or approximates them on a regular grid
    defined by xnodes and ynodes, subject to a chosen regularization strategy.

    Attributes
    ----------
    data : dict
        A dictionary of validated inputs and precomputed values (e.g., node arrays,
        digitized indices, interpolation weights, etc.).
    A : scipy.sparse.spmatrix
        The interpolation matrix built from scattered points to grid nodes
        (created after calling .fit()).
    Areg : scipy.sparse.spmatrix
        The regularizer matrix (created after calling .fit()).
    zgrid : np.ndarray
        The fitted surface of shape (ny, nx), created after .fit().
    xgrid : np.ndarray
        X-coordinates of the grid, same shape as zgrid.
    ygrid : np.ndarray
        Y-coordinates of the grid, same shape as zgrid.
    se_grid : np.ndarray or None
        Standard error of the fitted surface, same shape as zgrid. None unless
        the fit was asked for it with `se=True`.
    smoothness_ : float or np.ndarray or None
        The smoothness the fit actually used, which differs from the
        `smoothness` argument only when that was "auto".
    edf_ : float or None
        Effective degrees of freedom. None unless `smoothness="auto"` or
        `se=True` produced one; exact under `se=True` or `exact_edf=True`, and
        a Hutchinson estimate otherwise.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        xnodes: np.ndarray | int,
        ynodes: np.ndarray | int,
        smoothness: float | np.ndarray = 1.0,
        extend: str = "warning",
        interp: str = "triangle",
        regularizer: str = "gradient",
        solver: str = "normal",
        maxiter: int | None = None,
        autoscale: str = "on",
        xscale: float = 1.0,
        yscale: float = 1.0,
        gamma: float | None = None,
        exact_edf: bool = False,
        se: bool = False,
    ) -> None:
        """
        Initialize a GridFit instance with scattered data, grid definitions, and parameters.

        Parameters
        ----------
        x, y, z : NDArray[np.float64]
            Arrays of scattered data coordinates (x,y) and values (z). Must be 1D and
            the same length. NaNs will be removed.
        xnodes, ynodes : NDArray[np.float64] or int
            - If array-like: strictly increasing grid nodes.
            - If int: automatically generate that many nodes from min -> max of x or y.
        smoothness : float, NDArray[np.float64] or "auto", default=1.0
            Smoothing parameter. Can be a positive scalar, a 2-element array for
            anisotropic smoothing, or "auto" to choose a scalar from the data by
            generalized cross-validation. "auto" requires solver="normal"; the
            value it settled on is left in `smoothness_`.
        extend : {"never", "warning", "always"}, default="warning"
            Behavior for data lying outside the provided node ranges.
        interp : {"triangle", "bilinear", "nearest"}, default="triangle"
            Interpolation scheme used to build the interpolation matrix A.
        regularizer : {"gradient", "diffusion", "springs"}, default="gradient"
            Type of regularization to impose (e.g., gradient penalty or diffusion).
        solver : {"normal", "lsqr"}, default="normal"
            Solver choice for the final least-squares system.
        maxiter : int, optional
            Iteration limit for iterative solvers. If None, a default is chosen.
        autoscale : {"on", "off"}, default="on"
            Whether to auto-derive xscale and yscale from the mean cell size on first pass.
        xscale, yscale : float, default=1.0
            Manual scaling factors (used in the regularization weighting). Ignored if
            autoscale="on" until after the first pass.
        gamma : float, optional
            Only with smoothness="auto": how much the GCV criterion inflates the
            effective degrees of freedom in its denominator. Larger values
            smooth more. None uses autosmooth's default of 1.2. The criterion
            counts every residual as independent evidence, so data whose
            residuals are spatially correlated -- repeated measurements of one
            structure, or any aggregate taken over overlapping windows, which
            correlates neighbours out to the window width -- wants a larger
            value than data whose errors are independent. Passing it at a fixed
            smoothness is an error, not a no-op.
        exact_edf : bool, default=False
            Only with smoothness="auto": take the effective degrees of freedom
            in the GCV score from a selected inverse instead of from Hutchinson
            probes. The selection then no longer moves with the probe seed. It
            does not make `gamma` at or below 1.0 safe: the GCV denominator
            still cancels near the interpolating end, and whether the search
            bracket reaches that region depends on the data rather than on the
            bracket. Every candidate costs a full sweep over the Cholesky
            factor, which is orders of magnitude more than the refactorization
            it accompanies, so the search goes from seconds to minutes on a
            large grid. Passing it at a fixed smoothness is an error, not a
            no-op.
        se : bool, default=False
            Also compute the pointwise standard error of the fitted surface into
            `se_grid`, and an exact `edf_`, from a selected inverse of the
            penalized normal-equation matrix. Requires solver="normal". Costs
            one such sweep for the whole fit -- orders of magnitude more than
            the fit itself, and growing with the node count.

        Raises
        ------
        ValueError
            If inputs are invalid (e.g., <3 non-NaN points, non-increasing nodes),
            if `gamma` or `exact_edf` is given without smoothness="auto", or if
            `se=True` is combined with a solver other than "normal".
        """

        # Store parameters
        self.params, self.data = utils.validate_inputs(
            x=x,
            y=y,
            z=z,
            xnodes=xnodes,
            ynodes=ynodes,
            smoothness=smoothness,
            maxiter=maxiter,
            extend=extend,
            autoscale=autoscale,
            xscale=xscale,
            yscale=yscale,
            interp=interp,
            regularizer=regularizer,
            solver=solver,
            gamma=gamma,
            exact_edf=exact_edf,
            se=se,
        )

        self.zgrid: np.ndarray | None = None
        self.xgrid: np.ndarray | None = None
        self.ygrid: np.ndarray | None = None
        self.se_grid: np.ndarray | None = None
        self.smoothness_: float | np.ndarray | None = None
        self.edf_: float | None = None

    def fit(self) -> "GridFit":
        """
        Build the interpolation and regularization matrices, solve the system,
        and store the fitted surface in `self.zgrid`, `self.xgrid`, and `self.ygrid`.

        This method modifies the instance in-place. After calling .fit(), you can
        access the resulting fitted surface via `self.zgrid`, along with coordinate
        grids `self.xgrid` and `self.ygrid`. `self.smoothness_` holds the smoothness
        actually used, which differs from the `smoothness` argument only when that
        was "auto". Under `se=True` the standard errors are in `self.se_grid` and
        `self.edf_` is exact.

        Raises
        ------
        RuntimeError
            If solver fails to converge or if the system is ill-conditioned.
        ValueError
            If smoothness="auto" is combined with a solver other than "normal".
        """
        # 1) prepare data
        data = self.data
        params = self.params
        smoothness = params["smoothness"]
        auto = isinstance(smoothness, str)

        # 2) build interpolation matrix A from `interpolation.py`
        self.A = A = interpolation.build_interpolation_matrix(
            data, method=params["interp"]
        )

        # 3) build regularizer Areg from `regularizers.py`.
        # Under "auto" the search is over a scalar, and a scalar smoothness only
        # ever enters Areg through an anisotropy ratio of 1 -- so building it at
        # 1.0 here gives exactly the matrix the selected value would have built.
        self.Areg = Areg = regularizers.build_regularizer_matrix(
            data, reg_type=params["regularizer"], smoothness=1.0 if auto else smoothness
        )

        # 4) pick the smoothness from the data, if asked to
        if auto:
            if params["solver"].lower() != "normal":
                raise ValueError(
                    f"smoothness='auto' requires solver='normal', "
                    f"got solver={params['solver']!r}."
                )
            gamma = params["gamma"]
            smoothness, info = autosmooth.select_smoothness(
                A,
                Areg,
                data["z"],
                gamma=autosmooth.GAMMA_DEFAULT if gamma is None else gamma,
                exact_edf=params["exact_edf"],
            )
            self.edf_ = info["edf"]
        self.smoothness_ = smoothness

        # 5) combine and solve ( solver.* )
        if params["se"]:
            # The selected inverse carries an exact edf out of the same sweep,
            # so it replaces whatever the selection left in edf_.
            (
                self.zgrid,
                self.xgrid,
                self.ygrid,
                self.se_grid,
                self.edf_,
            ) = solvers.solve_system_se(A, Areg, data, smoothness=smoothness)
        else:
            self.zgrid, self.xgrid, self.ygrid = solvers.solve_system(
                A,
                Areg,
                data,
                solver=params["solver"],
                smoothness=smoothness,
                maxiter=params["maxiter"],
            )

        return self


class TiledGridFit:
    """
    A tiled version of GridFit, which handles extremely large grids by splitting
    them into overlapping tiles, fitting each tile separately, and blending
    them smoothly.

    Attributes
    ----------
    data : dict
        Validated input data (same fields as GridFit), plus tile-specific options.
    zgrid : np.ndarray
        Final fitted surface of shape (ny, nx).
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        xnodes: np.ndarray | int,
        ynodes: np.ndarray | int,
        smoothness: float | np.ndarray = 1.0,
        extend: str = "warning",
        interp: str = "triangle",
        regularizer: str = "gradient",
        solver: str = "normal",
        maxiter: int | None = None,
        autoscale: str = "on",
        xscale: float = 1.0,
        yscale: float = 1.0,
        tilesize: int = 100,
        overlap: float = 0.2,
        gamma: float | None = None,
    ) -> None:
        """
        Initialize a TiledGridFit, which subdivides the grid into overlapping tiles.

        Parameters
        ----------
        x, y, z : np.ndarray
            Scattered data points (same shape). Must have at least 4 non-NaN points.
        xnodes, ynodes : np.ndarray or int
            Grid definition. If int, nodes are auto-generated from min->max of x or y.
        smoothness : float or np.ndarray, default=1.0
            Smoothing parameter (same as in GridFit).
        extend : {"never", "warning", "always"}, default="warning"
            Behavior for data beyond node bounds.
        interp : {"triangle","bilinear","nearest"}, default="triangle"
            Interpolation method for building A.
        regularizer : {"gradient","diffusion","springs"}, default="gradient"
            Regularization strategy.
        solver : {"normal","lsqr"}, default="normal"
            Solver approach for the final least-squares system.
        maxiter : int, optional
            Iteration limit if solver is iterative.
        autoscale : {"on","off"}, default="on"
            Whether to set xscale, yscale from average grid spacing on first pass.
        xscale, yscale : float, default=1.0
            Regularization scaling factors.
        tilesize : int, default=100
            Number of grid columns/rows in each tile (before overlap).
        overlap : float, default=0.2
            Fraction (0 <= overlap < 1) of tile size to overlap.
            For example, 0.2 means 20% of tile dimension is used to blend edges.
        gamma : float, optional
            Same as GridFit's, and applied per tile -- each tile runs its own
            selection, so this sets the criterion they all use rather than
            forcing them to one smoothness.
        mask : np.ndarray, optional
            A boolean mask of shape (ny, nx). True => this grid location is included,
            False => excluded from the fit. If provided, it will be applied in each tile.

        Raises
        ------
        ValueError
            If the data are invalid (e.g., <4 points, or invalid overlap).
        """
        if overlap < 0:
            raise ValueError("Overlap must be >= 0.")
        if tilesize < 3 and tilesize != float("inf"):
            raise ValueError("Tilesize must be >= 3 or inf.")

        # Validate base parameters just like GridFit does
        # We'll store them in a dictionary "data" for consistency
        self.params, self.data = utils.validate_inputs(
            x=x,
            y=y,
            z=z,
            xnodes=xnodes,
            ynodes=ynodes,
            smoothness=smoothness,
            maxiter=maxiter,
            extend=extend,
            autoscale=autoscale,
            xscale=xscale,
            yscale=yscale,
            interp=interp,
            regularizer=regularizer,
            solver=solver,
            tilesize=tilesize,
            overlap=overlap,
            gamma=gamma,
        )

        # Final outputs after calling fit()
        self.zgrid: np.ndarray | None = None
        self.xgrid: np.ndarray | None = None
        self.ygrid: np.ndarray | None = None

    def fit(self) -> "TiledGridFit":
        """
        Fit the entire grid in overlapping tiles, blend them together, and store
        the final surface in self.zgrid. Tiles with <4 data points are assigned NaNs.
        Also sets self.xgrid, self.ygrid of shape (ny, nx).
        """
        data = self.data
        params = self.params

        xnodes = data["xnodes"]
        ynodes = data["ynodes"]
        nx, ny = data["nx"], data["ny"]
        tilesize_param = params["tilesize"]
        overlap_frac = params["overlap"]

        if np.isfinite(tilesize_param):
            tile_span = max(int(np.ceil(tilesize_param)), 1)
        else:
            tile_span = max(nx, ny)

        if not np.isfinite(tilesize_param) or overlap_frac <= 0:
            overlap_pts = 0
        else:
            raw_overlap = int(np.floor(tile_span * overlap_frac))
            raw_overlap = max(2, raw_overlap)
            overlap_pts = min(raw_overlap, tile_span - 1)

        tile_step = max(tile_span - overlap_pts, 1)

        xvals = data["x"]
        yvals = data["y"]
        zvals = data["z"]

        z_accum = np.zeros((ny, nx), dtype=float)
        weight_accum = np.zeros((ny, nx), dtype=float)

        # Helper to create a linear ramp from node[0]..node[-1]
        # (like MATLAB's rampfun(t) = (t - t(1)) / (t(end) - t(1)) )
        def rampfun(t: np.ndarray) -> np.ndarray:
            if t[-1] == t[0]:
                return np.ones_like(t)
            return (t - t[0]) / (t[-1] - t[0])

        # Mirror the MATLAB approach to tile stepping in x
        # Start with xtind in range(0..min(nx, tile_span))
        # We'll do 0-based indexing in Python
        xtind = np.arange(0, min(nx, tile_span))
        while xtind.size > 0 and xtind[0] < nx:
            # Build x-ramp
            xinterp = np.ones(len(xtind), dtype=float)
            if overlap_pts > 0 and xtind[0] > 0:
                # left overlap
                left_slice = slice(0, overlap_pts)
                xinterp[left_slice] = rampfun(xnodes[xtind[left_slice]])
            if overlap_pts > 0 and xtind[-1] < nx - 1:
                # right overlap
                right_slice = slice(len(xtind) - overlap_pts, len(xtind))
                xinterp[right_slice] = 1.0 - rampfun(xnodes[xtind[right_slice]])

            # Now tile stepping in y
            ytind = np.arange(0, min(ny, tile_span))
            while ytind.size > 0 and ytind[0] < ny:
                # Build y-ramp
                yinterp = np.ones(len(ytind), dtype=float)
                if overlap_pts > 0 and ytind[0] > 0:
                    # top overlap
                    top_slice = slice(0, overlap_pts)
                    yinterp[top_slice] = rampfun(ynodes[ytind[top_slice]])
                if overlap_pts > 0 and ytind[-1] < ny - 1:
                    # bottom overlap
                    bot_slice = slice(len(ytind) - overlap_pts, len(ytind))
                    yinterp[bot_slice] = 1.0 - rampfun(ynodes[ytind[bot_slice]])

                # Sub-call to GridFit for the tile
                # We'll copy data so we can pass smaller node sets
                # and no further tiling in the subcall
                subdata = data.copy()
                subparams = params.copy()
                subparams["tilesize"] = float("inf")
                subparams["overlap"] = 0.0

                x_min_tile = xnodes[xtind[0]]
                x_max_tile = xnodes[xtind[-1]]
                y_min_tile = ynodes[ytind[0]]
                y_max_tile = ynodes[ytind[-1]]

                in_tile = (
                    (xvals >= x_min_tile)
                    & (xvals <= x_max_tile)
                    & (yvals >= y_min_tile)
                    & (yvals <= y_max_tile)
                )
                k = np.where(in_tile)[0]

                if len(k) < 4:
                    # Not enough data
                    pass
                else:
                    # Fit subgrid
                    gf = GridFit(
                        xvals[k],
                        yvals[k],
                        zvals[k],
                        xnodes[xtind],
                        ynodes[ytind],
                        smoothness=subparams["smoothness"],
                        extend=subparams["extend"],
                        interp=subparams["interp"],
                        regularizer=subparams["regularizer"],
                        solver=subparams["solver"],
                        maxiter=subparams["maxiter"],
                        autoscale="off",
                        xscale=subdata["xscale"],
                        yscale=subdata["yscale"],
                        gamma=subparams["gamma"],
                    ).fit()

                    # Bilinear blending via outer product
                    interp_coef = np.outer(yinterp, xinterp)
                    z_accum[np.ix_(ytind, xtind)] += gf.zgrid * interp_coef
                    weight_accum[np.ix_(ytind, xtind)] += interp_coef

                # Move to next tile in y
                if ytind[-1] >= ny - 1:
                    # we've reached the boundary
                    ytind = np.array([])  # exit loop
                else:
                    # shift start by tile_step
                    new_start_y = ytind[0] + tile_step
                    # tentative end
                    new_end_y = new_start_y + tile_span
                    if new_start_y >= ny:
                        ytind = np.array([])  # done
                    else:
                        # build next tile
                        next_ytind = np.arange(new_start_y, min(new_end_y, ny))
                        # if we are near the boundary, stretch
                        if (
                            next_ytind.size > 0
                            and next_ytind[-1] + max(3, overlap_pts) >= ny
                        ):
                            next_ytind = np.arange(next_ytind[0], ny)
                        ytind = next_ytind

            # Move to next tile in x
            if xtind[-1] >= nx - 1:
                # boundary reached
                xtind = np.array([])
            else:
                new_start_x = xtind[0] + tile_step
                new_end_x = new_start_x + tile_span
                if new_start_x >= nx:
                    xtind = np.array([])  # done
                else:
                    next_xtind = np.arange(new_start_x, min(new_end_x, nx))
                    # if near boundary, stretch
                    if (
                        next_xtind.size > 0
                        and next_xtind[-1] + max(3, overlap_pts) >= nx
                    ):
                        next_xtind = np.arange(next_xtind[0], nx)
                    xtind = next_xtind

        result = np.full_like(z_accum, np.nan, dtype=float)
        mask = weight_accum > 0
        result[mask] = z_accum[mask] / weight_accum[mask]

        self.zgrid = result
        # Also define xgrid, ygrid
        xg, yg = np.meshgrid(xnodes, ynodes, indexing="xy")
        self.xgrid = xg
        self.ygrid = yg

        return self
