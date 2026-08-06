# pygridfit

Originally a Python port (`GridFit`) of the MATLAB [gridfit](https://www.mathworks.com/matlabcentral/fileexchange/8998-surface-fitting-using-gridfit) function (D'Errico, 2006), but with some improvement (`GridFit(smoothness="auto")`), and a new shiny method (`GamFit`).  


## Installation

To install the latest tagged version:

```bash
pip install pygridfit
```

Or to install the development version, clone the repository and install it with `pip install -e`:

```bash
git clone https://github.com/berenslab/pygridfit.git
pip install -e pygridfit
```

## Usage

See the [gridfit example](https://github.com/berenslab/pygridfit/blob/main/notebooks/example.gridfit.ipynb) notebook for usage, and the [gamfit example](https://github.com/berenslab/pygridfit/blob/main/notebooks/example.gamfit.ipynb) for the two features below.

### Learning the smoothness from the data

`smoothness` can be `"auto"`, which picks a scalar by generalized
cross-validation instead of asking you to guess one. It costs a few times a
single fit, and leaves what it chose in `smoothness_`:

```python
gf = GridFit(x, y, z, xnodes, ynodes, smoothness="auto").fit()
gf.smoothness_   # the value it settled on
gf.edf_          # effective degrees of freedom there
```

Passing a number keeps the original behaviour exactly.

### Uncertainty

`GamFit` fits the same kind of surface as a penalized regression spline, chooses
the smoothing parameter by REML, and reports a standard error at every node:

```python
from pygridfit import GamFit

gm = GamFit(x, y, z, xnodes, ynodes, k=200).fit()
gm.zgrid                 # fitted surface
gm.se_grid               # standard error, same shape
lower, upper = gm.confint(0.95)
gm.summary()             # edf, selected lambda, saturation check
```

Because the model is `k` basis functions rather than the grid itself, the output
resolution is only an evaluation. `predict` reads the same fit out on any grid,
without refitting:

```python
surface = gm.predict(400, 400)      # or explicit node arrays
surface.zgrid, surface.se_grid
surface.confint(0.95)
```

`edf` and the selected smoothing parameter belong to the model, so they do not
move with the grid, and the result is identical to refitting at that resolution.
Raise `k` if `summary()` reports `basis_saturated`.

`bs="te"` builds a tensor product instead, giving each direction its own
smoothing parameter — the analogue of a two-element `smoothness`. There `k` is
per margin, and it can be a pair:

```python
gm = GamFit(x, y, z, xnodes, ynodes, k=(20, 4), bs="te").fit()
```

which is what a surface rough along one axis and smooth along the other wants.
On such a surface `k=(20, 4)` matched a scalar `k=20` for accuracy using 79
basis columns instead of 399, and ran about 9x faster.

`GridFit` is much the faster of the two, and stays the right choice when you
don't need error bars.

## License

GPL-3.0-or-later, from 0.2.0 onwards. The sparse solver, the smoothness search
and `GamFit` all run on [`hea`](https://pypi.org/project/hea), which is
GPL-3.0-or-later, so the package as a whole has to be. Releases up to 0.1.7
were BSD 3-Clause and stay that way. The `gridfit` code ported from John
D'Errico's MATLAB original keeps its BSD 2-Clause terms; see `NOTICE`.