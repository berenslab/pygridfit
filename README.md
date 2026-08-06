# pygridfit

Python port of the MATLAB [gridfit](https://www.mathworks.com/matlabcentral/fileexchange/8998-surface-fitting-using-gridfit) function (D'Errico, 2006). 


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
resolution can be changed without refitting. `bs="te"` gives each direction its
own smoothing parameter, the analogue of a two-element `smoothness`. Raise `k` if
`summary()` reports `basis_saturated`.

`GridFit` is much the faster of the two, and stays the right choice when you
don't need error bars.