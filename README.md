# pygridfit

Originally a Python port (`GridFit`) of the MATLAB [gridfit](https://www.mathworks.com/matlabcentral/fileexchange/8998-surface-fitting-using-gridfit) function (D'Errico, 2006), but with some improvement (`GridFit(smoothness="auto")`, `GridFit(se=True)`), and a new shiny method (`GamFit`).  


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

See the [gridfit example](https://github.com/berenslab/pygridfit/blob/main/notebooks/example.gridfit.ipynb) and the [gamfit example](https://github.com/berenslab/pygridfit/blob/main/notebooks/example.gamfit.ipynb) notebooks for usage.

## License

GPL-3.0-or-later, from 0.2.0 onwards. Releases up to 0.1.7
were BSD 3-Clause and stay that way. The `gridfit` code ported from John
D'Errico's MATLAB original keeps its BSD 2-Clause terms; see `NOTICE`.