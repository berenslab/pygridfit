import importlib
import warnings

import numpy as np
import pytest

from pygridfit import GamFit


def _surface(x, y):
    return np.sin(x / 15.0) * np.cos(y / 20.0) * 10.0


def _sample(n=1200, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    return x, y, _surface(x, y) + rng.normal(0, noise, n)


def _nodes(res=25):
    return np.linspace(0, 100, res), np.linspace(0, 100, res)


def test_fit_shapes_and_finiteness():
    x, y, z = _sample()
    xn, yn = _nodes()
    gm = GamFit(x, y, z, xn, yn, k=60, extend="always").fit()

    for arr in (gm.zgrid, gm.se_grid, gm.xgrid, gm.ygrid):
        assert arr.shape == (yn.size, xn.size)
        assert np.all(np.isfinite(arr))
    assert np.all(gm.se_grid > 0)
    assert 0 < gm.edf <= gm.k
    assert gm.lam.ndim == 1 and gm.lam.size == 1


def test_recovers_a_smooth_surface():
    x, y, z = _sample(n=3000, noise=0.3, seed=2)
    xn, yn = _nodes(res=40)
    gm = GamFit(x, y, z, xn, yn, k=80, extend="always").fit()
    truth = _surface(*np.meshgrid(xn, yn, indexing="xy"))

    assert np.sqrt(np.mean((gm.zgrid - truth) ** 2)) < 0.2


def test_confint_brackets_the_fit_and_widens_with_level():
    x, y, z = _sample()
    xn, yn = _nodes()
    gm = GamFit(x, y, z, xn, yn, k=60, extend="always").fit()

    lo95, hi95 = gm.confint(0.95)
    lo68, hi68 = gm.confint(0.68)

    assert np.all(lo95 <= gm.zgrid) and np.all(gm.zgrid <= hi95)
    assert np.all(hi95 - lo95 > hi68 - lo68)


def test_confint_covers_the_truth_near_its_nominal_rate():
    """A band nobody can trust is worse than no band, so pin the coverage."""
    x, y, z = _sample(n=2500, noise=0.5, seed=4)
    xn, yn = _nodes(res=40)
    gm = GamFit(x, y, z, xn, yn, k=80, extend="always").fit()
    truth = _surface(*np.meshgrid(xn, yn, indexing="xy"))

    lo, hi = gm.confint(0.95)
    coverage = float(np.mean((truth >= lo) & (truth <= hi)))
    assert 0.85 <= coverage <= 1.0


def test_se_widens_where_the_data_thins_out():
    rng = np.random.default_rng(7)
    n = 3000
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    keep = (x - 50.0) ** 2 + (y - 50.0) ** 2 > 22.0**2
    x, y = x[keep], y[keep]
    z = _surface(x, y) + rng.normal(0, 0.3, x.size)

    xn, yn = _nodes(res=40)
    gm = GamFit(x, y, z, xn, yn, k=80, extend="always").fit()
    X, Y = np.meshgrid(xn, yn, indexing="xy")
    d = np.hypot(X - 50.0, Y - 50.0)

    assert np.median(gm.se_grid[d < 18]) > np.median(gm.se_grid[d > 35])


def test_bam_and_gam_engines_agree():
    """Same model, two algorithms -- they must not disagree materially."""
    x, y, z = _sample(n=1500, seed=6)
    xn, yn = _nodes()
    b = GamFit(x, y, z, xn, yn, k=60, engine="bam", extend="always").fit()
    g = GamFit(x, y, z, xn, yn, k=60, engine="gam", extend="always").fit()

    scale = np.abs(g.zgrid).max()
    assert np.abs(b.zgrid - g.zgrid).max() < 1e-3 * scale
    assert abs(b.edf - g.edf) < 0.5


def test_te_accepts_a_per_margin_k():
    """(kx, ky) must size the two directions separately, not be silently ignored."""
    x, y, z = _sample(n=2000, seed=12)
    xn, yn = _nodes()

    square = GamFit(x, y, z, xn, yn, k=8, bs="te", extend="always").fit()
    wide = GamFit(x, y, z, xn, yn, k=(16, 4), bs="te", extend="always").fit()

    assert square.basis_dim == 8 * 8 - 1
    assert wide.basis_dim == 16 * 4 - 1
    assert wide.summary()["k"] == (16, 4)


def test_per_margin_k_is_rejected_for_the_thin_plate_basis():
    x, y, z = _sample(n=300)
    xn, yn = _nodes(res=12)
    with pytest.raises(ValueError, match="per-margin k needs bs='te'"):
        GamFit(x, y, z, xn, yn, k=(10, 5), bs="tp")
    with pytest.raises(ValueError, match="one entry per margin"):
        GamFit(x, y, z, xn, yn, k=(10, 5, 3), bs="te")
    with pytest.raises(ValueError, match="at least 3"):
        GamFit(x, y, z, xn, yn, k=2)


def test_saturation_is_measured_against_the_real_basis_size():
    """A tensor product has k**2 columns, so comparing edf to k over-reports."""
    x, y, z = _sample(n=3000, noise=1.0, seed=13)
    xn, yn = _nodes()

    gm = GamFit(x, y, z, xn, yn, k=12, bs="te", extend="always").fit()
    s = gm.summary()

    assert s["basis_dim"] == 12 * 12 - 1
    assert s["smooth_edf"] > 12  # would have looked "saturated" against k alone
    assert s["basis_saturated"] is False

    tp = GamFit(x, y, z, xn, yn, k=60, bs="tp", extend="always").fit()
    assert tp.summary()["basis_dim"] == 59


def test_smooth_edf_never_exceeds_the_basis_it_lives_in():
    """edf counts the intercept and basis_dim does not, so compare like with like."""
    x, y, z = _sample(n=2000, noise=0.1, seed=14)
    xn, yn = _nodes()

    for bs, k in (("tp", 20), ("te", 8)):
        gm = GamFit(x, y, z, xn, yn, k=k, bs=bs, extend="always").fit()
        assert gm.smooth_edf <= gm.basis_dim + 1e-6
        assert gm.smooth_edf < gm.edf  # the intercept is the difference
        assert gm.summary()["basis_saturated"] is True


def test_te_basis_gives_one_lambda_per_direction():
    rng = np.random.default_rng(11)
    n = 2500
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    # rough along x, nearly flat along y
    z = 8 * np.sin(x / 8.0) + 0.02 * y + rng.normal(0, 0.4, n)

    xn, yn = _nodes(res=40)
    gm = GamFit(x, y, z, xn, yn, k=10, bs="te", extend="always").fit()

    assert gm.lam.size == 2
    # the flat direction must be penalized far harder than the rough one
    assert gm.lam[1] > 100 * gm.lam[0]


def test_summary_reports_saturation():
    """edf/k has to fall as k grows, and the flag has to fire when it is pinned."""
    x, y, z = _sample(n=2000, noise=2.0, seed=8)
    xn, yn = _nodes()

    tight = GamFit(x, y, z, xn, yn, k=10, extend="always").fit().summary()
    assert tight["basis_saturated"] is True
    assert tight["k"] == 10 and tight["engine"] == "bam"

    roomy = GamFit(x, y, z, xn, yn, k=150, extend="always").fit().summary()
    assert roomy["basis_saturated"] is False
    assert roomy["edf"] / roomy["k"] < tight["edf"] / tight["k"]
    assert 0.0 <= roomy["deviance_explained"] <= 1.0


def test_discrete_falls_back_when_it_fails_to_converge(monkeypatch):
    """A discrete fit that warns "did not converge" is redone uncompressed.

    `bam` is wrapped so that every discrete fit emits that warning.
    """
    bam_module = importlib.import_module("hea.models.bam")
    real_bam = bam_module.bam

    def bam(*args, discrete, **kwargs):
        model = real_bam(*args, discrete=discrete, **kwargs)
        if discrete:
            warnings.warn("PIRLS algorithm did not converge", stacklevel=2)
        return model

    monkeypatch.setattr(bam_module, "bam", bam)
    x, y, z = _sample()
    xn, yn = _nodes()

    auto = GamFit(x, y, z, xn, yn, k=10, bs="te").fit()
    plain = GamFit(x, y, z, xn, yn, k=10, bs="te", discrete=False).fit()

    assert auto.discrete_fallback is True
    assert auto.summary()["discrete_fallback"] is True
    assert plain.discrete_fallback is False
    # having fallen back, it is the fit it fell back to
    assert auto.edf == plain.edf
    np.testing.assert_array_equal(auto.zgrid, plain.zgrid)


def test_default_fit_reports_the_uncompressed_edf_on_anisotropic_data():
    """The default fit's edf is within 0.5 of the uncompressed fit's.

    The data vary strongly along x and only linearly along y.
    """
    rng = np.random.default_rng(11)
    n = 2500
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    z = 8 * np.sin(x / 8.0) + 0.02 * y + rng.normal(0, 0.4, n)
    xn, yn = _nodes(res=40)

    auto = GamFit(x, y, z, xn, yn, k=10, bs="te", extend="always").fit()
    plain = GamFit(
        x, y, z, xn, yn, k=10, bs="te", discrete=False, extend="always"
    ).fit()

    assert abs(auto.edf - plain.edf) < 0.5


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"bs": "cr"}, "bs must be"),
        ({"engine": "mgcv"}, "engine must be"),
    ],
)
def test_invalid_arguments_are_rejected(kwargs, match):
    x, y, z = _sample(n=200)
    xn, yn = _nodes(res=10)
    with pytest.raises(ValueError, match=match):
        GamFit(x, y, z, xn, yn, **kwargs)


def test_accessors_require_a_fit_first():
    x, y, z = _sample(n=200)
    xn, yn = _nodes(res=10)
    gm = GamFit(x, y, z, xn, yn, k=20)
    with pytest.raises(RuntimeError, match="fit"):
        gm.confint()
    with pytest.raises(RuntimeError, match="fit"):
        gm.summary()


def test_confint_rejects_a_level_outside_the_unit_interval():
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=15)
    gm = GamFit(x, y, z, xn, yn, k=25, extend="always").fit()
    with pytest.raises(ValueError, match="level"):
        gm.confint(1.5)


def test_output_grid_can_be_refined_without_changing_the_model():
    """The GAM's model is k basis functions, not the grid -- so resolution is free."""
    x, y, z = _sample(n=2000, seed=9)
    coarse = GamFit(x, y, z, *_nodes(res=20), k=60, extend="always").fit()
    fine = GamFit(x, y, z, *_nodes(res=80), k=60, extend="always").fit()

    assert coarse.zgrid.shape == (20, 20)
    assert fine.zgrid.shape == (80, 80)
    np.testing.assert_allclose(coarse.edf, fine.edf, rtol=1e-8)
    # the coarse grid's nodes are a subset of the fine one's (0,100 in both)
    np.testing.assert_allclose(coarse.zgrid[0, 0], fine.zgrid[0, 0], rtol=1e-6)


@pytest.mark.parametrize("res", [11, 37, 90])
def test_predict_equals_refitting_at_that_resolution(res):
    """The whole claim: one fit reads out at any grid, with no refit.

    The grids are exact -- they are meshgrids of the nodes and nothing computes
    them. The surfaces are compared to a tolerance instead, because the
    right-hand side is a *second fit*, and refitting is not bit-reproducible on
    every BLAS: Apple's Accelerate reorders its threaded reductions between
    calls, so two fits of the same data on the same nodes land ~3e-13 apart in
    the coefficients. Pinning VECLIB_MAXIMUM_THREADS=1 makes it exact again,
    which is what identifies the cause. OpenBLAS, and so CI, does not show it.

    rtol is still four orders tighter than any real discrepancy: a model that
    had actually changed with the grid would differ in the first few digits.
    """
    x, y, z = _sample(n=2000, seed=10)
    fitted = GamFit(x, y, z, *_nodes(res=25), k=60, extend="always").fit()

    nodes = np.linspace(0, 100, res)
    got = fitted.predict(nodes, nodes)
    refit = GamFit(x, y, z, nodes, nodes, k=60, extend="always").fit()

    np.testing.assert_allclose(got.zgrid, refit.zgrid, rtol=1e-10)
    np.testing.assert_allclose(got.se_grid, refit.se_grid, rtol=1e-10)
    np.testing.assert_array_equal(got.xgrid, refit.xgrid)
    np.testing.assert_array_equal(got.ygrid, refit.ygrid)


def test_predict_does_not_disturb_the_fit():
    x, y, z = _sample(n=1500, seed=11)
    gm = GamFit(x, y, z, *_nodes(res=25), k=60, extend="always").fit()
    before = (gm.zgrid.copy(), gm.edf, gm.smooth_edf, gm.lam.copy())

    gm.predict(60, 60)

    np.testing.assert_array_equal(gm.zgrid, before[0])
    assert (gm.edf, gm.smooth_edf) == (before[1], before[2])
    np.testing.assert_array_equal(gm.lam, before[3])


def test_predict_accepts_a_node_count_and_uneven_nodes():
    x, y, z = _sample(n=1200, seed=12)
    xn, yn = _nodes(res=25)
    gm = GamFit(x, y, z, xn, yn, k=60, extend="always").fit()

    counted = gm.predict(31, 17)
    assert counted.zgrid.shape == (17, 31)
    assert counted.xgrid[0, 0] == xn[0] and counted.xgrid[0, -1] == xn[-1]

    uneven = gm.predict(np.array([0.0, 3.0, 40.0, 100.0]), np.linspace(0, 100, 6))
    assert uneven.zgrid.shape == (6, 4)


def test_predicted_surface_carries_its_own_confint():
    x, y, z = _sample(n=1500, seed=13)
    gm = GamFit(x, y, z, *_nodes(res=25), k=60, extend="always").fit()
    surf = gm.predict(40, 40)

    lo, hi = surf.confint(0.95)
    assert lo.shape == hi.shape == surf.zgrid.shape
    assert np.all(lo <= surf.zgrid) and np.all(surf.zgrid <= hi)
    lo68, hi68 = surf.confint(0.68)
    assert np.all(hi - lo > hi68 - lo68)
    with pytest.raises(ValueError, match="level"):
        surf.confint(0.0)


def test_predict_rejects_bad_nodes_and_an_unfitted_model():
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=15)
    gm = GamFit(x, y, z, xn, yn, k=25)
    with pytest.raises(RuntimeError, match="fit"):
        gm.predict(20, 20)

    gm.fit()
    with pytest.raises(ValueError, match="strictly increasing"):
        gm.predict([0.0, 50.0, 25.0], yn)
    with pytest.raises(ValueError, match="at least 2"):
        gm.predict(1, 20)
    with pytest.raises(ValueError, match="at least 2 nodes"):
        gm.predict([5.0], yn)
