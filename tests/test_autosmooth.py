import numpy as np
import pytest

from pygridfit import GridFit, TiledGridFit
from pygridfit.autosmooth import select_smoothness


def _surface(x, y):
    return np.sin(x / 12.0) * np.cos(y / 17.0) * 10.0


def _sample(n=1500, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    y = rng.uniform(0, 100, n)
    return x, y, _surface(x, y) + rng.normal(0, noise, n)


def _nodes(res=40):
    return np.linspace(0, 100, res), np.linspace(0, 100, res)


def test_auto_sets_selected_smoothness_and_edf():
    x, y, z = _sample()
    xn, yn = _nodes()
    gf = GridFit(x, y, z, xn, yn, smoothness="auto", extend="always").fit()

    assert 1e-4 < gf.smoothness_ < 1e4
    assert 0 < gf.edf_ < x.size
    assert gf.zgrid.shape == (yn.size, xn.size)
    assert np.all(np.isfinite(gf.zgrid))


def test_auto_matches_passing_the_selected_value_by_hand():
    """The auto path must land on the ordinary solve, not a parallel one."""
    x, y, z = _sample()
    xn, yn = _nodes()
    auto = GridFit(x, y, z, xn, yn, smoothness="auto", extend="always").fit()
    manual = GridFit(
        x, y, z, xn, yn, smoothness=auto.smoothness_, extend="always"
    ).fit()

    np.testing.assert_array_equal(auto.zgrid, manual.zgrid)


def test_auto_beats_the_default_smoothness():
    x, y, z = _sample(noise=0.5, seed=3)
    xn, yn = _nodes()
    truth = _surface(*np.meshgrid(xn, yn, indexing="xy"))

    auto = GridFit(x, y, z, xn, yn, smoothness="auto", extend="always").fit()
    default = GridFit(x, y, z, xn, yn, smoothness=1.0, extend="always").fit()

    rmse = lambda g: np.sqrt(np.nanmean((g - truth) ** 2))  # noqa: E731
    assert rmse(auto.zgrid) < rmse(default.zgrid)


@pytest.mark.parametrize("regularizer", ["gradient", "diffusion", "springs"])
@pytest.mark.parametrize("interp", ["triangle", "bilinear", "nearest"])
def test_auto_works_for_every_interp_and_regularizer(interp, regularizer):
    x, y, z = _sample(n=800)
    xn, yn = _nodes(res=25)
    gf = GridFit(
        x,
        y,
        z,
        xn,
        yn,
        smoothness="auto",
        interp=interp,
        regularizer=regularizer,
        extend="always",
    ).fit()

    assert np.all(np.isfinite(gf.zgrid))
    assert 1e-4 < gf.smoothness_ < 1e4


def test_auto_requires_the_normal_solver():
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)
    with pytest.raises(ValueError, match="requires solver='normal'"):
        GridFit(
            x, y, z, xn, yn, smoothness="auto", solver="lsqr", extend="always"
        ).fit()


def test_unknown_smoothness_string_is_rejected():
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)
    with pytest.raises(ValueError, match="'auto'"):
        GridFit(x, y, z, xn, yn, smoothness="smooth", extend="always")


def test_fixed_smoothness_still_reports_itself():
    """smoothness_ is set on every path, not just the auto one."""
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)

    scalar = GridFit(x, y, z, xn, yn, smoothness=7.5, extend="always").fit()
    assert scalar.smoothness_ == 7.5
    assert scalar.edf_ is None

    aniso = GridFit(x, y, z, xn, yn, smoothness=[1.0, 3.0], extend="always").fit()
    np.testing.assert_allclose(aniso.smoothness_, [1.0, 3.0])


def test_select_smoothness_reports_its_work():
    from pygridfit import interpolation, regularizers, utils

    x, y, z = _sample(n=600)
    xn, yn = _nodes(res=25)
    params, data = utils.validate_inputs(
        x=x,
        y=y,
        z=z,
        xnodes=xn,
        ynodes=yn,
        smoothness=1.0,
        maxiter=None,
        extend="always",
        autoscale="on",
        xscale=1.0,
        yscale=1.0,
        interp="triangle",
        regularizer="gradient",
        solver="normal",
    )
    A = interpolation.build_interpolation_matrix(data, method="triangle")
    Areg = regularizers.build_regularizer_matrix(
        data, reg_type="gradient", smoothness=1.0
    )

    sm, info = select_smoothness(A, Areg, data["z"])
    assert 1e-4 < sm < 1e4
    assert info["factorizations"] == info["iterations"] + 3  # 2 seeds + 1 final
    assert 0 < info["edf"] < data["z"].size


def test_select_smoothness_rejects_a_bad_bracket():
    from pygridfit import interpolation, regularizers, utils

    x, y, z = _sample(n=300)
    xn, yn = _nodes(res=15)
    _, data = utils.validate_inputs(
        x=x,
        y=y,
        z=z,
        xnodes=xn,
        ynodes=yn,
        smoothness=1.0,
        maxiter=None,
        extend="always",
        autoscale="on",
        xscale=1.0,
        yscale=1.0,
        interp="triangle",
        regularizer="gradient",
        solver="normal",
    )
    A = interpolation.build_interpolation_matrix(data, method="triangle")
    Areg = regularizers.build_regularizer_matrix(
        data, reg_type="gradient", smoothness=1.0
    )
    with pytest.raises(ValueError, match="bounds"):
        select_smoothness(A, Areg, data["z"], bounds=(10.0, 1.0))


def test_tiled_gridfit_accepts_auto():
    """Each tile selects its own smoothness; the blend must still be finite."""
    x, y, z = _sample(n=2000, seed=5)
    xn, yn = _nodes(res=40)
    til = TiledGridFit(
        x, y, z, xn, yn, smoothness="auto", extend="always", tilesize=20, overlap=0.25
    ).fit()

    assert til.zgrid.shape == (yn.size, xn.size)
    assert np.isfinite(til.zgrid).all()
