import warnings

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


def _matrices(n=600, res=25):
    """A, Areg and z as GridFit.fit builds them, for the bare select_smoothness."""
    from pygridfit import interpolation, regularizers, utils

    x, y, z = _sample(n=n)
    xn, yn = _nodes(res=res)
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
    return A, Areg, data["z"]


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

    rmse = lambda g: np.sqrt(np.nanmean((g - truth) ** 2))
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
    A, Areg, z = _matrices()

    sm, info = select_smoothness(A, Areg, z)
    assert 1e-4 < sm < 1e4
    assert info["factorizations"] == info["iterations"] + 3  # 2 seeds + 1 final
    assert 0 < info["edf"] < z.size
    assert info["at_bound"] is None


def test_select_smoothness_rejects_a_bad_bracket():
    A, Areg, z = _matrices(n=300, res=15)
    with pytest.raises(ValueError, match="bounds"):
        select_smoothness(A, Areg, z, bounds=(10.0, 1.0))


@pytest.mark.parametrize(
    ("bounds", "end"),
    [((1e3, 1e6), "lower"), ((1e-9, 1e-6), "upper")],
)
def test_a_bracket_with_no_minimum_in_it_says_so(bounds, end):
    """The edge of the search is not a selection, and must not read as one."""
    A, Areg, z = _matrices()

    with pytest.warns(UserWarning, match="no minimum inside bounds"):
        sm, info = select_smoothness(A, Areg, z, bounds=bounds)

    assert info["at_bound"] == end
    # It is the bracket end that came back, not a property of the data: move
    # the bracket and the answer follows it.
    edge = bounds[0] if end == "lower" else bounds[1]
    assert sm == pytest.approx(edge, rel=0.6)


def test_an_interior_minimum_warns_about_nothing():
    A, Areg, z = _matrices()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_smoothness(A, Areg, z)


def test_gamma_reaches_the_selector_and_smooths_more():
    """gamma is the one knob on the selection, so it has to be steerable."""
    x, y, z = _sample(noise=0.5, seed=3)
    xn, yn = _nodes()

    default = GridFit(x, y, z, xn, yn, smoothness="auto", extend="always").fit()
    heavy = GridFit(
        x, y, z, xn, yn, smoothness="auto", extend="always", gamma=3.0
    ).fit()

    assert heavy.smoothness_ > default.smoothness_
    assert heavy.edf_ < default.edf_
    # Explicitly asking for the default must not take a different path.
    same = GridFit(x, y, z, xn, yn, smoothness="auto", extend="always", gamma=1.2).fit()
    assert same.smoothness_ == default.smoothness_


@pytest.mark.parametrize("smoothness", [1.0, [1.0, 3.0]])
def test_gamma_at_a_fixed_smoothness_is_an_error_not_a_no_op(smoothness):
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)
    with pytest.raises(ValueError, match="no meaning at a fixed smoothness"):
        GridFit(x, y, z, xn, yn, smoothness=smoothness, extend="always", gamma=2.0)


@pytest.mark.parametrize("gamma", [0.0, -1.0, np.inf, np.nan])
def test_gamma_must_be_positive_and_finite(gamma):
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)
    with pytest.raises(ValueError, match="gamma must be"):
        GridFit(x, y, z, xn, yn, smoothness="auto", extend="always", gamma=gamma)


def test_tiled_gridfit_forwards_gamma_to_each_tile():
    x, y, z = _sample(n=2000, seed=5)
    xn, yn = _nodes(res=40)
    kw = {
        "smoothness": "auto",
        "extend": "always",
        "tilesize": 20,
        "overlap": 0.25,
    }
    default = TiledGridFit(x, y, z, xn, yn, **kw).fit()
    heavy = TiledGridFit(x, y, z, xn, yn, gamma=4.0, **kw).fit()

    assert np.isfinite(heavy.zgrid).all()
    # Every tile selected under a heavier criterion, so the blend is smoother.
    rough = lambda g: np.abs(np.diff(g, axis=1)).mean()
    assert rough(heavy.zgrid) < rough(default.zgrid)


def test_tiled_gridfit_accepts_auto():
    """Each tile selects its own smoothness; the blend must still be finite."""
    x, y, z = _sample(n=2000, seed=5)
    xn, yn = _nodes(res=40)
    til = TiledGridFit(
        x, y, z, xn, yn, smoothness="auto", extend="always", tilesize=20, overlap=0.25
    ).fit()

    assert til.zgrid.shape == (yn.size, xn.size)
    assert np.isfinite(til.zgrid).all()


def test_score_rejects_a_denominator_buried_in_probe_noise():
    """A positive denominator is not enough: it has to be bigger than its own error.

    Where the fit interpolates, ``edf`` approaches ``n`` and ``n - gamma * edf``
    becomes a difference of nearly equal numbers, far smaller than the spread of
    the probes it was built from. The score there is set by which way the probe
    error happened to fall, so it is not a score at all.
    """
    from pygridfit.autosmooth import _Scorer

    A, Areg, z = _matrices(n=200, res=50)  # 2500 nodes to 200 points
    scorer = _Scorer(A, Areg, z, n_probe=8, seed=0, gamma=1.0)

    gcv, _, edf = scorer.score(1e-4)

    # The naive guard passes -- this is the case that used to slip through.
    assert scorer.n - scorer.gamma * edf > 0
    assert gcv == np.inf


def test_score_still_scores_when_the_denominator_clears_its_error():
    """The guard must not fire where the estimate is usable, or nothing selects."""
    from pygridfit.autosmooth import _Scorer

    A, Areg, z = _matrices()
    scorer = _Scorer(A, Areg, z, n_probe=8, seed=0, gamma=1.2)

    gcv, beta, edf = scorer.score(1.0)

    assert np.isfinite(gcv) and gcv > 0
    resid = z - A @ beta
    denom = scorer.n - scorer.gamma * edf
    assert gcv == pytest.approx(
        scorer.n * float(resid @ resid) / (denom * denom), rel=1e-12
    )


def test_selection_is_seed_stable_into_the_interpolating_fit():
    """A bracket reaching the interpolating fit must not make the answer a coin flip.

    With the bracket floor deep enough that the search evaluates where the fit
    interpolates, an unguarded score hands that floor a spuriously tiny value
    whenever the probe error falls one way, and the selection jumps orders of
    magnitude between seeds.
    """
    A, Areg, z = _matrices(n=200, res=50)

    picks = []
    for seed in range(6):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sm, _ = select_smoothness(
                A, Areg, z, gamma=1.0, seed=seed, bounds=(1e-6, 1e-1)
            )
        picks.append(sm)

    assert max(picks) / min(picks) < 1.05


def test_exact_edf_matches_a_dense_trace():
    """The selected inverse must give the same tr(M^-1 A'A) a dense inverse does."""
    from pygridfit.autosmooth import _lambda_scale, _Scorer

    A, Areg, z = _matrices(n=300, res=15)
    scorer = _Scorer(A, Areg, z, n_probe=8, seed=0, gamma=1.2, exact_edf=True)

    smoothness = 2.0
    _, _, edf = scorer.score(smoothness)

    lam = smoothness * _lambda_scale(A, Areg)
    M = np.asarray((A.T @ A + lam * lam * (Areg.T @ Areg)).todense())
    AtA = np.asarray((A.T @ A).todense())
    assert edf == pytest.approx(float(np.trace(np.linalg.inv(M) @ AtA)), rel=1e-10)


def test_exact_edf_does_not_move_with_the_probe_seed():
    """An exact trace has no seed, so neither does the selection it drives."""
    A, Areg, z = _matrices()

    picks = [select_smoothness(A, Areg, z, seed=s, exact_edf=True) for s in range(4)]
    assert {sm for sm, _ in picks} == {picks[0][0]}
    assert {info["edf"] for _, info in picks} == {picks[0][1]["edf"]}


def test_exact_edf_ignores_the_probe_count_too():
    A, Areg, z = _matrices()

    one, _ = select_smoothness(A, Areg, z, n_probe=1, exact_edf=True)
    many, _ = select_smoothness(A, Areg, z, n_probe=32, exact_edf=True)
    assert one == many


def test_exact_edf_rejects_the_bracket_floor_at_gamma_one():
    """At gamma=1 the floor is only competitive when the trace is estimated.

    RSS and the denominator both vanish where the fit interpolates, but RSS
    goes as the square, so the ratio tends to a finite plateau the interior
    minimum beats. Probe error in the denominator is what turns that plateau
    into a spuriously small score.
    """
    from pygridfit.autosmooth import _Scorer

    A, Areg, z = _matrices(n=700, res=60)
    scorer = _Scorer(A, Areg, z, n_probe=8, seed=0, gamma=1.0, exact_edf=True)

    floor, _, edf_floor = scorer.score(1e-4)  # the default bounds[0]
    interior, _, _ = scorer.score(10.0)

    assert edf_floor < scorer.n  # the trace never reaches n
    assert np.isfinite(floor) and floor > interior


def test_exact_edf_finds_an_interior_minimum_at_gamma_one():
    """The selection at gamma=1 is what the exact trace is for.

    Under probes the score at the interpolating end is set by their error, the
    search runs onto bounds[0] and the answer tracks the bracket.
    """
    A, Areg, z = _matrices(n=700, res=60)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # at_bound would warn
        sm, info = select_smoothness(A, Areg, z, gamma=1.0, exact_edf=True)

    assert info["at_bound"] is None
    assert 1e-4 < sm < 1e4


@pytest.mark.parametrize("smoothness", [1.0, [1.0, 3.0]])
def test_exact_edf_at_a_fixed_smoothness_is_an_error_not_a_no_op(smoothness):
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)
    with pytest.raises(ValueError, match="no meaning at a fixed smoothness"):
        GridFit(x, y, z, xn, yn, smoothness=smoothness, extend="always", exact_edf=True)


def test_exact_edf_reaches_the_selector_through_gridfit():
    x, y, z = _sample(n=400)
    xn, yn = _nodes(res=20)

    gf = GridFit(
        x, y, z, xn, yn, smoothness="auto", extend="always", exact_edf=True
    ).fit()
    bare, info = select_smoothness(
        *_matrices_from(x, y, z, xn, yn), exact_edf=True, gamma=1.2
    )

    assert gf.smoothness_ == bare
    assert gf.edf_ == info["edf"]


def _matrices_from(x, y, z, xn, yn):
    """A, Areg and z for an already-sampled dataset."""
    from pygridfit import interpolation, regularizers, utils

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
    return A, Areg, data["z"]
