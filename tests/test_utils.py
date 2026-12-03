import numpy as np
import pytest

from pygridfit.utils import check_params, validate_inputs


def test_check_params_happy_path():
    """
    Test a valid, representative set of parameters.
    """
    smoothness = [1.0, 2.0]
    extend = "warn"  # valid abbreviation for "warning"
    interpolation = "tri"  # valid abbreviation for "triangle"
    regularizer = "lapl"  # valid abbreviation for "laplacian" => becomes "diffusion"
    solver = "norm"  # => becomes "normal"
    tilesize = 100
    overlap = 0.3

    (
        final_smoothness,
        final_extend,
        final_interp,
        final_reg,
        final_solver,
        final_tilesize,
        final_overlap,
    ) = check_params(
        smoothness, extend, interpolation, regularizer, solver, tilesize, overlap
    )

    # Assertions
    assert np.allclose(final_smoothness, np.array([1.0, 2.0]))
    assert final_extend == "warning"  # 'warn' -> 'warning'
    assert final_interp == "triangle"  # 'tri' -> 'triangle'
    assert final_reg == "diffusion"  # 'lapl' -> 'diffusion'
    assert final_solver == "normal"  # '\\' -> 'backslash'
    assert final_tilesize == 100
    assert final_overlap == 0.3


def test_check_params_smoothness_scalar():
    """
    Smoothness = scalar float > 0
    """
    (smooth, *_) = check_params(2.0, "never", "bilinear", "springs", "lsqr", None, None)
    assert smooth == 2.0


def test_check_params_smoothness_none_defaults_to_1():
    """
    If smoothness is None, it should default to 1.0
    """
    (smooth, *_) = check_params(
        None, "never", "bilinear", "springs", "lsqr", None, None
    )
    assert smooth == 1.0


@pytest.mark.parametrize("invalid_smoothness", [-1, 0])
def test_check_params_smoothness_invalid_scalar(invalid_smoothness):
    """
    Negative or zero scalar => 'Smoothness must be positive.'
    """
    with pytest.raises(ValueError, match="Smoothness must be positive"):
        check_params(
            smoothness=invalid_smoothness,
            extend="warning",
            interp="triangle",
            regularizer="gradient",
            solver="normal",
        )


@pytest.mark.parametrize("invalid_smoothness", [[1.0, -2], [1.0, 2.0, 3.0]])
def test_check_params_smoothness_invalid_array(invalid_smoothness):
    """
    Any negative or zero in the array, or length > 2 =>
    'Smoothness must be a positive scalar or 2-element vector.'
    """
    with pytest.raises(
        ValueError, match="Smoothness must be a positive scalar or 2-element vector"
    ):
        check_params(
            smoothness=invalid_smoothness,
            extend="warning",
            interp="triangle",
            regularizer="gradient",
            solver="normal",
        )


def test_check_params_extend_invalid():
    """
    'foobar' is not a valid partial match => ValueError
    """
    with pytest.raises(ValueError, match="Invalid extend option: foobar"):
        check_params(1.0, "foobar", "triangle", "gradient", "normal")


@pytest.mark.parametrize("val", [2.9999, -10, 0])
def test_check_params_tilesize_invalid(val):
    """
    tilesize <3 => ValueError (unless inf)
    """
    with pytest.raises(ValueError, match="Tilesize must be >= 3 or inf"):
        check_params(1.0, "never", "bilinear", "diffusion", "normal", val, 0.2)


def test_check_params_tilesize_ok_inf():
    """
    tilesize=None => inf => pass
    """
    *_, final_tilesize, _ = check_params(
        1.0, "never", "bilinear", "diffusion", "normal"
    )
    assert final_tilesize == float("inf")


def test_check_params_overlap_default():
    """
    overlap=None => default 0.20
    """
    *_, final_tilesize, final_overlap = check_params(
        1.0, "never", "bilinear", "diffusion", "normal", 200, None
    )
    assert final_tilesize == 200
    assert final_overlap == 0.20


@pytest.mark.parametrize("bad_overlap", [-0.01, 0.51, 10])
def test_check_params_overlap_out_of_bounds(bad_overlap):
    with pytest.raises(ValueError, match="Overlap must be between 0 and 0.5"):
        check_params(1.0, "never", "triangle", "gradient", "normal", 100, bad_overlap)


def test_check_params_solver_symmlq_not_supported():
    with pytest.raises(ValueError, match="Invalid solver option: symmlq"):
        check_params(1.0, "never", "triangle", "gradient", "symmlq")


# -----------------------------------------------------------------------------------
#                         validate_inputs tests
# -----------------------------------------------------------------------------------


def test_validate_inputs_happy_path():
    """
    Provide a valid set of x,y,z, plus integer xnodes,ynodes => check shape & defaults
    """
    x = np.linspace(0, 10, 50)
    y = np.linspace(5, 15, 50)
    z = np.linspace(-2, 2, 50)
    # Mark a few NaNs
    x[3] = np.nan
    y[10] = np.nan
    z[20] = np.nan

    params, data = validate_inputs(
        x,
        y,
        z,
        xnodes=5,
        ynodes=5,
        smoothness=1.5,
        maxiter=None,
        extend="warning",
        autoscale="on",
        xscale=1.0,
        yscale=1.0,
        interp="triangle",
        regularizer="gradient",
        solver="normal",
    )
    # Check that the 3 nans were removed
    # => final length is 47
    assert len(data["x"]) == 47
    assert len(data["y"]) == 47
    assert len(data["z"]) == 47

    assert data["nx"] == 5
    assert data["ny"] == 5
    assert data["ngrid"] == 25
    # autoscale => xscale, yscale are set to average spacing
    assert params["autoscale"] == "off"
    assert data["xscale"] == pytest.approx(
        (data["xnodes"][1:] - data["xnodes"][:-1]).mean()
    )
    assert data["yscale"] == pytest.approx(
        (data["ynodes"][1:] - data["ynodes"][:-1]).mean()
    )

    # Check maxiter => default = min(10000, ngrid)
    assert params["maxiter"] == 25


def test_validate_inputs_arrays_xnodes_ynodes():
    """
    If xnodes, ynodes are actual arrays, no changes except possibly extends if data is out of range
    """
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 6, 8, 10]
    z = [-1, 0, 1, 2, 3]
    xnodes = np.array([0.0, 2.5, 5.0])
    ynodes = np.array([1.0, 5.5, 11.0])

    params, data = validate_inputs(
        x,
        y,
        z,
        xnodes=xnodes,
        ynodes=ynodes,
        smoothness=1.0,
        maxiter=10,
        extend="always",
        autoscale="off",
        xscale=1.0,
        yscale=1.0,
        interp="bilinear",
        regularizer="diffusion",
        solver="normal",
    )
    # Because extend="always", the min x < node_array[0], so node_array[0] => 1.0
    # Actually data’s min x=1, which is > original node_array[0]=0 => no extension needed on the low side
    # But data’s max x=5 => within node_array[-1]=5 => no extension needed
    # y data => min=2 => node_array[0]=1 => no extension needed
    # max=10 => node_array[-1]=11 => no extension needed

    # So we expect no changes. Let's verify
    assert np.allclose(data["xnodes"], xnodes)
    assert np.allclose(data["ynodes"], ynodes)
    assert data["dx"] == pytest.approx([2.5, 2.5])
    assert data["dy"] == pytest.approx([4.5, 5.5])
    assert data["nx"] == 3
    assert data["ny"] == 3
    assert data["ngrid"] == 9
    assert params["maxiter"] == 10
    assert params["autoscale"] == "off"
    assert data["xscale"] == 1.0


def test_validate_inputs_extends_nodes_when_requested():
    x = np.array([-0.4, 0.2, 0.8])
    y = np.array([0.2, 0.7, 1.2])
    z = np.array([1.0, 2.0, 3.0])
    xnodes = np.array([0.0, 0.5, 1.0])
    ynodes = np.array([0.0, 0.5, 1.0])

    _, data = validate_inputs(
        x,
        y,
        z,
        xnodes=xnodes,
        ynodes=ynodes,
        smoothness=1.0,
        maxiter=None,
        extend="always",
        autoscale="off",
        xscale=1.0,
        yscale=1.0,
        interp="triangle",
        regularizer="gradient",
        solver="normal",
    )

    assert data["xnodes"][0] == pytest.approx(-0.4)
    assert data["ynodes"][-1] == pytest.approx(1.2)


def test_validate_inputs_bad_nodes():
    """
    xnodes or ynodes non-monotonic => ValueError
    """
    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 10)
    z = np.linspace(-1, 1, 10)
    xnodes = [0, 3, 2]  # not strictly increasing
    with pytest.raises(ValueError, match="must be strictly increasing"):
        validate_inputs(
            x,
            y,
            z,
            xnodes=xnodes,
            ynodes=3,
            smoothness=1.0,
            maxiter=None,
            extend="warning",
            autoscale="off",
            xscale=1.0,
            yscale=1.0,
            interp="triangle",
            regularizer="gradient",
            solver="normal",
        )


def test_validate_inputs_insufficient_points():
    """
    if after removing NaNs, fewer than 3 points => ValueError
    """
    x = [1, 2, np.nan]
    y = [5, 6, np.nan]
    z = [10, 11, np.nan]
    with pytest.raises(ValueError, match="Insufficient data"):
        validate_inputs(
            x,
            y,
            z,
            xnodes=3,
            ynodes=3,
            smoothness=1.0,
            maxiter=10,
            extend="warning",
            autoscale="off",
            xscale=1.0,
            yscale=1.0,
            interp="bilinear",
            regularizer="gradient",
            solver="normal",
        )


def test_validate_inputs_does_not_mutate_caller_nodes():
    """Extending the boundary must not write through to the caller's arrays.

    `maybe_extend` pushes the first/last node out to cover data lying outside
    them. It used to do that to the very array the caller passed in, so a
    variable holding the intended grid silently stopped describing it.
    """
    # data overruns the nodes on both sides, on both axes
    x = np.array([-2.0, 1.0, 3.0, 12.5])
    y = np.array([-1.5, 2.0, 4.0, 9.25])
    z = np.array([0.0, 1.0, 2.0, 3.0])
    xnodes = np.arange(0.0, 10.0)
    ynodes = np.arange(0.0, 8.0)
    xnodes_before, ynodes_before = xnodes.copy(), ynodes.copy()

    _, data = validate_inputs(
        x,
        y,
        z,
        xnodes=xnodes,
        ynodes=ynodes,
        smoothness=1.0,
        maxiter=10,
        extend="always",
        autoscale="off",
        xscale=1.0,
        yscale=1.0,
        interp="bilinear",
        regularizer="gradient",
        solver="normal",
    )

    assert np.array_equal(xnodes, xnodes_before), "xnodes was mutated in place"
    assert np.array_equal(ynodes, ynodes_before), "ynodes was mutated in place"

    # the extension still happened -- it is reported through the returned data
    assert data["xnodes"][0] == x.min()
    assert data["xnodes"][-1] == x.max()
    assert data["ynodes"][0] == y.min()
    assert data["ynodes"][-1] == y.max()


def test_validate_inputs_accepts_int_and_list_nodes():
    """A non-float64 or non-array input must still reach the same result."""
    x = np.array([0.5, 3.0, 7.0, 9.5])
    y = np.array([0.5, 2.0, 5.0, 7.5])
    z = np.array([0.0, 1.0, 2.0, 3.0])

    results = []
    for nodes in (np.arange(0, 11, dtype=np.int64), list(range(11))):
        _, data = validate_inputs(
            x,
            y,
            z,
            xnodes=nodes,
            ynodes=np.arange(0.0, 9.0),
            smoothness=1.0,
            maxiter=10,
            extend="always",
            autoscale="off",
            xscale=1.0,
            yscale=1.0,
            interp="bilinear",
            regularizer="gradient",
            solver="normal",
        )
        results.append(data["xnodes"])
    assert np.allclose(results[0], results[1])
    assert results[0].dtype == np.float64


def _validate(x, y, z, extend, nodes=(0.0, 0.5, 1.0)):
    return validate_inputs(
        x,
        y,
        z,
        xnodes=np.array(nodes),
        ynodes=np.array(nodes),
        smoothness=1.0,
        maxiter=None,
        extend=extend,
        autoscale="off",
        xscale=1.0,
        yscale=1.0,
        interp="triangle",
        regularizer="gradient",
        solver="normal",
    )


def test_validate_inputs_drop_discards_outside_points():
    x = np.array([-0.4, 0.2, 0.8, 0.5, 0.3, 1.0])
    y = np.array([0.2, 0.7, 1.2, 0.5, 0.0, 1.0])
    z = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    _, data = _validate(x, y, z, "drop")

    # Nodes untouched; points on the boundary are kept.
    assert np.array_equal(data["xnodes"], [0.0, 0.5, 1.0])
    assert np.array_equal(data["ynodes"], [0.0, 0.5, 1.0])
    assert np.array_equal(data["x"], [0.2, 0.5, 0.3, 1.0])
    assert np.array_equal(data["y"], [0.7, 0.5, 0.0, 1.0])
    assert np.array_equal(data["z"], [2.0, 4.0, 5.0, 6.0])
    assert len(data["tx"]) == len(data["ind"]) == 4


def test_validate_inputs_drop_too_few_left():
    x = np.array([-1.0, 2.0, 0.5, 0.2])
    y = np.array([0.5, 0.5, 3.0, 0.2])
    z = np.ones(4)
    with pytest.raises(ValueError, match="extend='drop' left 1 point"):
        _validate(x, y, z, "drop")


def test_validate_inputs_clamp_moves_points_to_boundary():
    x = np.array([0.5, -0.4, 1.3, 0.2])
    y = np.array([1.2, -2.0, 0.4, 0.2])
    z = np.array([1.0, 2.0, 3.0, 4.0])

    _, data = _validate(x, y, z, "clamp")

    assert np.array_equal(data["xnodes"], [0.0, 0.5, 1.0])
    assert np.array_equal(data["ynodes"], [0.0, 0.5, 1.0])
    assert np.array_equal(data["x"], [0.5, 0.0, 1.0, 0.2])
    assert np.array_equal(data["y"], [1.0, 0.0, 0.4, 0.2])
    assert np.array_equal(data["z"], z)
    # Interpolation weights stay inside their cells.
    assert np.all((data["tx"] >= 0) & (data["tx"] <= 1))
    assert np.all((data["ty"] >= 0) & (data["ty"] <= 1))


def test_validate_inputs_caller_arrays_untouched_by_clamp():
    x = np.array([0.5, -0.4, 1.3, 0.2])
    y = np.array([1.2, -2.0, 0.4, 0.2])
    x0, y0 = x.copy(), y.copy()
    _validate(x, y, np.ones(4), "clamp")
    assert np.array_equal(x, x0) and np.array_equal(y, y0)
