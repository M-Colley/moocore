# ruff: noqa: D100
import numpy as np
import pytest
from numpy.testing import (
    assert_array_equal,
)

import moocore


def test_bug27():
    """Invalid output of is_nondominated() with single-objective inputs."""
    x = np.array([[0.5], [0.6], [0.3], [0.1], [0.0], [0.9], [0.0]])

    assert_array_equal(
        moocore.is_nondominated(x),
        [False, False, False, False, True, False, False],
    )
    assert_array_equal(
        moocore.is_nondominated(x.tolist()),
        [False, False, False, False, True, False, False],
    )
    assert_array_equal(
        moocore.is_nondominated(x, keep_weakly=True),
        [False, False, False, False, True, False, True],
    )
    assert_array_equal(
        moocore.is_nondominated(x.tolist(), keep_weakly=True),
        [False, False, False, False, True, False, True],
    )

    assert_array_equal(
        moocore.is_nondominated(x, maximise=True),
        [False, False, False, False, False, True, False],
    )
    assert_array_equal(
        moocore.is_nondominated(x.tolist(), maximise=True),
        [False, False, False, False, False, True, False],
    )
    assert_array_equal(
        moocore.is_nondominated(x, keep_weakly=True, maximise=True),
        [False, False, False, False, False, True, False],
    )
    assert_array_equal(
        moocore.is_nondominated(x.tolist(), keep_weakly=True, maximise=True),
        [False, False, False, False, False, True, False],
    )


def test_bug29():
    """Invalid output of pareto_rank() with single-objective inputs."""
    x = [[0.2], [0.1], [0.2], [0.5], [0.3]]
    assert_array_equal(moocore.pareto_rank(x), [1, 0, 1, 3, 2])
    assert_array_equal(moocore.pareto_rank(x, maximise=True), [2, 3, 2, 0, 1])


def test_bug38():
    """Unexpected behavior of is_nondominated with 4+ objectives."""
    x = np.array([[0, 0, 0, 0], [1, 1, 1, 1]])
    assert_array_equal(
        moocore.is_nondominated(x, maximise=[False, True, True, True]),
        [True, True],
    )
    assert_array_equal(
        moocore.is_nondominated(x, maximise=[True, False, True, True]),
        [True, True],
    )
    assert_array_equal(
        moocore.is_nondominated(x, maximise=[True, True, False, True]),
        [True, True],
    )
    assert_array_equal(
        moocore.is_nondominated(x, maximise=[True, True, True, False]),
        [True, True],
    )
    assert_array_equal(
        moocore.is_nondominated(x, maximise=False), [True, False]
    )
    assert_array_equal(moocore.is_nondominated(x, maximise=True), [False, True])


@pytest.mark.parametrize(
    "points, sets",
    [
        ([[1, 4], [3, 3], [4, 1], [2, 2]], [1, 2, 1, 2]),
        ([[7, 2], [4, 6], [8, 1], [3, 8], [1, 9], [5, 4]], [3, 2, 1, 2, 3, 1]),
        (
            [[8, 1, 7], [6, 5, 5], [4, 9, 1], [6, 6, 1], [3, 6, 4], [2, 5, 6]],
            [2, 2, 1, 2, 1, 1],
        ),
    ],
)
def test_sets_not_contiguous(points, sets):
    """eaf() assumed that the rows of each set were contiguous."""
    points, sets = np.array(points), np.array(sets)
    order = sets.argsort(stable=True)
    grouped = points[order], sets[order]
    ref = np.full(points.shape[1], 10)

    assert_array_equal(moocore.eaf(points, sets), moocore.eaf(*grouped))

    res = moocore.vorob_t(points, sets, ref=ref)
    expected = moocore.vorob_t(*grouped, ref=ref)
    assert res.threshold == expected.threshold
    assert res.avg_hyp == pytest.approx(expected.avg_hyp)
    assert_array_equal(res.ve, expected.ve)

    assert moocore.vorob_dev(points, sets, ref=ref) == pytest.approx(
        moocore.vorob_dev(*grouped, ref=ref)
    )
