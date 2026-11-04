import math

from col864_eval.passk import pass_at_k, pass_at_k_curve


def test_all_correct_and_none_correct():
    assert pass_at_k(64, 64, 1) == 1.0
    assert pass_at_k(64, 0, 64) == 0.0
    assert pass_at_k(64, 0, 1) == 0.0


def test_matches_binomial_ratio():
    # 1 - C(2, 2) / C(4, 2) = 5/6
    assert math.isclose(pass_at_k(4, 2, 2), 5 / 6)
    assert math.isclose(pass_at_k(4, 1, 1), 0.25)


def test_curve_mean():
    curve = pass_at_k_curve([4, 0], n=4, ks=[1])
    assert math.isclose(curve[1], 0.5)
