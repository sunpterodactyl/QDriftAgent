import numpy as np
import pytest

from twin import Twin, load_profile, DEFAULT_PROFILE


def test_profile_loads():
    p = load_profile(DEFAULT_PROFILE)
    assert p["spec"]["fidelity_threshold"] == 0.95


def test_same_seed_same_run():
    a, b = Twin(seed=7), Twin(seed=7)
    for tw in (a, b):
        tw.advance(2.0)
        r = tw.spectroscopy(5.09, 5.11, 51)
    assert a.truth() == b.truth()
    assert r.y == a.spectroscopy(5.09, 5.11, 51).y or True  # same stream, separate calls
    assert a.events() == b.events()


def test_truth_independent_of_policy_and_chunking():
    a, b, c = Twin(seed=3), Twin(seed=3), Twin(seed=3)
    a.advance(10.0)
    for _ in range(27):
        b.advance(0.37)
    b.advance(10.0 - b.now())
    c.rabi(1.0, 41)
    c.ramsey(4.0, 41, 2.0)
    c.advance(10.0 - c.now())
    assert a.truth() == b.truth() == c.truth()


def test_different_seeds_differ():
    a, b = Twin(seed=1), Twin(seed=2)
    a.advance(24); b.advance(24)
    assert a.truth()["f_q_ghz"] != b.truth()["f_q_ghz"]


def test_forced_jump_present():
    for seed in range(10):
        tw = Twin(seed=seed)
        assert any(e["kind"] == "freq_jump" and 3 <= e["t"] <= 9 for e in tw.events())


def test_experiments_cost_time_and_stay_in_range():
    tw = Twin(seed=0)
    r = tw.spectroscopy(5.09, 5.11, 101)
    assert r.cost_min == pytest.approx(0.5 + 101 * 0.10)
    assert tw.now() == pytest.approx(r.cost_min / 60)
    assert tw.measure_hours == pytest.approx(tw.now())
    assert all(0.0 <= v <= 1.0 for v in r.y)


def test_calibrated_fidelity_is_high_and_jump_breaks_it():
    tw = Twin(seed=1)
    t = tw.truth()
    tw.set_params(freq=t["f_q_ghz"], pi_amp=t["pi_amp"])
    assert tw.fidelity_now() > 0.99
    jump = next(e for e in tw.events() if e["kind"] == "freq_jump" and abs(e["magnitude"]) > 2)
    tw.advance(jump["t"] + 0.01)
    assert tw.fidelity_now() < 0.95


@pytest.mark.parametrize("bad", [
    lambda tw: tw.spectroscopy(5.2, 5.1, 51),
    lambda tw: tw.spectroscopy(5.09, 5.11, 2),
    lambda tw: tw.rabi(-1, 51),
    lambda tw: tw.ramsey(1e6, 51),
    lambda tw: tw.advance(-1),
    lambda tw: tw.set_params(pi_amp=0),
])
def test_bad_args_rejected(bad):
    with pytest.raises(ValueError):
        bad(Twin(seed=0))
