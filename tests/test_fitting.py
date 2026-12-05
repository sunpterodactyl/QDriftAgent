import numpy as np
import pytest

import fitting
from twin import Twin


@pytest.mark.parametrize("seed", range(5))
def test_full_pass_recovers_truth(seed):
    tw = Twin(seed=seed)
    tw.advance(1.0)
    c = tw.params()["freq_ghz"]
    r = tw.spectroscopy(c - 0.005, c + 0.005, 101)
    f = fitting.fit("lorentzian", r.x, r.y)
    assert f["ok"], f["message"]
    assert abs(f["params"]["f0"] - tw.truth_at(r.sim_time)["f_q_ghz"]) < 0.1e-3  # < 100 kHz
    tw.set_params(freq=f["params"]["f0"])

    r = tw.rabi(1.2, 61)
    f = fitting.fit("rabi", r.x, r.y)
    assert f["ok"], f["message"]
    assert f["params"]["pi_amp"] == pytest.approx(tw.truth_at(r.sim_time)["pi_amp"], rel=0.03)
    tw.set_params(pi_amp=f["params"]["pi_amp"])

    r = tw.ramsey(4.0, 81, 2.0)
    f = fitting.fit("ramsey", r.x, r.y)
    assert f["ok"], f["message"]
    true_fringe = 2.0 + (tw.truth_at(r.sim_time)["f_q_ghz"] - r.params["drive_freq_ghz"]) * 1e3
    assert f["params"]["freq"] == pytest.approx(true_fringe, abs=0.03)


def test_noise_only_is_flagged():
    rng = np.random.default_rng(0)
    x = np.linspace(5.0, 5.01, 101)
    y = rng.binomial(400, 0.03, x.size) / 400
    assert not fitting.fit("lorentzian", x, y)["ok"]


def test_rabi_beyond_sweep_flagged():
    x = np.linspace(0, 0.2, 41)
    y = fitting.rabi_curve(x, 0.5, 0.9, 0.02)
    assert not fitting.fit("rabi", x, y)["ok"]


def test_unknown_model():
    with pytest.raises(ValueError):
        fitting.fit("gaussian", [0, 1], [0, 1])
