"""Faults scenario, decisions, diagnosis metrics and the tool-call event bus."""
import pytest

import agent
import fitting
import memory
import runner
import score
import tools
from agent import ModelTurn
from bus import EventBus
from tools import Context, ToolError, dispatch, validate_args
from twin import Event, load_profile, make_twin
from runner import PROFILES_DIR

FAULTS = load_profile(PROFILES_DIR / "superconducting_faults.yaml")


def _event(tw, kind, t_min=0.0):
    return next(e for e in tw.events() if e["kind"] == kind and e["t"] >= t_min)


def test_base_profile_events_unchanged():
    # The committed single-qubit benchmark must stay reproducible.
    ev = make_twin(None, 1).events()
    assert {e["kind"] for e in ev} <= {"freq_jump", "t1_drop"}
    assert ev[0]["kind"] == "freq_jump" and ev[0]["t"] == pytest.approx(7.316986368461469)


def test_every_faults_seed_has_each_fault_in_its_window():
    for seed in range(6):
        ev = make_twin(FAULTS, seed).events()
        assert any(e["kind"] == "noise_burst" and 10 <= e["t"] <= 14 for e in ev)
        assert any(e["kind"] == "readout_drift" and 17 <= e["t"] <= 21 for e in ev)
        assert any(e["kind"] == "tls_defect" and 25 <= e["t"] <= 31 for e in ev)


def test_noise_burst_reverts_by_itself():
    tw = make_twin(FAULTS, 1)
    b = _event(tw, "noise_burst", 10)
    tw.advance(b["t"] - 0.05)
    tr = tw.truth()
    tw.set_params(freq=tr["f_q_ghz"], pi_amp=tr["pi_amp"])
    tw.advance(0.1)
    assert tw.fidelity_now() < 0.95
    tw.advance(b["duration_h"] + 0.05)
    assert tw.fidelity_now() > 0.98


def test_readout_drift_fools_quick_check_but_not_readout_check():
    tw = make_twin(FAULTS, 1)
    r = _event(tw, "readout_drift", 17)
    tw.advance(r["t"] + 0.1)
    tr = tw.truth()
    tw.set_params(freq=tr["f_q_ghz"], pi_amp=tr["pi_amp"])
    assert tw.fidelity_now() > 0.99                       # the qubit is fine
    assert tw.quick_check().y[0] < 0.9                    # ...but reads like it is not
    assert tw.readout_check().y[0] > 0.045                # nominal p1_given_0 is 0.02


def test_tls_caps_fidelity_and_flux_restores_it():
    tw = make_twin(FAULTS, 1)
    e = _event(tw, "tls_defect", 25)
    tw.advance(e["t"] + 0.3)
    tr = tw.truth()
    assert len(tr["states"]) == 2
    best = max(tr["states"], key=lambda s: s[1])
    tw.set_params(freq=best[0], pi_amp=tr["pi_amp"] / best[1] ** 0.5)
    assert tw.fidelity_now() < 0.9                        # recalibrating cannot fix it
    tw.set_params(flux=8.0)
    tr = tw.truth()
    best = max(tr["states"], key=lambda s: s[1])
    tw.set_params(freq=best[0], pi_amp=tr["pi_amp"] / best[1] ** 0.5)
    assert tw.fidelity_now() > 0.95


def test_double_lorentzian_resolves_split_and_rejects_single_line():
    tw = make_twin(FAULTS, 1)
    e = _event(tw, "tls_defect", 25)
    tw.advance(e["t"] + 0.3)
    states = sorted(f for f, _ in tw.truth()["states"])
    c = sum(states) / 2
    r = tw.spectroscopy(c - 0.006, c + 0.006, 161)
    single, double = fitting.fit("lorentzian", r.x, r.y), fitting.fit("double_lorentzian", r.x, r.y)
    assert double["ok"] and double["residual"] < 0.75 * single["residual"]
    assert double["params"]["f1"] == pytest.approx(states[0], abs=3e-4)
    assert double["params"]["f2"] == pytest.approx(states[1], abs=3e-4)
    tw2 = make_twin(FAULTS, 1)
    tw2.advance(5.0)
    c = tw2.truth()["f_q_ghz"]
    r = tw2.spectroscopy(c - 0.005, c + 0.005, 121)
    assert not fitting.fit("double_lorentzian", r.x, r.y)["ok"]


# ---------------------------------------------------------------- tools

def _ctx(profile=FAULTS, seed=1, hours=6.0):
    tw = make_twin(profile, seed)
    return Context(twin=tw, log=memory.RunLog("t", "test", seed, persist=False), notebook=memory.Notebook(),
                   run_id="t", method="test", seed=seed, hours=hours)


@pytest.mark.parametrize("args", [
    {"observation": "x", "hypothesis": "gremlins", "confidence": 0.5, "plan": "p"},
    {"observation": "x", "hypothesis": "healthy", "confidence": 1.5, "plan": "p"},
    {"observation": "", "hypothesis": "healthy", "confidence": 0.5, "plan": "p"},
    {"observation": "x", "hypothesis": "healthy", "confidence": 0.5, "plan": "p", "expect_p1_min": 2},
])
def test_record_decision_validation(args):
    with pytest.raises(ToolError):
        validate_args("record_decision", args)


def test_flux_and_readout_check_tools():
    ctx = _ctx()
    r = dispatch("update_params", {"flux_mhz": 5.0}, ctx)
    assert r["new"]["flux_mhz"] == 5.0
    with pytest.raises(ToolError):
        validate_args("update_params", {"flux_mhz": 99}, ctx)
    rc = dispatch("readout_check", {}, ctx)
    assert rc["kind"] == "readout_check" and 0 <= rc["p1"] < 0.1


def test_spectroscopy_accepts_double_model_only():
    ctx = _ctx()
    r = dispatch("run_spectroscopy", {"start": 5.095, "stop": 5.105, "points": 101}, ctx)
    out = dispatch("fit", {"experiment_id": r["experiment_id"], "model": "double_lorentzian"}, ctx)
    assert "splitting_mhz" in out["derived"] or out["derived"] == {}
    with pytest.raises(ToolError):
        dispatch("fit", {"experiment_id": r["experiment_id"], "model": "rabi"}, ctx)


# ------------------------------------------------------------------ bus

def test_bus_streams_every_tool_call_in_order():
    events = []
    steps = list(runner.start_run("threshold", 1, 2.0, persist=False, on_tool_event=events.append))
    calls = [s for s in steps if s["tool"] != "start"]
    assert len(events) == 2 * len(calls)
    for i, s in enumerate(calls):
        st, fin = events[2 * i], events[2 * i + 1]
        assert (st["phase"], fin["phase"]) == ("started", "finished")
        assert st["tool"] == fin["tool"] == s["tool"] and fin["ok"]
    assert all(e["type"] == "tool_call" for e in events)    # only tool calls


def test_broken_subscriber_never_stops_a_run():
    def boom(ev):
        raise RuntimeError("viewer crashed")
    steps = list(runner.start_run("threshold", 1, 1.0, persist=False, on_tool_event=boom))
    assert steps[-1]["sim_time"] == pytest.approx(1.0)


def test_bus_replay_and_unsubscribe():
    bus = EventBus()
    bus.publish({"type": "tool_call", "n": 1})
    got = []
    unsub = bus.subscribe(got.append, replay=True)
    bus.publish({"type": "tool_call", "n": 2})
    unsub()
    bus.publish({"type": "tool_call", "n": 3})
    assert [e["n"] for e in got] == [1, 2]


# ------------------------------------------------------- decisions/score

class Scripted:
    def __init__(self, turns):
        self.turns = list(turns)

    def generate(self, system, contents, tools):
        calls = self.turns.pop(0) if self.turns else [("wait", {"hours": 2, "reason": "sleep"})]
        return ModelTurn([(n, a, None) for n, a in calls], "", {"calls": 1, "prompt_tokens": 1, "output_tokens": 1},
                         None, thoughts="I think the readout is fine.")

    def user_content(self, text):
        return text

    def tool_content(self, responses):
        return responses


def test_thoughts_and_prediction_outcomes_are_recorded():
    turns = [[("record_decision", {"observation": "fine", "hypothesis": "healthy", "confidence": 0.9,
                                   "plan": "check", "expect_p1_min": 0.5, "reason": "r"}),
              ("quick_check", {"reason": "check"}), ("wait", {"hours": 1, "reason": "sleep"})]]
    steps = list(runner.start_run("agent", 1, 2.0, persist=False, model=Scripted(turns)))
    assert steps[1]["thoughts"] == "I think the readout is fine."
    d = memory.decisions(steps)[0]
    assert d["prediction_hit"] is True and d["checked_p1"] > 0.5


def test_diagnosis_scores_a_correct_transient_call():
    tw = make_twin(FAULTS, 1)
    b = _event(tw, "noise_burst", 10)
    t_probe = b["t"] + 0.05
    turns = [[("wait", {"hours": min(12, t_probe), "reason": "sleep until the burst"})],
             [("quick_check", {"reason": "look"}),
              ("record_decision", {"observation": "sudden drop", "hypothesis": "transient_noise",
                                   "confidence": 0.6, "plan": "wait and recheck", "reason": "r"}),
              ("wait", {"hours": 1.0, "reason": "let it pass"})]]
    steps = list(runner.start_run("agent", 1, 14.0, profile="superconducting_faults.yaml",
                                  persist=False, model=Scripted(turns)))
    rows = [r for r in score.diagnosis(steps)["events"] if r["kind"] == "noise_burst" and r["t"] == b["t"]]
    assert rows and rows[0]["detected"] and rows[0]["correct"]
    assert rows[0]["latency_h"] == pytest.approx(0.05, abs=0.02)


def test_wasted_recal_counts_sweeps_on_a_healthy_qubit():
    steps = runner.run_to_end("fixed_schedule", 1, 4.0, persist=False)
    assert score.wasted_recal_minutes(steps) > 0


def test_bus_payloads_have_no_emoji():
    import re
    emoji = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]")
    bus = EventBus()
    got = []
    bus.subscribe(got.append)
    bus.tool_started({"tool": "wait", "args": {}, "reason": "all good ✅ sleeping \U0001F634", "sim_time": 0.0})
    assert got[0]["reason"] == "all good  sleeping"
    events = []
    runner.run_to_end("threshold", 1, 6.0, profile="superconducting_faults.yaml", persist=False,
                      on_tool_event=events.append)
    assert events and not any(emoji.search(str(e)) for e in events)
    assert all(str(e.get("summary", "")).isascii() for e in events)


def test_replay_stream_republishes_saved_calls_without_gemini(monkeypatch):
    monkeypatch.setattr(agent, "_client", lambda: (_ for _ in ()).throw(AssertionError("Gemini called")))
    steps = runner.run_to_end("threshold", 3, 2.0)
    events = []
    replayed = list(runner.replay_stream(steps[0]["run_id"], on_tool_event=events.append, delay_s=0))
    assert replayed == steps
    calls = [s for s in steps if s["tool"] != "start"]
    assert len(events) == 2 * len(calls) and all(e.get("replay") for e in events)
    assert [e["tool"] for e in events[::2]] == [s["tool"] for s in calls]
