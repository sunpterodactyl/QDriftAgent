import pytest

import agent
import memory
import runner
import score
import tools
from agent import ModelTurn
from memory import Notebook, RunLog
from tools import Context, ToolError, dispatch, validate_args
from twin import make_twin, load_profile, qubit_ids, Twin
from runner import PROFILES_DIR


def _ctx(seed=1, hours=6.0):
    tw = make_twin(None, seed)
    log = RunLog("t", "test", seed, persist=False)
    return Context(twin=tw, log=log, notebook=Notebook(), run_id="t", method="test", seed=seed, hours=hours)


# ---------------------------------------------------------------- tools

@pytest.mark.parametrize("name,args", [
    ("nope", {}),
    ("run_spectroscopy", {"start": 5.2, "stop": 5.1, "points": 51}),
    ("run_spectroscopy", {"start": 5.0, "stop": 5.1, "points": 50.5}),
    ("run_rabi", {"max_amp": 9, "points": 51}),
    ("update_params", {}),
    ("wait", {"hours": 100}),
    ("fit", {"experiment_id": "exp-9999", "model": "rabi"}),
])
def test_bad_tool_calls_raise(name, args):
    with pytest.raises(ToolError):
        validate_args(name, args, _ctx())


def test_fit_model_must_match_kind():
    ctx = _ctx()
    r = dispatch("run_rabi", {"max_amp": 1.2, "points": 41}, ctx)
    with pytest.raises(ToolError, match="fit it with 'rabi'"):
        dispatch("fit", {"experiment_id": r["experiment_id"], "model": "lorentzian"}, ctx)


def test_reason_is_stripped_and_float_points_accepted():
    a = validate_args("run_rabi", {"max_amp": 1.0, "points": 41.0, "reason": "x"})
    assert a == {"max_amp": 1.0, "points": 41}


def test_wait_clamps_to_horizon():
    ctx = _ctx(hours=0.5)
    r = dispatch("wait", {"hours": 3}, ctx)
    assert r["waited_h"] == pytest.approx(0.5) and ctx.done


def test_read_log_never_returns_truth():
    steps = runner.run_to_end("threshold", 1, 3.0, persist=False)
    assert all("truth_at_step" in s for s in steps)
    log = RunLog("x", "x", 1, persist=False)
    for s in steps:
        log.append(s)
    assert all("truth_at_step" not in s for s in log.last(50))
    assert all("truth_at_step" not in s for s in log.query({"tool": "quick_check"}))


# ------------------------------------------------------------ baselines

@pytest.mark.parametrize("method", ["fixed_schedule", "threshold"])
def test_baselines_reach_horizon_and_score(method):
    steps = runner.run_to_end(method, 1, 12.0, persist=False)
    assert steps[0]["tool"] == "start"
    assert steps[-1]["sim_time"] == pytest.approx(12.0)
    sc = score.score_run(steps)
    assert 0 <= sc["in_spec_pct"] <= 100 and 0 < sc["overhead_pct"] < 50
    assert not any("error" in (s.get("result_summary") or {}) for s in steps)


def test_runs_are_reproducible():
    a = runner.run_to_end("fixed_schedule", 4, 8.0, persist=False)
    b = runner.run_to_end("fixed_schedule", 4, 8.0, persist=False)
    strip = lambda ss: [{k: v for k, v in s.items() if k != "run_id"} for s in ss]  # noqa: E731
    assert strip(a) == strip(b)


def test_fixed_schedule_recovers_from_jump():
    steps = runner.run_to_end("fixed_schedule", 1, 12.0, persist=False)
    rec = score.recovery_times(steps)
    assert rec and all(r["recovered"] for r in rec)


def test_saved_run_roundtrip():
    steps = runner.run_to_end("threshold", 2, 2.0)
    rid = steps[0]["run_id"]
    assert memory.load_run(rid) == steps
    assert rid in [r["run_id"] for r in memory.list_runs()]


# --------------------------------------------------------------- agent

class ScriptedModel:
    """Fake model: replays a list of turns; each turn is a list of (tool, args)."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def generate(self, system, contents, tools):
        self.seen.append(contents[-1])
        calls = self.turns.pop(0) if self.turns else [("wait", {"hours": 2, "reason": "done"})]
        if calls == "text":
            return ModelTurn([], "hmm", {"calls": 1, "prompt_tokens": 10, "output_tokens": 2}, None)
        return ModelTurn([(n, a, None) for n, a in calls], "",
                         {"calls": 1, "prompt_tokens": 10, "output_tokens": 5}, None)

    def user_content(self, text):
        return {"user": text}

    def tool_content(self, responses):
        return {"tool_results": responses}


def test_agent_digest_has_no_truth():
    ctx = _ctx()
    d = agent.build_digest(ctx, 1)
    true_f = ctx.twin.truth()["f_q_ghz"]
    assert f"{true_f:.6f}" not in d and "truth" not in d.lower()


def test_agent_loop_tools_errors_and_wait():
    model = ScriptedModel([
        [("quick_check", {"reason": "check"})],
        [("run_rabi", {"max_amp": 99, "points": 41, "reason": "bad"})],  # rejected
        "text",                                                          # nudged
        [("write_note", {"text": "all good", "reason": "remember"}), ("wait", {"hours": 1.5, "reason": "sleep"})],
    ])
    steps = list(runner.start_run("agent", 1, 3.0, persist=False, model=model))
    tools_used = [s["tool"] for s in steps]
    assert tools_used[:5] == ["start", "quick_check", "run_rabi", "write_note", "wait"]
    assert "error" in steps[2]["result_summary"]
    assert steps[1]["reason"] == "check"
    assert steps[-1]["sim_time"] == pytest.approx(3.0)
    # The rejected call was reported back to the model with a hint.
    assert any(isinstance(c, dict) and "tool_results" in c and "hint" in c["tool_results"][0][1]
               for c in model.seen)
    sc = score.score_run(steps)
    assert sc["model_calls"] == len(model.seen)   # every model call is accounted for, incl. the nudged one


def test_agent_step_cap_forces_wait():
    model = ScriptedModel([[("quick_check", {"reason": "again"})]] * 20)
    steps = list(runner.start_run("agent", 1, 1.0, persist=False, model=model))
    ep1 = steps[1:1 + agent.STEP_CAP + 1]
    assert [s["tool"] for s in ep1[:agent.STEP_CAP]] == ["quick_check"] * agent.STEP_CAP
    assert ep1[agent.STEP_CAP]["tool"] == "wait" and "harness" in ep1[agent.STEP_CAP]["reason"]


def test_agent_without_key_errors_cleanly(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(agent, "_client_obj", None)
    monkeypatch.setenv("AGENT_CACHE", "0")
    steps = list(runner.start_run("agent", 1, 1.0, persist=False))
    assert steps[-1]["tool"] == "error" and "GEMINI_API_KEY" in steps[-1]["result_summary"]["error"]


def test_chat_context_is_truth_free():
    steps = [memory.public(s) for s in runner.run_to_end("threshold", 1, 2.0, persist=False)]
    txt = agent.chat_context(steps, "")
    assert "truth" not in txt and "fidelity" not in txt


# ---------------------------------------------------------- multi-qubit

def test_multi_qubit_profile():
    prof = load_profile(PROFILES_DIR / "superconducting_5q.yaml")
    ids = qubit_ids(prof)
    assert ids == ["Q0", "Q1", "Q2", "Q3", "Q4"]
    q0 = make_twin(prof, 3, "Q0")
    assert q0.truth() == Twin(seed=3).truth()          # Q0 == the single-qubit twin
    q1 = make_twin(prof, 3, "Q1")
    assert q1.truth()["f_q_ghz"] == pytest.approx(5.24)
    assert q1.events() != q0.events()                   # independent streams
    dv = runner.device_view(3, 10.0, "superconducting_5q.yaml")
    assert len(dv["nodes"]) == 5 and len(dv["edges"]) == 7


def test_run_on_other_qubit():
    steps = runner.run_to_end("threshold", 1, 2.0, profile="superconducting_5q.yaml", qubit="Q2", persist=False)
    assert steps[0]["args"]["qubit"] == "Q2"
    score.score_run(steps)


# ----------------------------------------------------------------- eval

def test_eval_grid_writes_and_reuses(tmp_path):
    import eval as ev
    rows = ev.run_grid(["fixed_schedule", "threshold"], [1, 2], 3.0, log=lambda *a: None)
    assert len(rows) == 4 and {r["method"] for r in rows} == {"fixed_schedule", "threshold"}
    out = ev.write_results(rows, tmp_path / "results.csv")
    back = ev.read_results(out)
    assert [r["run_id"] for r in back] == [r["run_id"] for r in rows]
    again = ev.run_grid(["threshold"], [1], 3.0, log=lambda *a: None)
    assert again[0]["run_id"] == next(r["run_id"] for r in rows if r["method"] == "threshold" and r["seed"] == 1)
    summ = ev.summarise(back)
    assert {s["method"] for s in summ} == {"fixed_schedule", "threshold"}


def test_compare_and_cards():
    runner.run_to_end("fixed_schedule", 9, 2.0)
    runner.run_to_end("threshold", 9, 2.0)
    groups = [g for g in runner.compare_groups() if g["seed"] == 9]
    assert groups and set(groups[0]["variants"]) >= {"fixed_schedule", "threshold"}
    entries = runner.compare_runs(9, 2.0, "superconducting.yaml", "Q0")
    assert [e["method"] for e in entries][:2] == ["threshold", "fixed_schedule"]
    card = runner.run_card(entries[0]["run_id"])
    assert card["in_spec_pct"] is not None and not card["error"]


# ---------------------------------------------------------------- chats

def test_chat_turn_persists_history(monkeypatch):
    seen = []

    def fake_chat(question, history, steps, notebook_text, model=None):
        seen.append((question, list(history), len(steps)))
        return f"answer to {question}", {"calls": 1, "prompt_tokens": 5, "output_tokens": 3}

    monkeypatch.setattr(agent, "chat", fake_chat)
    rid = runner.run_to_end("threshold", 5, 2.0)[0]["run_id"]
    c = runner.chat_turn("Why did you check at hour 1?", run_id=rid)
    assert c["title"].startswith("Why did you check") and c["run_id"] == rid and len(c["messages"]) == 2
    c2 = runner.chat_turn("And then?", chat_id=c["id"])
    assert len(c2["messages"]) == 4 and seen[1][1][0]["content"] == "Why did you check at hour 1?"
    assert seen[0][2] > 0                               # the run's steps were passed in
    assert c["id"] in [x["id"] for x in runner.list_chats()]


def test_failed_chat_turn_saves_nothing(monkeypatch):
    def boom(*a, **k):
        raise agent.AgentError("down")

    monkeypatch.setattr(agent, "chat", boom)
    before = len(runner.list_chats())
    with pytest.raises(agent.AgentError):
        runner.chat_turn("hello?")
    assert len(runner.list_chats()) == before


def test_gemini_timeouts_are_retried_then_reported(monkeypatch):
    import httpx2

    calls = []

    class Models:
        def generate_content(self, **kw):
            calls.append(1)
            raise httpx2.ReadTimeout("stalled")

    class Client:
        models = Models()

    monkeypatch.setattr(agent, "_client", lambda: Client())
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setenv("AGENT_CACHE", "0")
    with pytest.raises(agent.AgentError, match="ReadTimeout"):
        agent.call_model([], None, "sys", "gemini-test")
    assert len(calls) == agent.MAX_RETRIES


def test_non_network_errors_are_not_retried(monkeypatch):
    calls = []

    class Models:
        def generate_content(self, **kw):
            calls.append(1)
            raise KeyError("bug")

    class Client:
        models = Models()

    monkeypatch.setattr(agent, "_client", lambda: Client())
    monkeypatch.setenv("AGENT_CACHE", "0")
    with pytest.raises(agent.AgentError):
        agent.call_model([], None, "sys", "gemini-test")
    assert len(calls) == 1


def test_cache_first_writer_wins(tmp_path, monkeypatch):
    import cache
    monkeypatch.setattr(cache, "CACHE_PATH", tmp_path / "c.json")
    monkeypatch.setattr(cache, "_mem", None)
    monkeypatch.setenv("AGENT_CACHE", "1")
    a, hit_a = cache.cached_call(lambda: {"answer": "A"}, "m", ["same request"], None)
    # Simulate a parallel run that missed before A was stored, then got answer B.
    monkeypatch.setattr(cache, "get", lambda k: None)
    b, hit_b = cache.cached_call(lambda: {"answer": "B"}, "m", ["same request"], None)
    assert a == b == {"answer": "A"} and hit_b


def test_cache_merges_other_process_entries(tmp_path, monkeypatch):
    import cache
    path = tmp_path / "c.json.gz"
    monkeypatch.setattr(cache, "CACHE_PATH", path)
    monkeypatch.setattr(cache, "_mem", None)
    cache.put("k1", {"v": 1})
    data = cache._read_file(path)
    data["k_other"] = {"v": "from another process"}   # written behind our back
    cache._write_file(path, data)
    cache.put("k2", {"v": 2})
    assert set(cache._read_file(path)) == {"k1", "k2", "k_other"}


def test_cache_only_never_calls_gemini(monkeypatch):
    calls = []
    monkeypatch.setattr(agent, "_client", lambda: calls.append(1))
    monkeypatch.setenv("AGENT_CACHE_ONLY", "1")
    monkeypatch.setenv("AGENT_CACHE", "1")
    with pytest.raises(agent.AgentError, match="AGENT_CACHE_ONLY"):
        agent.call_model(["a request nobody cached"], None, "sys", "gemini-test")
    assert calls == []
