"""The Gemini calibration agent, plus a read-only chat with it.

Controller layer. Gemini decides what to measure and whether a fit is
believable; tools.py and fitting.py produce every number (rule 2). The agent
reaches the twin only through tools.act, the same path as the baselines (rule 3),
and never sees hidden truth (rule 1): its digest and log come from
memory.public() views.

Orchestration: the harness owns the clock, the agent owns episodes. At each
wake-up the agent gets a short digest and calls tools until it calls
wait(hours) or hits STEP_CAP. Long-horizon memory lives in the notebook.

`call_model` is the only Gemini call (the swap point for other models).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol

import cache
from tools import TOOL_SCHEMAS, Context, act

ROOT = Path(__file__).resolve().parent.parent
STEP_CAP = 10                   # tool calls per episode (record_decision uses one)
CAP_WAIT_H = 1.0                # harness wait when the cap is hit
MAX_RETRIES = 4
REQUEST_TIMEOUT_S = float(os.environ.get("GEMINI_TIMEOUT_S", "90"))  # per request
DEFAULT_MODEL = "gemini-4-neon"

try:  # local dev: read GEMINI_API_KEY from .env; on Cloud Run it is a secret env var
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


class AgentError(RuntimeError):
    """The model could not be reached or kept misbehaving."""


def cache_only() -> bool:
    """AGENT_CACHE_ONLY=1: replay from the cache only; never call Gemini."""
    return os.environ.get("AGENT_CACHE_ONLY", "0") not in ("0", "false", "no", "")


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def procedures_text() -> str:
    return (ROOT / "procedures.md").read_text()


SYSTEM_RUN = """You are an autonomous calibration agent for one superconducting qubit.
Follow the procedures below. Act only through the tools. Every tool call must include
a one-sentence `reason`. Never invent measurement values: the tools and fits produce
every number, and you decide what to measure next and whether a fit is believable.
End each wake-up by calling wait(hours).

{procedures}"""

SYSTEM_CHAT = """You are the calibration agent for a simulated superconducting qubit, talking
with the human operator. Answer their questions about your run: what you did, why, what
the data showed, and what you would do next. You cannot run experiments in this chat.
Quote numbers only from the run log or notebook below, and say so when something is not
in the log. You do not know the qubit's true parameters, only what you measured.
Keep answers short and concrete. Use markdown.

# Your procedures
{procedures}

# Run context
{context}"""


# --------------------------------------------------------------------------
# Model layer: the only place Gemini is called
# --------------------------------------------------------------------------


@dataclass
class ModelTurn:
    calls: list[tuple[str, dict, str | None]]   # (name, args, call id)
    text: str
    usage: dict
    content: Any                                  # raw content to append to history
    thoughts: str = ""                            # Gemini's thought summary for this turn


class Model(Protocol):
    def generate(self, system: str, contents: list, tools: list[dict] | None) -> ModelTurn: ...
    def user_content(self, text: str) -> Any: ...
    def tool_content(self, responses: list[tuple[str, dict, str | None]]) -> Any: ...


_client_obj = None


def _client():
    global _client_obj
    if _client_obj is None:
        key = (os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
            raise AgentError("GEMINI_API_KEY is not set (put it in .env locally, or a secret on Cloud Run).")
        from google import genai

        from google.genai import types

        # Without a timeout a stalled connection blocks the run forever.
        _client_obj = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(REQUEST_TIMEOUT_S * 1000)))
    return _client_obj


_NETWORK_ERROR_NAMES = {"TimeoutException", "TransportError", "NetworkError", "RemoteProtocolError",
                        "ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout"}


def _is_network_error(exc: Exception) -> bool:
    """Timeouts / dropped connections from whichever HTTP stack the SDK uses (httpx, httpx2, requests)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(c.__name__ in _NETWORK_ERROR_NAMES for c in type(exc).__mro__)


def call_model(contents: list, tools: list[dict] | None, system: str | None = None,
               model: str | None = None):
    """The only Gemini call. Cached by request hash; retries transient errors.

    Returns (GenerateContentResponse, cache_hit).
    """
    from google.genai import errors, types

    model = model or model_name()
    tool_objs = None
    if tools:
        tool_objs = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t["name"], description=t["description"],
                                      parameters_json_schema=t["parameters"]) for t in tools])]
    config = types.GenerateContentConfig(
        system_instruction=system, tools=tool_objs, temperature=0.0,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        # Thought summaries: the agent's reasoning, shown as the decision stream.
        thinking_config=types.ThinkingConfig(include_thoughts=True),
    )

    def real_call():
        if cache_only():
            raise AgentError("AGENT_CACHE_ONLY is set and this request is not in the cache, so Gemini was "
                             "not called. Unset it to make live calls.")
        delay = 2.0
        for attempt in range(MAX_RETRIES):
            try:
                return _client().models.generate_content(model=model, contents=contents, config=config)
            except errors.APIError as exc:
                transient = getattr(exc, "code", None) in (429, 500, 502, 503, 504)
                if not transient or attempt == MAX_RETRIES - 1:
                    raise AgentError(f"Gemini error ({getattr(exc, 'code', '?')}): {exc}") from exc
            except Exception as exc:  # timeouts and dropped connections (httpx)
                if not _is_network_error(exc) or attempt == MAX_RETRIES - 1:
                    raise AgentError(f"Gemini request failed ({type(exc).__name__}): {exc}") from exc
            time.sleep(delay)
            delay *= 2
        raise AgentError("unreachable")  # pragma: no cover

    def real_call_for_cache():
        # Response headers are not needed to replay and need not ship in the image.
        return real_call().model_dump(mode="json", exclude_none=True, exclude={"sdk_http_response"})

    raw, hit = cache.cached_call(real_call_for_cache, model, contents, tools,
                                 extra={"system": system, "thoughts": True})
    return types.GenerateContentResponse.model_validate_json(json.dumps(raw)), hit


class GeminiModel:
    def __init__(self, model: str | None = None):
        self.model = model or model_name()

    def generate(self, system: str, contents: list, tools: list[dict] | None) -> ModelTurn:
        resp, hit = call_model(contents, tools, system, self.model)
        cand = resp.candidates[0] if resp.candidates else None
        content = cand.content if cand else None
        calls, texts, thoughts = [], [], []
        for part in (content.parts or []) if content else []:
            if part.function_call:
                calls.append((part.function_call.name, dict(part.function_call.args or {}),
                              part.function_call.id))
            elif part.text and part.thought:
                thoughts.append(part.text.strip())
            elif part.text:
                texts.append(part.text)
        um = resp.usage_metadata
        usage = {"calls": 1, "cache_hit": hit,
                 "prompt_tokens": (um.prompt_token_count or 0) if um else 0,
                 "output_tokens": ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0}
        return ModelTurn(calls, "".join(texts).strip(), usage, content, "\n\n".join(thoughts))

    def user_content(self, text: str):
        from google.genai import types

        return types.Content(role="user", parts=[types.Part.from_text(text=text)])

    def tool_content(self, responses):
        from google.genai import types

        parts = []
        for name, result, call_id in responses:
            kw = {"id": call_id} if call_id else {}
            parts.append(types.Part.from_function_response(name=name, response={"result": result}, **kw))
        return types.Content(role="user", parts=parts)


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------


def handle_bad_call(error: str) -> dict:
    """What the model sees after an invalid tool call."""
    return {"error": error,
            "hint": "The call was rejected and nothing happened. Fix the arguments (see the limits "
                    "in the digest) or choose another tool."}


def _fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def _describe_decision(d: dict | None) -> str:
    """Last decision and whether its prediction came true (computed by code)."""
    if not d:
        return "(none yet)"
    out = f"t={d['sim_time']:.2f} h: hypothesis '{d['hypothesis']}' (confidence {d['confidence']:.2f}); plan: {d['plan']}"
    if "expect_p1_min" in d:
        out += f"; you predicted the next quick_check >= {d['expect_p1_min']:.3f}: "
        if d["prediction_hit"] is None:
            out += "not checked yet"
        else:
            out += f"it read {d['checked_p1']:.3f} -> {'CORRECT' if d['prediction_hit'] else 'WRONG'}"
    return out


def build_digest(ctx: Context, wake: int = 0) -> str:
    """Short wake-up message: clock, params, instrument facts, notebook, recent results."""
    tw = ctx.twin
    inst = tw.instrument()
    ro, lim, spec = inst["readout"], inst["limits"], inst["spec"]
    thr = spec["fidelity_threshold"]
    p1_at_thr = ro["p1_given_0"] + (1 - ro["p1_given_0"] - ro["p0_given_1"]) * thr
    p1_perfect = 1 - ro["p0_given_1"]
    now = tw.now()
    meas_min = tw.measure_hours * 60
    p = tw.params()
    from memory import decisions as _decisions

    decs = _decisions(ctx.log.steps)
    last_dec = decs[-1] if decs else None
    recent = []
    for s in ctx.log.last(8):
        if s.get("tool") == "start":
            continue
        rs = {k: v for k, v in (s.get("result_summary") or {}).items() if k not in ("x", "y", "settings")}
        if "params" in rs and "derived" in rs:  # fit: keep it short
            rs = {k: rs[k] for k in ("experiment_id", "params", "stderr", "r2", "ok", "message", "derived") if k in rs}
        recent.append(f"- t={s['sim_time']:.2f} h {s['tool']}({json.dumps(s['args'])}) -> {json.dumps(rs, default=str)}")
    return "\n".join([
        f"# Wake-up {wake}",
        f"Clock: t = {now:.2f} h of {ctx.hours:g} h ({ctx.remaining_h:.2f} h left).",
        f"Current calibration: frequency = {p['freq_ghz']:.6f} GHz, pi_amp = {_fmt(p['pi_amp'])}, "
        f"flux offset = {p.get('flux_mhz', 0.0):+.2f} MHz.",
        f"Measuring so far: {meas_min:.1f} min ({100 * tw.measure_hours / now if now else 0:.1f}% of elapsed time).",
        "",
        "## Instrument facts",
        f"- Spec: pi-pulse fidelity >= {thr}. With readout errors p1_given_0 = {ro['p1_given_0']}, "
        f"p0_given_1 = {ro['p0_given_1']}, a perfect pi pulse reads P(1) ~ {p1_perfect:.3f}, and the spec "
        f"threshold corresponds to P(1) ~ {p1_at_thr:.3f}.",
        f"- Pi pulse length {inst['pulse']['pi_pulse_ns']:g} ns. Shots: {ro['shots']} per point, "
        f"{ro['quick_check_shots']} for quick_check.",
        f"- Limits: points {lim['min_points']}-{lim['max_points']}, frequency window "
        f"{lim['spec_window_ghz']} GHz, max amplitude {lim['max_rabi_amp']}, max Ramsey wait "
        f"{lim['max_ramsey_wait_us']} us.",
        f"- Cost (min): setup {inst['cost']['setup_min']} + per point {inst['cost']['per_point_min']}; "
        f"quick_check {inst['cost']['quick_check_min']}; readout_check {inst['cost']['readout_check_min']}.",
        f"- Flux bias: within +/-{lim['max_flux_mhz']} MHz; {inst['flux']['note']}.",
        "",
        "## Your last decision",
        _describe_decision(last_dec),
        "",
        "## Notebook",
        ctx.notebook.as_text(),
        "",
        "## Recent steps",
        "\n".join(recent) or "(none yet: this is the first wake-up)",
        "",
        f"You have up to {STEP_CAP} tool calls this wake-up. Finish by calling wait(hours).",
    ])


def run_episode(ctx: Context, model: Model, wake: int = 0) -> Iterator[dict]:
    """One wake-up: tool calls until wait() or the step cap. Yields Steps."""
    contents = [model.user_content(build_digest(ctx, wake))]
    used = 0
    pending: dict = {}   # usage from turns that produced no step yet

    def merge(u: dict) -> dict:
        out = dict(pending)
        for k, v in u.items():
            out[k] = out.get(k, 0) + v if isinstance(v, (int, float)) and not isinstance(v, bool) else v
        return out

    nudges = 0
    pending_thoughts = ""
    while used < STEP_CAP and not ctx.done:
        turn = model.generate(SYSTEM_RUN.format(procedures=procedures_text()), contents, TOOL_SCHEMAS)
        usage = merge(turn.usage)
        pending = {}
        if turn.content is not None:
            contents.append(turn.content)
        if not turn.calls:
            nudges += 1
            pending = usage
            pending_thoughts += (turn.thoughts + "\n\n") if turn.thoughts else ""
            if nudges > 2:
                break
            contents.append(model.user_content(
                "Respond with a tool call. If no action is needed, call wait(hours) with a reason."))
            continue

        responses, ended = [], False
        for i, (name, args, call_id) in enumerate(turn.calls):
            if used >= STEP_CAP:
                responses.append((name, handle_bad_call("step cap reached for this wake-up"), call_id))
                continue
            reason = str(args.get("reason", "")).strip()
            result = yield from act(ctx, name, args, reason, model_usage=usage if i == 0 else None,
                                    thoughts=(pending_thoughts + turn.thoughts).strip() if i == 0 else "")
            if i == 0:
                pending_thoughts = ""
            used += 1
            responses.append((name, handle_bad_call(result["error"]) if "error" in result else result, call_id))
            if name == "wait" and "error" not in result:
                ended = True
                break
        if ended:
            return
        contents.append(model.tool_content(responses))

    if not ctx.done:
        yield from act(ctx, "wait", {"hours": CAP_WAIT_H},
                       f"harness: {STEP_CAP}-call cap reached without wait(); sleeping {CAP_WAIT_H:g} h",
                       model_usage=pending or None)


def run_agent(ctx: Context, model: Model | None = None) -> Iterator[dict]:
    """Episodes until the run horizon. Yields Steps."""
    model = model or GeminiModel()
    wake = 0
    while not ctx.done:
        wake += 1
        yield from run_episode(ctx, model, wake)


# --------------------------------------------------------------------------
# Chat (read-only, no tools, no truth)
# --------------------------------------------------------------------------


def chat_context(steps: list[dict], notebook_text: str) -> str:
    """Compact, truth-free run summary for the chat prompt."""
    if not steps:
        return "No run is selected. Answer general questions about the calibration procedures."
    start = steps[0]
    a = start.get("args", {})
    lines = [f"Method: {start.get('method')}, seed {start.get('seed')}, qubit {a.get('qubit')}, "
             f"horizon {a.get('hours')} h, {len(steps)} steps.", "", "## Step log"]
    for s in steps[-250:]:
        rs = {k: v for k, v in (s.get("result_summary") or {}).items()
              if k not in ("x", "y", "settings", "stderr", "residual")}
        if "derived" in rs:
            rs = {k: rs[k] for k in ("experiment_id", "params", "ok", "message", "derived") if k in rs}
        p = s.get("current_params") or {}
        lines.append(f"- t={s.get('sim_time', 0):.2f} h {s.get('tool')} {json.dumps(s.get('args'))} "
                     f"-> {json.dumps(rs, default=str)[:400]} | params f={p.get('freq_ghz')} "
                     f"amp={p.get('pi_amp')} | reason: {s.get('reason', '')}")
    lines += ["", "## Notebook", notebook_text or "(empty)"]
    return "\n".join(lines)


def chat(question: str, history: list[dict], steps: list[dict], notebook_text: str,
         model: str | None = None) -> tuple[str, dict]:
    """Answer an operator question about a run. `steps` must already be public()."""
    from google.genai import types

    question = (question or "").strip()
    if not question:
        raise AgentError("empty question")
    system = SYSTEM_CHAT.format(procedures=procedures_text(), context=chat_context(steps, notebook_text))
    contents = [types.Content(role="user" if m["role"] == "user" else "model",
                              parts=[types.Part.from_text(text=m["content"])]) for m in history[-20:]]
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
    turn = GeminiModel(model).generate(system, contents, None)
    return turn.text or "(no answer)", turn.usage
