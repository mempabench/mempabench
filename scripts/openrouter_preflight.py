"""Zero-spend pre-flight and a running budget cap for the paid generation CLIs.

From the 2026-09-11 generation waste ledger:
three of the recorded dead runs were environment failures the code could
have refused for free — a missing `OPENROUTER_API_KEY` inside the retry loop
(user_d `.worktrees/ud-regen3`, three attempts burned), and a key whose spend cap
could no longer reserve the run's `max_tokens` (user_a run B, HTTP 402 after a
79-token probe passed).

Both `scripts/generate_outline.py` and `scripts/generate_normal_session.py` call
into here; neither keeps its own copy.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
KEY_URL = f"{OPENROUTER_BASE}/key"
CHAT_URL = f"{OPENROUTER_BASE}/chat/completions"

#: Fallback cost of one paid generation call when no persona generation log is
#: given. Derived from the four outline logs in the waste ledger §1: user_a
#: $21.4747/51 calls, user_b $26.0244/66, user_c $15.751481/32, user_d
#: $19.7429/47 — i.e. $0.39–$0.49 per call. Rounded up to stay conservative,
#: because this number only ever makes the reservation larger.
DEFAULT_COST_PER_CALL_USD = 0.50

_COST_LINE = re.compile(r"cost_usd=([0-9]*\.?[0-9]+)")


class PreflightError(RuntimeError):
    """A pre-flight step refused the run. Raised before any paid call."""


class BudgetExhausted(RuntimeError):
    """The running total reached the `--max-usd` cap."""


@dataclass
class PreflightReport:
    model: str
    max_tokens: int
    calls_estimate: int
    cost_per_call_usd: float
    reservation_usd: float
    limit_remaining: float | None
    probe_cost_usd: float | None


def cost_per_call_from_log(log_path: Path | str | None) -> float | None:
    """The last `cost_usd=` figure in a persona's generation log, if readable.

    Ledger §5 step 10 asks for the per-call figure to come from this persona's
    own log rather than a guess.
    """
    if log_path is None:
        return None
    path = Path(log_path)
    if not path.is_file():
        return None
    costs = _COST_LINE.findall(path.read_text(encoding="utf-8", errors="replace"))
    for raw in reversed(costs):
        value = float(raw)
        if value > 0:
            return value
    return None


def require_api_key() -> str:
    """Step 1. Checked ONCE before any loop — never inside a retry loop."""
    key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise PreflightError(
            "OPENROUTER_API_KEY is not set (or is empty) in this shell; "
            "export it before starting a paid generation run"
        )
    return key


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def check_spend_headroom(
    api_key: str, *, reservation_usd: float, timeout: float = 30.0
) -> float | None:
    """Step 2. `GET /api/v1/key`; refuse with the numbers instead of a 402.

    `limit_remaining` is null on an uncapped key — that passes.
    """
    import httpx

    # NOTE: HTTP_PROXY in this environment swallows some hosts under urllib;
    # httpx is what the rest of the repo talks to OpenRouter with, so use it here too.
    # A transient TLS/connection blip on this read-only check must not kill a
    # paid batch mid-run (B1 2026-09-11 died on SSL EOF before acc_016): retry.
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.get(KEY_URL, headers=_headers(api_key), timeout=timeout)
            response.raise_for_status()
            break
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            print(f"openrouter_preflight headroom attempt {attempt + 1}/3 failed: {exc!r}", flush=True)
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
    else:
        raise PreflightError(f"OpenRouter key headroom check failed 3 times: {last_exc!r}") from last_exc
    data = response.json().get("data") or {}
    remaining = data.get("limit_remaining")
    if not isinstance(remaining, (int, float)) or isinstance(remaining, bool):
        return None
    remaining = float(remaining)
    if remaining < reservation_usd:
        raise PreflightError(
            f"OpenRouter key spend headroom too low: limit_remaining=${remaining:.4f} "
            f"< reservation ${reservation_usd:.4f} "
            f"(limit=${data.get('limit')} usage=${data.get('usage')}); "
            "raise the key cap or narrow the run's scope"
        )
    return remaining


def probe_call(
    api_key: str, *, model: str, max_tokens: int, timeout: float = 120.0
) -> float | None:
    """Step 2 of the ledger: one real-shaped request.

    `max_tokens` is the run's REAL value, not a toy one: OpenRouter reserves the
    full `max_tokens` against the key's remaining credit, so a 79-token probe
    passes on a key that cannot afford the real call (user_a run B, receipt
    L60-61 — the probe cost $0.001295 and every real request then 402'd). The
    prompt is trivial so the completion finishes in a few tokens and the probe
    is billed on what it actually generated, not on the reservation.

    A transient transport blip on this one probe must not kill a paid batch with
    a traceback (user_a regen 2026-09-15 died on one `httpx.ReadTimeout` after 10
    accs): retry like the per-attempt generation call does, then stop with a
    message. A 5xx counts as the same kind of blip — the same line died again
    that night on a `504 Gateway Timeout` at acc_087. A 4xx does not: a 402 on a
    capped key is a verdict on this run and must surface on the first response,
    which is what the probe is for.
    """
    import httpx

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    last_exc: Exception | None = None
    for attempt in range(3):
        started = time.monotonic()
        try:
            response = httpx.post(CHAT_URL, headers=_headers(api_key), json=payload, timeout=timeout)
            response.raise_for_status()
            body = response.json()
        except httpx.TransportError as exc:
            last_exc = exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code < 500:
                raise
            last_exc = exc
        else:
            usage = body.get("usage") or {}
            cost = usage.get("cost")
            print(
                f"openrouter_call model={model} probe=1 seconds={time.monotonic() - started:.0f} "
                f"prompt_tokens={usage.get('prompt_tokens')} "
                f"completion_tokens={usage.get('completion_tokens')} "
                f"cost_usd={cost}",
                flush=True,
            )
            return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
        print(
            f"openrouter_error probe=1 attempt={attempt + 1}/3 "
            f"seconds={time.monotonic() - started:.0f} error={last_exc}",
            flush=True,
        )
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"preflight probe failed 3 times: {last_exc!r}") from last_exc


def preflight(
    model: str,
    max_tokens: int,
    calls_estimate: int,
    price_per_call_hint: float | None = None,
    *,
    log_path: Path | str | None = None,
) -> PreflightReport:
    """Key present -> spend headroom -> real-shaped probe. No LLM spend beyond
    the few completion tokens of the probe."""
    api_key = require_api_key()
    cost_per_call = (
        price_per_call_hint
        or cost_per_call_from_log(log_path)
        or DEFAULT_COST_PER_CALL_USD
    )
    reservation = calls_estimate * cost_per_call
    remaining = check_spend_headroom(api_key, reservation_usd=reservation)
    probe_cost = probe_call(api_key, model=model, max_tokens=max_tokens)
    print(
        f"openrouter_preflight model={model} max_tokens={max_tokens} "
        f"calls_estimate={calls_estimate} cost_per_call_usd={cost_per_call:.6f} "
        f"reservation_usd={reservation:.4f} limit_remaining={remaining}",
        flush=True,
    )
    return PreflightReport(
        model=model,
        max_tokens=max_tokens,
        calls_estimate=calls_estimate,
        cost_per_call_usd=cost_per_call,
        reservation_usd=reservation,
        limit_remaining=remaining,
        probe_cost_usd=probe_cost,
    )


def preflight_within_budget(budget: "Budget", *args: Any, **kwargs: Any) -> PreflightReport:
    """`preflight`, with the probe inside the run's own `--max-usd` total.

    The probe is a real billed request, so a cap that is already reached refuses
    it like any other call, and what it actually cost joins the running total
    before the first main request is considered. Without this the probe was
    spend the cap never saw: at `Budget(0)` it was made anyway, and a probe that
    exhausted the cap still let the main request start.
    """
    budget.check()
    report = preflight(*args, **kwargs)
    budget.add(report.probe_cost_usd)
    return report


class Budget:
    """Ledger §5 step 10: a running `cost_usd` total against a `--max-usd` cap."""

    def __init__(self, cap_usd: float | None) -> None:
        self.cap_usd = cap_usd
        self.total_usd = 0.0

    def add(self, cost: Any) -> None:
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self.total_usd += float(cost)

    @property
    def exhausted(self) -> bool:
        return self.cap_usd is not None and self.total_usd >= self.cap_usd

    def stop_message(self) -> str:
        return f"budget cap {self.cap_usd} reached at {self.total_usd:.6f}"

    def check(self) -> None:
        """Raise before starting a call that would begin over the cap."""
        if self.exhausted:
            raise BudgetExhausted(self.stop_message())
