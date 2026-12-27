"""Data service for the TUI: snapshots, blocking actions, display helpers.

The TUI never parses printed CLI output — it consumes
``ClaudeAccountSwitcher.accounts_snapshot`` (one collect pass, see
switcher.py) and renders structured data. Fetch pacing lives in
``claude_swap.snapshot_source.SnapshotSource`` (shared with any GUI shell);
this module re-exports it for the TUI's use.

Everything here is blocking (file locks, keychain subprocesses, network) and
must be called from a thread worker, never the UI event loop.
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from claude_swap import oauth, printer, usage_store
from claude_swap.autoswitch import (
    AutoSwitchEngine,
    CONSUME_FIRST_STRATEGIES,
    DRAIN_S,
    STATE_FILENAME,
    _ESCAPE_TRIGGERS,
    ThresholdMap,
    _about_to_wall,
    _active_reading_blind,
    _barred_until,
    _binding_at,
    _burn_rate,
    _classify_dynamic_trigger,
    _departure_wall,
    _drain_latch,
    _dynamic_active_headroom,
    _headroom_by_account,
    _healthy_peers,
    _model_blackout,
    _model_window_binds_everywhere,
    _newest_switch,
    _overload_bar_releases,
    _overload_left,
    _plan_weight,
    _read_state_file,
    _seven_day_reset_ts,
    dynamic_candidate_order,
    dynamic_escape_order,
    dynamic_expiring_walk,
    empty_pass_refusal,
    left_account_recovered,
    no_peer_refusal,
    no_return_account,
    over_own_threshold,
    rank_candidates_pass,
    rank_priority_candidates,
)
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.lines import weekly_capped
from claude_swap.models import AccountsSnapshot
from claude_swap.settings import parse_model_names
from claude_swap.snapshot_source import SnapshotSource
from claude_swap.switcher import last_seen_note, sentinel_note

if TYPE_CHECKING:
    from claude_swap.settings import AutoSwitchSettings

# Triggers where the ranking pass never runs -- keys the auto view's own
# `_UNMODELED_TEXT` shares (kept in sync by a test, not by import).
_UNMODELED_TRIGGERS = frozenset({
    "below-threshold", "unreadable-active", "active-stale",
    "no-managed-active", "api-key-active",
})


# ---------------------------------------------------------------------------
# Blocking actions (switch/add/remove) run captured, off the UI thread
# ---------------------------------------------------------------------------


@dataclass
class ActionResult:
    """Outcome of a captured switcher action."""

    ok: bool
    output: str  # captured stdout+stderr, ANSI-colored (render with Text.from_ansi)
    payload: dict | None = None  # structured result for json-capable actions

    @property
    def first_line(self) -> str:
        """First non-empty output line, ANSI-stripped — notification material."""
        from rich.text import Text

        for line in self.output.splitlines():
            plain = Text.from_ansi(line).plain.strip()
            if plain:
                return plain
        return ""


def run_action(fn: Callable[[], dict | None]) -> ActionResult:
    """Run a switcher action capturing stdout+stderr (color forced on).

    ``sys.stdin`` is swapped for an empty stream so an unexpected ``input()``
    raises ``EOFError`` instead of freezing the app (in-scope actions never
    prompt once ``assume_yes``/explicit identifiers are used; this is
    defensive). The redirect is process-global for the duration — fine here
    because the TUI owns the terminal and nothing else prints while it runs.
    """
    buf = io.StringIO()
    payload: dict | None = None
    saved_stdin = sys.stdin
    sys.stdin = io.StringIO()
    try:
        with printer.force_color(), contextlib.redirect_stdout(
            buf
        ), contextlib.redirect_stderr(buf):
            try:
                payload = fn()
            except ClaudeSwitchError as e:
                print(f"Error: {e}")
                return ActionResult(False, buf.getvalue())
            except EOFError:
                print("Error: interactive input is not available here.")
                return ActionResult(False, buf.getvalue())
    finally:
        sys.stdin = saved_stdin
    return ActionResult(
        True, buf.getvalue(), payload if isinstance(payload, dict) else None
    )


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

def sentinel_label(sentinel: str, account_num: str | int | None = None) -> str:
    """The same wording ``cswap list`` prints for this sentinel state."""
    return sentinel_note(sentinel, account_num)


def window_pct(last_good: dict | None, key: str) -> float | None:
    """Utilization pct of one window ("five_hour"/"seven_day"), if known.
    A 5h window that is not running is not known: no chip is drawn for it."""
    if not isinstance(last_good, dict) or (
        key == "five_hour" and not oauth.five_hour_live(last_good)
    ):
        return None
    window = last_good.get(key)
    if not isinstance(window, dict):
        return None
    pct = window.get("pct")
    return float(pct) if isinstance(pct, (int, float)) else None


REFETCHING = "refetching"


def reset_text(
    window: dict | None,
    now: float,
    fetched_at: float | None = None,
    entry: usage_store.UsageEntry | None = None,
) -> str | None:
    """Live countdown to one window's reset ("resets 2h 13m"), if known.

    Computed from ``resets_at`` at render time — the countdown the API sent
    was correct at *fetch* time and drifts as the measurement ages.

    ``fetched_at``, when given, catches the window between the reset firing
    and the next refetch landing: once ``resets_at`` has passed, the pct
    beside this text is only fresh if it was MEASURED after the reset too.
    ``fetched_at < resets_at <= now`` proves it wasn't, so that state needs
    naming instead of asserting "resets now" beside a pct that provably
    predates it. Without ``fetched_at`` nothing can be proven either
    way, so the elapsed reading is unchanged.

    That "needs naming" state is NOT itself "refetching" — a fetch pending
    forever is a bug, not a display. ``entry``, when given, tells the two
    apart: "refetching" only while ``entry.claimed(now)`` says a fetch is
    actually in flight (bounded by ``CLAIM_TTL_S``); otherwise the row names
    what it is really waiting for — a retry instant from ``next_poll_at``,
    or the backoff reason and retry from ``backoff_until``/``last_error``
    (an unqualified placeholder would rest across
    unchanged frames, never decaying, retrying or counting). Without
    ``entry`` there is no way to tell a live claim from a stalled one, so
    "refetching" stands as the conservative guess — every production
    caller passes one.
    """
    if not isinstance(window, dict):
        return None
    resets_at = window.get("resets_at")
    if not resets_at:
        return None
    try:
        ts = datetime.fromisoformat(str(resets_at).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
    remaining = ts - now
    if remaining <= 0:
        if fetched_at is not None and fetched_at < ts:
            return _stale_reset_text(entry, now)
        return "resets now"
    return f"resets {format_duration(remaining)}"


def _stale_reset_text(entry: usage_store.UsageEntry | None, now: float) -> str:
    """What names a window whose reset fired before the served pct was
    measured (see ``reset_text``): the placeholder only while a fetch is
    genuinely claimed, a retry instant when one is scheduled, or the
    backoff reason and retry when the last attempt failed."""
    if entry is not None:
        if entry.claimed(now):
            return REFETCHING
        if entry.in_backoff(now):
            return f"{_reason_word(entry.last_error)} {_short_wait(entry.backoff_until - now)}"
        if entry.next_poll_at is not None:
            if entry.next_poll_at <= now:
                # Past due and unclaimed: `_short_wait` would clamp a
                # negative remainder to "0s" forever, the same unqualified
                # resting placeholder as a bare refetching, just relabeled.
                return "overdue"
            return f"retry {_short_wait(entry.next_poll_at - now)}"
    return REFETCHING


_ERROR_WORDS = {"http-429": "429"}


def _reason_word(last_error: str | None) -> str:
    """A short backoff-reason code — kept to a few characters so ``reason
    retry`` stays inside REFETCHING's width (see ``_short_wait``)."""
    if last_error is None:
        return "err"
    return _ERROR_WORDS.get(last_error, "err")


def _short_wait(seconds: float) -> str:
    """Single-unit duration for a retry marker (``"45s"``, ``"12m"``), kept
    short enough that ``"retry "`` + this never exceeds
    REFETCHING's width (10 chars), the widest token in the
    chip column."""
    s = max(0, int(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h"
    return f"{s // 86400}d"


def reset_clock(window: dict | None, now: float) -> str | None:
    """Absolute local reset time ("20:39" / "Jul 14 09:00"), if known.

    None once the reset has elapsed — "resets now" needs no clock.
    """
    if not isinstance(window, dict):
        return None
    resets_at = window.get("resets_at")
    if not resets_at:
        return None
    try:
        reset_utc = datetime.fromisoformat(str(resets_at).replace("Z", "+00:00"))
    except ValueError:
        return None
    if reset_utc.timestamp() - now <= 0:
        return None
    return oauth.reset_clock_string(
        reset_utc, datetime.fromtimestamp(now, tz=timezone.utc)
    )


def window_reset_text(last_good: dict | None, key: str, now: float) -> str | None:
    """`reset_text` for one of the top-level 5h/7d windows."""
    if not isinstance(last_good, dict):
        return None
    return reset_text(last_good.get(key), now)


def chip_label(label: str, reset: str | None, pct: float | None = None) -> str:
    """The reading for one window, without its percentage: ``5h(⟳2h28m)``.

    THE one place that decides how a window reads — the dashboard's inactive
    rows and the auto view's Next-best rows both draw it, so one account
    cannot read two ways on two screens. Both read a window whose reset has
    passed as ``5h ?`` (``oauth.window_reset_passed``) without asking this.
    The caller appends the pct so it can colour it by severity. The countdown shows whenever it is known, not only
    at 100%: a saturated candidate's worth IS when it comes back.

    A known countdown renders in one fixed-width shape, zero-padded, so the
    ``:`` before the pct lands on the same column across rows whose raw
    countdowns differ in width: under a day AND under 10
    hours, ``{h}h{mm}m`` (``resets 2h 4m`` → ``2h04m``, ``resets 2h`` →
    ``2h00m``); a day or more, OR 10-23 hours with no day component, the
    day-plus shape ``{d}d{hh}h`` (``resets 3d 4h`` → ``3d04h``, ``resets 3d``
    → ``3d00h``, ``resets 14h 4m`` → ``0d14h``, dropping the minute the same
    way a day-plus reading already does). Routing a two-digit hour through
    the day shape instead of zero-padding the hour digit itself keeps every
    reading 5 wide for any window the API serves today (none past 7d)
    without ever writing ``02h04m`` or ``03d04h`` — neither of which any
    caller or test expects. ``resets now``, ``refetching`` and the
    retry/backoff markers ``reset_text`` names a rolled-but-unclaimed window
    with (``"retry 5m"``, ``"429 2m"``) all keep their own
    words: only a string that IS a plain duration (``\\d+[dhms]``, optionally
    two of them) gets zero-padded, so a new marker never needs adding here.

    An unknown reset is a fact worth showing, not a reason to go blank: the
    strategy needs exactly this account activated once to learn it (see
    autoswitch.py's consume-first probe admission), so hiding the gap read as
    "nothing to report" when it meant the opposite. ``?`` keeps the same
    token shape a known reset has (``5h(⟳?):``) so a column of chips still
    lines up — callers compute width from this string, never a literal.

    The one exception: a 5h window with no reported reset AND no usage
    (``pct == 0``, not merely falsy — ``None`` from a caller that never
    passes it must not match) has nothing withheld, the whole window is
    what's left, so it reads its own full duration instead of ``⟳?``. A 5h
    window WITH usage but no reported reset is live and its reset really
    was withheld, and any other window (7d, a scoped model) always keeps
    the plain unknown-reset marker.
    """
    if not reset:
        return "5h(⟳5h00m):" if label == "5h" and pct == 0 else f"{label}(⟳?):"
    countdown = reset.removeprefix("resets ")
    if re.fullmatch(r"\d+[dhms](?:\s\d+[dhms])?", countdown):
        units = {unit: num for num, unit in re.findall(r"(\d+)([dhms])", countdown)}
        days = int(units.get("d", 0))
        hours = int(units.get("h", 0))
        countdown = (
            f"{days}d{hours:02d}h"
            if days or hours >= 10
            else f"{hours}h{int(units.get('m', 0)):02d}m"
        )
    return f"{label}(⟳{countdown}):"


def window_chip_label(last_good: dict | None, key: str, label: str, now: float) -> str:
    """`chip_label` for one of the top-level 5h/7d windows."""
    return chip_label(label, window_reset_text(last_good, key, now))


def format_duration(seconds: float) -> str:
    """Compact duration: "45s", "12m", "2h 13m", "3d 4h"."""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        h, m = divmod(s // 60, 60)
        return f"{h}h {m}m" if m else f"{h}h"
    d, h = divmod(s // 3600, 24)
    return f"{d}d {h}h" if h else f"{d}d"


def format_age(age_s: float | None) -> str | None:
    """Measurement age note ("· 2m ago"); None while comfortably fresh."""
    if age_s is None or age_s < usage_store.SERVE_TTL_S:
        return None
    return f"· {format_duration(age_s)} ago"


def clock_stamp() -> str:
    """HH:MM:SS local-time stamp for the event log."""
    return time.strftime("%H:%M:%S")


def read_engine_state(backup_dir: Path) -> dict:
    """The engine's state file (``<backup_dir>/autoswitch_state.json``), read
    without its lock and never raising: a missing or garbled file reads as no
    state, as the engine's own ``_read_state`` does (one function reads both)."""
    return _read_state_file(backup_dir / STATE_FILENAME)


def switch_bars(snap: AccountsSnapshot) -> dict[str, float]:
    """Each account's own switch threshold, as the engine reads it (`_bars`);
    an account without one is absent and takes the strategy's bar."""
    return {
        acc.number: acc.policy.threshold
        for acc in snap.accounts
        if acc.policy.threshold is not None
    }


def rank_switch_candidates(
    snap: AccountsSnapshot,
    settings: "AutoSwitchSettings",
    now: float,
    active_number: str | None,
    last_active_at: dict | None = None,
    reasons_out: dict | None = None,
    state: dict | None = None,
    probe_cooldown: dict[str, float] | None = None,
    overloaded: bool = False,
    hold_out: dict | None = None,
    backoff: dict[str, float] | None = None,
) -> tuple[list[str], str | None, str, bool]:
    """(ordered, rank_axis, trigger, unmodeled): mirrors the engine's own
    admission and order. THE shared computation -- ``ordered_accounts`` and
    the auto view's "Next best" panel both read off this, never a pass of
    their own. ``reasons_out``, when given, is filled with the engine's own
    plain-words cause for each candidate the pass whose result is used dropped. ``overloaded`` is the engine's verdict that the active was reported
    overloaded or refused (`AutoSwitchEngine.overloaded_account`, which no snapshot carries): the trigger is the tick's `overloaded`. ``hold_out``, when given,
    is filled with ``refusal``, the key of the refusal the tick emits when nobody is picked (``no_peer_refusal`` before the pass,
    ``empty_pass_refusal`` after it), for the pass-ranked strategies; absent under `dynamic`'s and the priority strategy's own passes.
    It also gets ``switch_bar``, the used-% the active is left at. ``backoff`` is the engine's 5xx bars (`_overload_backoff`); the account a burst moved off is barred from ``state``, with or without them
    (`_overload_left`), and the API's refusals are on the rows.
    """
    reasons = {} if reasons_out is None else reasons_out
    models = parse_model_names(settings.model)
    consume_first = settings.strategy in CONSUME_FIRST_STRATEGIES
    usage = {acc.number: acc.usage.decision_value(models) for acc in snap.accounts}
    entries = {acc.number: acc.usage for acc in snap.accounts}
    # The engine's own tick map (`_resolve_thresholds`): `.get` reads the
    # overrides only, `[num]` falls back to the global threshold.
    bars = ThresholdMap(switch_bars(snap), settings.threshold)
    policies = {acc.number: acc.policy for acc in snap.accounts}

    def _capped(num: str | None) -> tuple[str, float] | None:
        """The engine's weekly-cap veto (`_tick_inner`'s `_capped`), on the
        same `weekly_capped`: the active must leave, a candidate is dropped."""
        policy = policies.get(num)
        return weekly_capped(policy.weekly_cap if policy else None, usage.get(num))

    # Capped and quarantined peers drop before the split by kind, as `_tick_inner`
    # does, and so do those at or over their own threshold (`over_own_threshold`,
    # the engine's veto). `quarantine` is keyed by slot number, as `acc.number` is.
    quarantined = (state or {}).get("quarantine")
    quarantined = quarantined if isinstance(quarantined, dict) else {}
    eligible = [
        acc
        for acc in snap.accounts
        if acc.number != active_number
        and acc.number not in quarantined
        and acc.switchable
        and not acc.disabled
        and _capped(acc.number) is None
    ]
    vetoed = {
        acc.number
        for acc in eligible
        if over_own_threshold(acc.number, usage, settings, models, bars)
    }
    candidates = [acc for acc in eligible if acc.number not in vetoed]
    oauth_candidates = [acc.number for acc in candidates if acc.kind != "api_key"]
    api_key_candidates = (
        [acc.number for acc in candidates if acc.kind == "api_key"]
        if settings.include_api_key_accounts
        else []
    )

    def _trigger_for(active_headroom: float | None, active_disabled: bool) -> str:
        if active_disabled:
            return "disabled-active"
        # Nothing is judged in these two states, however long they last.
        if active_number is None:
            return "no-managed-active"
        if not settings.include_api_key_accounts and any(
            acc.number == active_number and acc.kind == "api_key"
            for acc in snap.accounts
        ):
            return "api-key-active"
        if overloaded and active_headroom is not None:
            # The tick reads the burst before its cap and headroom branches: the API itself is not honouring what it reports. An unreadable active
            # stays `unreadable-active`: the burst outranks the headroom read only on the tick's own gates (an API-key active it may not leave, a
            # hold on the active's last reading), which a snapshot cannot see.
            return "overloaded"
        if _capped(active_number) is not None:
            return "weekly-capped"  # a cap is no line: it leaves now, below one too
        dynamic = settings.strategy == "dynamic"
        wall = _departure_wall(active_number, expiring, bars)
        # Each window against its OWN line, as `_tick_inner` judges the active: the
        # active's own bar stands in for the strategy's (`departure_pct`); `dynamic`
        # reads `walled_reading` against its wall.
        departure_pct = bars.get(active_number, settings.threshold)
        if active_headroom is None:
            short_of_line = True
        elif dynamic:
            short_of_line = not _about_to_wall(walled_reading, wall)
        else:
            active_binding = _binding_at(
                usage.get(active_number), settings, models, departure_pct
            )
            short_of_line = (
                not active_binding.over
                if active_binding is not None
                else (100.0 - active_headroom) < departure_pct
            )
        # The tick's own count (`_active_reading_blind`): a stored reading it will not
        # act on while it is short of every line, so no list is claimed from it.
        if short_of_line and _active_reading_blind(entries.get(active_number), now):
            return "active-stale"
        if active_headroom is None:
            return "unreadable-active"
        if dynamic:
            return _classify_dynamic_trigger(active_headroom, wall)
        if short_of_line:
            if settings.strategy == "priority-consume-first":
                return "priority"  # ranks below the line too, by tier
            return (
                settings.strategy
                if settings.strategy in CONSUME_FIRST_STRATEGIES
                else "below-threshold"
            )
        return "at-limit" if active_headroom <= 0 else "proactive"

    def _rank_dynamic_on(
        axis: tuple[str, ...], trigger: str, dropped: bool, no_return: str | None, bars_up: dict
    ) -> tuple[list[str], str | None]:
        """`dynamic`'s own healthy/proactive order, built by `dynamic_candidate_order`
        from the pieces the tick ranks by, never `rank_candidates_pass`: that pass's
        landing gate is a hysteresis MARGIN over the active, which a warm candidate
        with less headroom than a cold one can never clear against an about-to-wall
        active. `last_active_at` comes from the caller (`read_engine_state`, the
        state file the engine writes `lastActiveAt` to on every switch): an unmeasured
        candidate reads cold, as in the engine. `expiring` is priced on the tick's
        model windows, none in a model blackout (a hand-chosen active read widened,
        `dynamic_expiring_walk`), as the tick prices it, also on the unmodeled retry
        (`dropped`, whose cold floor is a tick-only admission and is not applied
        here). The active's own never-widened reading, or the widened one for an
        account the user switched to, picks the healthy arm's walled
        escape, over the candidates the tick's escape admits; where it admits nobody
        the list is the rotation's. For a healthy active short of its wall the caller
        puts the walk's accounts in front. Whether a switch happens now (the step,
        the dwell, the landing floor) is a tick-only decision.
        """
        headroom = _headroom_by_account(usage, axis)
        pool = healthy_peers
        if trigger == "proactive":
            pool = [n for n in oauth_candidates if n != no_return and now >= bars_up.get(n, 0.0)]
        ordered, rank_axis = dynamic_candidate_order(
            pool,
            headroom, usage, entries, bars, last, settings, now,
            current=active_number,
            expiring=expiring,
            trigger=trigger, model_window_dropped=dropped, reasons=reasons,
            raw_active_headroom=walled_reading, models=models,
        )
        return ordered, (rank_axis if ordered else None)

    last_pass: dict = {}   # the readings of the last pass-ranked call, which the hold's refusal is worded from

    def _rank_on(
        axis: tuple[str, ...], trigger: str, dropped: bool, no_return: str | None, bars_up: dict
    ) -> tuple[list[str], str | None]:
        reasons.clear()  # a retried pass replaces the one before it
        if trigger in _UNMODELED_TRIGGERS:
            return [], None
        if settings.strategy == "dynamic" and trigger in ("proactive", "dynamic-healthy"):
            return _rank_dynamic_on(axis, trigger, dropped, no_return, bars_up)
        headroom = _headroom_by_account(usage, axis)
        if settings.strategy == "priority-consume-first" and trigger != "weekly-capped":
            # The engine ranks every trigger through its priority pass alone,
            # a capped active's excepted: strict landing would hold it in place.
            ordered, *_ = rank_priority_candidates(
                oauth_candidates=oauth_candidates,
                usage=usage,
                headroom=headroom,
                current=active_number,
                active_enabled=trigger != "overloaded" and any(
                    acc.number == active_number and acc.switchable and not acc.disabled
                    for acc in snap.accounts
                ),
                settings=settings,
                now=now,
                thresholds=bars,
                policies=policies,
                models=axis,
                overload_backoff=bars_up,
            )
            for num in oauth_candidates:
                if num in ordered:
                    continue
                room = headroom.get(num)
                if room is None:
                    reasons[num] = "usage unreadable"
                elif room <= 0:
                    reasons[num] = "at its limit"
                elif not AutoSwitchEngine._priority_ready(
                    usage.get(num), room, settings, bars[num], axis
                ):
                    reasons[num] = "over the switch threshold"
                else:
                    reasons[num] = "ranks after the active account"
            # The legend names `_rank_priority_candidates`'s own sort key.
            return ordered, ("highest tier, then soonest reset" if ordered else None)
        ordered, any_known, reset_ts, waiting, rank_axis = rank_candidates_pass(
            models=axis,
            trigger=trigger,
            consume_first=consume_first,
            oauth_candidates=oauth_candidates,
            no_return=no_return,
            overload_backoff=bars_up,
            usage=usage,
            headroom=headroom,
            current=active_number,
            active_headroom=headroom.get(active_number),
            settings=settings,
            now=now,
            reasons=reasons,
            entries=entries,
            thresholds=bars,
            probe_cooldown=probe_cooldown,
        )
        if not dropped:   # the tick keeps the FIRST pass's readings when its 5h/7d retry empties too (`_rank_candidates`), so the retry's never replace them
            last_pass.update(any_known=any_known, active_reset_ts=reset_ts, waiting_for_recovery=waiting)
        if settings.strategy == "dynamic" and trigger in _ESCAPE_TRIGGERS and ordered:
            rest = {n: value for n, value in usage.items() if n != active_number}
            ordered, escape_axis = dynamic_escape_order(
                trigger, ordered, headroom, usage, entries, bars, last, settings, now,
                current=active_number,
                expiring=[n for n, _, _ in _walk(
                    [n for n in healthy_peers if n in ordered],
                    rest, _headroom_by_account(rest, models),
                )],
            )
            rank_axis = escape_axis or rank_axis
        return ordered, rank_axis

    model_headroom = _headroom_by_account(usage, models)
    # The primary the engine would walk to, priced on the tick's model windows (a
    # hand-chosen active read widened, `dynamic_expiring_walk`) as the tick prices
    # it, also on the unmodeled retry (`dropped`); it is the wall of the active when
    # it is the active (`_departure_wall`).
    state = state or {}
    burst = _overload_left(state, now)
    backoff = {**(backoff or {}), **burst}
    last = last_active_at or state.get("lastActiveAt")
    last = last if isinstance(last, dict) else {}
    barred = _barred_until(entries, backoff)
    healthy_peers = _healthy_peers(
        settings, state, entries, active_number, oauth_candidates, now, backoff
    )
    active_disabled = next(
        (acc.disabled for acc in snap.accounts if acc.number == active_number), False
    )
    must_leave = active_disabled or _capped(active_number) is not None
    if settings.strategy == "dynamic" and _model_blackout(
        usage, None if must_leave else active_number, healthy_peers, models, bars
    ):
        models = ()  # as the tick's `_axis`
        model_headroom = _headroom_by_account(usage, ())
    by_hand = _newest_switch(state, now) == (active_number, "manual")

    def _walk(peers: list[str], values: dict, headroom: dict) -> list:
        # The engine keeps the latch only while draining is armed, so its key is the switch.
        # Read anew each time: a walk adds to the latch it is given.
        taken_back = _drain_latch(state["drain"]) if "drain" in state else None
        return dynamic_expiring_walk(
            active_number, peers, values, headroom, bars, policies,
            entries, last, settings, now, _burn_rate(state.get("burn"), now), by_hand,
            taken_back,
        )

    walk = _walk(healthy_peers, usage, model_headroom) if settings.strategy == "dynamic" else []
    expiring = [n for n, _, _ in walk]
    active_headroom = _dynamic_active_headroom(
        settings, models, usage, active_number, model_headroom.get(active_number),
        bars,
    )
    # The reading the active is held to its wall by, as the tick takes it (`walled`).
    walled_reading = active_headroom if by_hand else model_headroom.get(active_number)
    trigger = _trigger_for(active_headroom, active_disabled)
    unmodeled = trigger in _UNMODELED_TRIGGERS
    # The tick's `_rank`: the account just left and the barred ones out, then each back
    # in where that leaves nobody and the tick lets it back; each on the models, then on
    # 5h/7d. `dynamic`'s `proactive` (`_dynamic_rank`) asks its bar anew on each of the
    # two and releases it there before it drops the models.
    def _left(
        headroom: dict, active_room: float | None,
        trigger: str = trigger, models: tuple[str, ...] = models,
    ) -> tuple[bool, str | None]:
        if settings.strategy == "priority-consume-first" or active_number is None:
            return False, None
        recovered = left_account_recovered(
            models, state, usage, headroom, active_room, settings, now,
            active_number, thresholds=bars, entries=entries,
        )
        return recovered, no_return_account(
            models, trigger, state, headroom, active_room, recovered, settings,
            active_number, thresholds=bars, usage=usage,
        )

    axes = [(models, False, model_headroom, active_headroom)]
    if models and settings.strategy == "dynamic" and _model_window_binds_everywhere(
        usage, models, settings.threshold, settings.weekly_threshold, bars
    ):
        unmodeled_room = _headroom_by_account(usage, ())
        axes.append(((), True, unmodeled_room, unmodeled_room.get(active_number)))
    # (axis, dropped, barred from this pass, bars up, the account "just left" names)
    if settings.strategy == "dynamic" and trigger == "proactive":
        attempts = []
        for axis, dropped, headroom, active_room in axes:
            recovered, left = _left(headroom, active_room)
            attempts.append((axis, dropped, left, barred, left))
            if left is not None and recovered:
                attempts.append((axis, dropped, None, barred, None))
    else:
        recovered, left = _left(model_headroom, active_headroom)
        releases = [(left, barred)]
        if left is not None and recovered:
            releases.append((None, barred))
        if barred and trigger != "proactive" and _overload_bar_releases(trigger):
            releases.append((left, {}))
        attempts = [
            (axis, dropped, left_out, bars_up, left)
            for left_out, bars_up in releases
            for axis, dropped, *_ in axes
        ]
    for axis, dropped, left_out, bars_up, no_return in attempts:
        ordered, rank_axis = _rank_on(axis, trigger, dropped, left_out, bars_up)
        if ordered:
            break
    # A healthy active short of its wall is left by the walk, so the accounts it names
    # lead, in its order: who takes over now (the tick's ``ahead`` arm), then who
    # follows once the active is spent.
    wall = _departure_wall(active_number, expiring, bars)
    if (
        settings.strategy == "dynamic"
        and trigger == "dynamic-healthy"
        and not _about_to_wall(walled_reading, wall)
    ):
        named: list[str] = []
        rest = {n: value for n, value in usage.items() if n != active_number}
        # With the active spent, the peers alone say whether the models black out.
        after = () if _model_blackout(usage, None, healthy_peers, models, bars) else models
        for values, windows in ((usage, models), (rest, after)):
            taking_over = len(named)
            room = _headroom_by_account(values, windows)
            # Asked again without those named, until it names the active or nobody.
            while rows := _walk([n for n in healthy_peers if n not in named], values, room):
                if rows[0][0] == active_number:
                    break
                named.append(rows[0][0])
        if named:
            ordered = [*named, *(n for n in ordered if n not in named)]
            rank_axis = "soonest 7d reset"
        # With nobody taking over now (a dead login takes over from nobody), the active
        # is left at its wall, where the tick is `proactive`: past an account it cannot
        # enter it goes by that order, not the walk's. Readings are whole percents, so
        # an active that drains leaves earlier, by the walk.
        drains = (
            "drain" in state and not by_hand
            and _drain_latch(state["drain"]).get(active_number, 0.0) <= now  # not taken back
            and _plan_weight(getattr(entries.get(active_number), "plan", None))
            <= DRAIN_S * _burn_rate(state.get("burn"), now)
        )
        if named and not drains and all(entries[n].token_dead() for n in named[:taking_over]):
            _, left = _left(room, wall, "proactive", after)
            if named[0] == left or entries[named[0]].token_dead():
                notes = dict(reasons)
                spent, spent_axis = _rank_on(after, "proactive", False, left, barred)
                if spent:
                    ordered = [*spent, *([left] if left in ordered else [])]
                    rank_axis = spent_axis
                    if left in notes:   # out of this pass's pool, so it wrote no cause
                        reasons.setdefault(left, notes[left])
                else:
                    reasons.clear()
                    reasons.update(notes)
    if (
        not ordered
        and api_key_candidates
        and not unmodeled
        and trigger not in (*CONSUME_FIRST_STRATEGIES, "priority")
    ):
        ordered, rank_axis = [n for n in api_key_candidates if now >= barred.get(n, 0.0)], None
        if not ordered and _overload_bar_releases(trigger):
            ordered = api_key_candidates
    # The tick passes over a ranked account whose stored login is dead.
    dead = [n for n in ordered if entries[n].token_dead()]
    first = ordered[:1]
    ordered = [n for n in ordered if n not in dead]
    # The axis is the first account's; a priority list has one for all.
    if not ordered or (settings.strategy != "priority-consume-first" and ordered[:1] != first):
        rank_axis = None
    if hold_out is not None and not ordered and not unmodeled:
        # The refusal the tick emits when it picks nobody: before the pass when no OAuth peer exists (`no_peer_refusal`), else from the pass's own
        # readings (`empty_pass_refusal`, the model-gated headroom of the OAuth peers). A healthy hold (already consuming soonest, reset unknown,
        # below the line with no peer) is a hold, never a block. `dynamic`'s and the priority strategy's own passes carry no such reading.
        refusal = no_peer_refusal(
            trigger=trigger, active_headroom=active_headroom,
            oauth_candidates=oauth_candidates, api_key_candidates=api_key_candidates,
        )
        if refusal is None and last_pass:
            refusal = empty_pass_refusal(
                trigger=trigger, candidate_headrooms=[model_headroom.get(n) for n in oauth_candidates], **last_pass,
            )
        if vetoed and refusal in ("no-candidates", "all-exhausted", "deliberate-wait"):
            # The tick's `_hold_over_own`: a peer only barred by its own line is neither "no account" nor "all exhausted".
            refusal = "no-qualifying-candidate"
        if refusal is not None:
            hold_out["refusal"] = refusal
    if hold_out is not None:
        hold_out["switch_bar"] = (
            100.0 - _departure_wall(active_number, expiring, bars)
            if settings.strategy == "dynamic"
            else bars[active_number]
        )
    reasons.update(dict.fromkeys(vetoed, "at or over its own threshold"))
    reasons.update(dict.fromkeys(quarantined, "quarantined"))
    reasons.update(dict.fromkeys(dead, "its login is dead"))
    # An API-key account nothing ranked says which way the setting has it.
    api_cause = (
        "API key: last resort only" if settings.include_api_key_accounts
        else "API key, not included"
    )
    for acc in snap.accounts:
        if acc.kind == "api_key" and acc.number not in (active_number, *ordered):
            reasons.setdefault(acc.number, api_cause)
    for num in oauth_candidates:
        if num in ordered or num in dead:
            continue
        if now < barred.get(num, 0.0):
            # A refusal also leaves a `backoff`, which can outlast its `refused_until`;
            # only the state names a burst's account. Under both, the refusal's words.
            reasons[num] = (
                "barred after an overload"
                if num in burst and now >= (entries[num].refused_until or 0.0)
                else "barred after an API refusal"
            )
        elif num == no_return:
            reasons[num] = "just left"
        elif num not in healthy_peers:
            reasons.setdefault(num, "left while its usage was unreadable, not read since")
    return ordered, rank_axis, trigger, unmodeled


def non_candidate_key(acc, now: float) -> tuple:
    """Sort key for a switchable row the engine does not pick (capped, disabled,
    spend-only, unreadable, or refused at its switch line): soonest 7d reset first,
    an unknown one last. `ordered_accounts` and the auto view's panel both call it,
    or the two screens list these rows two ways on one snapshot."""
    ts = _seven_day_reset_ts(acc.usage.last_good, now)
    return (1, float("inf") if ts is None else ts)


def is_no_plan(acc) -> bool:
    """The usage poll answered that no subscription backs this login. An
    unranked one sorts behind even an unswitchable slot, in ``ordered_accounts``
    and the auto view's panel alike."""
    return acc.usage.last_error == "oauth_not_allowed_for_organization"


def ordered_accounts(
    snap: AccountsSnapshot,
    settings: "AutoSwitchSettings",
    now: float,
    last_active_at: dict | None = None,
    state: dict | None = None,
    hold_out: dict | None = None,
) -> list[str]:
    """Every account number, active first, then the rest as the engine's own
    pass would rank them: ranked-and-open, then every other switchable row
    (`non_candidate_key`: refused, capped, disabled, sentinel-blocked,
    spend-only), unswitchable last. THE one order every screen
    renders in -- a screen keeping slot order says so at its own call site.
    ``state`` is the caller's own ``read_engine_state`` read (one file read feeds
    every screen), so ``dynamic``'s warm/cold pass ranks the same way here as it
    does in the "Next best" panel; ``last_active_at`` overrides its ``lastActiveAt``.
    """
    active_number = snap.active_number
    others = [acc for acc in snap.accounts if acc.number != active_number]
    ordered, *_ = rank_switch_candidates(
        snap, settings, now, active_number, last_active_at, state=state, hold_out=hold_out
    )
    ordered_rank = {num: i for i, num in enumerate(ordered)}

    def bucket(acc) -> tuple:
        if not acc.switchable:
            return (4,)
        if acc.number in ordered_rank:
            return (0, ordered_rank[acc.number])
        if is_no_plan(acc):
            return (5,)
        return non_candidate_key(acc, now)

    others.sort(key=lambda a: (bucket(a), a.number))  # matches the auto view's tie-break
    numbers = [acc.number for acc in others]
    # Active pinned first, not ranked among `others`: the engine's own pass
    # (`rank_switch_candidates`) never names the active account a candidate
    # to switch TO, so it has no rank of its own to sort by -- its place
    # here is fixed, with its own "active" label, not a position the
    # ranking axis assigns.
    return ([active_number] if active_number is not None else []) + numbers


__all__ = [
    "ActionResult",
    "REFETCHING",
    "SnapshotSource",
    "format_age",
    "format_duration",
    "last_seen_note",
    "ordered_accounts",
    "rank_switch_candidates",
    "read_engine_state",
    "reset_clock",
    "reset_text",
    "run_action",
    "sentinel_label",
    "clock_stamp",
    "window_pct",
    "window_reset_text",
]
