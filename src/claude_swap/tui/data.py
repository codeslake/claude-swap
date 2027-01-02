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
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from claude_swap import oauth, printer, usage_store
from claude_swap.autoswitch import (
    STATE_FILENAME,
    AutoSwitchEngine,
    _active_reading_blind,
    _apply_weekly_caps,
    _headroom_by_account,
    _models_block_all,
    _seven_day_reset_ts,
    _spend_under_limit,
)
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.lines import (
    BindingWindow,
    binding_window,
    weekly_capped,
    window_line,
)
from claude_swap.models import AccountSnapshot, AccountsSnapshot
from claude_swap.settings import AutoSwitchSettings, parse_model_names
from claude_swap.snapshot_source import SnapshotSource
from claude_swap.switcher import last_seen_note, sentinel_note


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
    """Utilization pct of one window ("five_hour"/"seven_day"), if known."""
    if not isinstance(last_good, dict):
        return None
    window = last_good.get(key)
    if not isinstance(window, dict):
        return None
    pct = window.get("pct")
    return float(pct) if isinstance(pct, (int, float)) else None


def reset_text(window: dict | None, now: float) -> str | None:
    """Live countdown to one window's reset ("resets 2h 13m"), if known.

    Computed from ``resets_at`` at render time — the countdown the API sent
    was correct at *fetch* time and drifts as the measurement ages.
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
        return "resets now"
    return f"resets {format_duration(remaining)}"


def chip_label(label: str, reset: str | None, pct: float) -> str:
    """``7d(⟳3d04h):`` from ``reset_text``'s answer, in one width. ``?`` is an
    unknown reset, but an unused 5h window has its whole length left."""
    if not reset:
        return "5h(⟳5h00m):" if label == "5h" and pct == 0 else f"{label}(⟳?):"
    countdown = reset.removeprefix("resets ")
    if countdown != "now":
        units = {unit: int(n) for n, unit in re.findall(r"(\d+)([dhms])", countdown)}
        days, hours = units.get("d", 0), units.get("h", 0)
        countdown = (f"{days}d{hours:02d}h" if days or hours >= 10
                     else f"{hours}h{units.get('m', 0):02d}m")
    return f"{label}(⟳{countdown}):"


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


# ---------------------------------------------------------------------------
# The engine's ranking, for the screens
# ---------------------------------------------------------------------------


def _engine_rules(**attributes: object) -> AutoSwitchEngine:
    """The engine's rules without an engine, which would take locks: only the
    attributes the called methods read are set."""
    rules = AutoSwitchEngine.__new__(AutoSwitchEngine)
    vars(rules).update(attributes)
    return rules


def read_engine_state(backup_dir: Path) -> dict:
    """The engine's state file as the engine reads it."""
    return _engine_rules(state_path=backup_dir / STATE_FILENAME)._read_state()


STAYING = "active account below its line: staying"


def out_of_rotation(snap: AccountsSnapshot, state: dict, now: float) -> dict[str, str]:
    """Account number to the reason the engine would not switch to it: the
    first that holds of ``disabled``, ``quarantined`` (in the engine's state
    file) and ``login ended``."""
    quarantine = state.get("quarantine")
    quarantined = quarantine if isinstance(quarantine, dict) else {}
    reasons: dict[str, str] = {}
    for acc in snap.accounts:
        if acc.disabled:
            reasons[acc.number] = "disabled"
        elif acc.number in quarantined:
            reasons[acc.number] = "quarantined"
        elif acc.login_expires_at is not None and acc.login_expires_at <= now:
            reasons[acc.number] = "login ended"
    return reasons


def decision_models(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    active_number: str | None,
    *,
    state: dict,
) -> tuple[str, ...]:
    """The model windows a tick on these readings counts: none of the watched
    ones while ``dynamic`` judges them all that leaves no account to work on.
    ``cswap run`` sessions are not read, so no peer is blocked."""
    models = parse_model_names(settings.model)
    if not models or settings.strategy != "dynamic" or active_number is None:
        return models
    out = out_of_rotation(snap, state, now)
    peers = [
        acc.number for acc in snap.accounts
        if acc.number != active_number and acc.switchable
        and acc.number not in out and acc.kind != "api_key"
    ]
    policies = {acc.number: acc.policy for acc in snap.accounts}
    full = _models_block_all(
        {acc.number: acc.usage.ranking_value(now) for acc in snap.accounts},
        active_number, peers, models,
        _engine_rules()._resolve_thresholds(settings, policies=policies),
        settings.weekly_threshold, policies,
        lambda num: False,
    )
    return () if full else models


def rank_switch_candidates(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    active_number: str | None,
    *,
    state: dict,
) -> tuple[list[str], str]:
    """``(ordered, note)``: accounts best first, and the line that says why a
    tick on these readings and this engine state would switch to nobody.
    ``ordered`` can name a spent account to wait on: "Next best" gives it no
    place of its own (``next_best_order``).

    With a note of ``""``, ``ordered`` is whom that tick would switch to. With
    ``STAYING`` it is who would follow: whom the tick would switch to with the
    active account at its line (empty under ``best``, whose rows go by
    headroom already). Any other note comes with an empty list.
    """
    ordered, note = _rank_tick(snap, settings, now, active_number, state=state)
    if note != STAYING or settings.strategy == "best":
        return ordered, note
    at_line = snap
    # Twice: ``dynamic`` can stop counting the model window the first one raises.
    for _ in range(2):
        at_line = _with_active_at_its_line(
            at_line, settings, now, active_number, state=state
        )
    followers, _note = _rank_tick(at_line, settings, now, active_number, state=state)
    return followers, STAYING


def _with_active_at_its_line(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    active_number: str,
    *,
    state: dict,
) -> AccountsSnapshot:
    """``snap`` with the window binding the active account raised to its line,
    on the reading, models and lines a tick judges it by. ``snap`` itself where
    a counted window is at its line already, so that the raise lowers no
    figure, or where none is left.
    """
    active = next(acc for acc in snap.accounts if acc.number == active_number)
    rules = _engine_rules(
        _models=decision_models(snap, settings, now, active_number, state=state)
    )
    line = rules._resolve_thresholds(
        settings, policies={active_number: active.policy}
    )[active_number]
    usage = active.usage.ranking_value(now)
    binding = rules._binding(usage, settings, line)
    if binding is None or binding.over:
        return snap
    label = binding.label
    pct = window_line(label, line, settings.weekly_threshold)

    def raised(window: dict) -> dict:
        window = {**window, "pct": pct}
        # A reset that has come would have the tick read the window as unused.
        if oauth.window_reset_passed(window, now):
            del window["resets_at"]
        return window

    key = {
        oauth.FIVE_HOUR_LABEL: "five_hour",
        "7d": "seven_day",
        oauth.SPEND_LABEL: "spend_window",
    }.get(label)
    if key:
        changed = {key: raised(usage[key])}
    else:  # a per-model window
        changed = {"scoped": [
            raised(s)
            if isinstance(s, dict) and s.get("name") == label
            and isinstance(s.get("pct"), (int, float))
            else s
            for s in usage["scoped"]
        ]}
    entry = replace(active.usage, last_good={**usage, **changed})
    return replace(
        snap,
        accounts=tuple(
            replace(acc, usage=entry) if acc is active else acc
            for acc in snap.accounts
        ),
    )


def _rank_tick(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    active_number: str | None,
    *,
    state: dict,
) -> tuple[list[str], str]:
    """Whom one tick on ``snap`` would switch to, best first, else why nobody.

    Built from the engine's own rules and admitted as ``_tick_inner`` admits.
    Not mirrored: a quarantine released for a replaced login, the waits before
    a move (cooldown, unreadable ticks, idle token, ``dynamic``'s hold while
    work goes on, its way back after a ``/login``, and the hold on a disabled
    account whose login is not saved yet), the new reads before one,
    a ``cswap run`` session's part in whether ``dynamic`` counts the model
    windows, and the checks as a target is entered (a ``cswap run`` session
    that is live or unreadable, another account's login in the slot, a failed
    refresh or switch).
    """
    accounts = {acc.number: acc for acc in snap.accounts}
    current = active_number
    if current not in accounts:
        return [], "no managed active account: nothing judged"
    leaving = accounts[current].disabled_in_use
    if accounts[current].disabled and not leaving:
        return [], "auto-switch paused: the active account is held out"
    if (accounts[current].kind == "api_key" and not leaving
            and not settings.include_api_key_accounts):
        return [], "active account is an API key with no quota to watch: nothing judged"
    rules = _engine_rules(
        _models=parse_model_names(settings.model),
        _models_full=not decision_models(
            snap, settings, now, current, state=state
        ),
    )
    entries = {num: acc.usage for num, acc in accounts.items()}
    usage = {num: entry.ranking_value(now) for num, entry in entries.items()}
    policies = {num: acc.policy for num, acc in accounts.items()}
    measured = _headroom_by_account(usage, rules._decision_models)
    capped, headroom = _apply_weekly_caps(usage, measured, policies)
    thresholds = rules._resolve_thresholds(settings, policies=policies)
    priority = settings.strategy == "priority-consume-first"
    consume_first = settings.strategy in ("consume-first", "dynamic")

    active_headroom = headroom[current]
    binding = rules._binding(usage[current], settings, thresholds[current])
    below = (
        current not in capped and binding is not None and not binding.over
        and active_headroom > 0  # spent, whatever line sits above it
    )
    if leaving:
        trigger = "disabled-active"
    elif (active_headroom is None or below) and _active_reading_blind(
        entries[current], now
    ):
        trigger = "active-stale"
    elif active_headroom is None:
        if _spend_under_limit(usage[current]) is not None:
            return [], "active account is billed by use, under its spend limit: staying"
        trigger = "failover"
    elif current in capped:
        trigger = "weekly-capped"
    elif not below:
        trigger = "at-limit" if active_headroom <= 0 else "proactive"
    elif priority:
        trigger = "priority"
    elif consume_first:
        trigger = "consume-first"
    else:
        return [], STAYING

    switchable = [n for n, a in accounts.items() if a.switchable and not a.disabled]
    out = out_of_rotation(snap, state, now)
    candidates = [n for n in switchable if n != current and n not in out]
    oauth_candidates = [n for n in candidates if accounts[n].kind != "api_key"]

    ordered: list[str] = []
    if trigger == "active-stale":
        ordered = rules._rank_verified_landings(
            oauth_candidates=oauth_candidates, entries=entries, usage=usage,
            headroom=headroom, settings=settings, now=now,
            thresholds=thresholds, policies=policies,
        )
    elif priority:
        ordered, _known, _reset = rules._rank_priority_candidates(
            oauth_candidates=oauth_candidates, usage=usage, headroom=headroom,
            current=current, active_enabled=current in switchable,
            settings=settings, now=now, thresholds=thresholds,
            policies=policies,
        )
    # At its cap with no tier to take over, priority moves as any escape does.
    if (trigger != "active-stale" and not ordered and (not priority or (
            trigger in ("weekly-capped", "disabled-active") and current in capped))):
        recovered = rules._left_account_recovered(
            state, usage, headroom, active_headroom, settings, now, current,
            thresholds=thresholds, entries=entries,
        )
        no_return = rules._no_return_account(
            trigger, state, headroom, active_headroom, recovered, settings,
            current, usage=usage, thresholds=thresholds, entries=entries,
        )

        def ranked(
            barred: str | None, among=oauth_candidates, read=usage, room=headroom
        ) -> list[str]:
            return rules._rank_candidates(
                trigger=trigger, consume_first=consume_first,
                oauth_candidates=among, no_return=barred,
                usage=read, headroom=room, current=current,
                active_headroom=active_headroom, settings=settings, now=now,
                thresholds=thresholds,
            )[0]

        ordered = ranked(no_return)
        if no_return is not None and not ordered and recovered:
            ordered = ranked(None)
        own = measured[current]
        if (trigger in ("at-limit", "weekly-capped", "disabled-active")
                and not priority
                and own is not None and own <= 0):
            # As the engine does for a spent account: a peer only throttled
            # since its last reading is judged on it, behind the measured ones.
            last = {
                num: value
                for num in oauth_candidates
                if usage[num] is None
                and (value := entries[num].last_resort_value(
                    rules._decision_models
                )) is not None
            }
            _, room = _apply_weekly_caps(
                last, _headroom_by_account(last, rules._decision_models), policies
            )
            # No bar: the engine's covers no move off a spent account.
            ordered += ranked(
                None, list(last), {**usage, **last}, {**headroom, **room}
            )
    if accounts[current].kind == "api_key" and not leaving:
        # An API key is left only for an account below its switch lines.
        ordered = [
            n for n in ordered
            if rules._priority_ready(usage[n], headroom[n], settings, thresholds[n])
        ]
        if not ordered:
            return [], "staying on the API key until an account is below its switch lines"
    # The last resort, for an account that has to be left now.
    elif (
        not ordered
        and settings.include_api_key_accounts
        and trigger in (
            "proactive", "at-limit", "failover", "weekly-capped", "disabled-active"
        )
    ):
        ordered = [n for n in candidates if accounts[n].kind == "api_key"]
    # Nothing can serve.
    own = measured[current]
    spent = own is not None and own <= 0
    if (not ordered and trigger in ("at-limit", "weekly-capped", "disabled-active")
            and (spent or current in capped)):
        ordered = rules._paused_landings(
            oauth_candidates, current, capped=capped, usage=usage,
            measured=measured, policies=policies, thresholds=thresholds,
            settings=settings, now=now, spent=spent,
        )
    if ordered:
        return ordered, ""
    # These two move an account that is below its line, so with no one better it stays.
    if trigger in ("consume-first", "priority"):
        return [], STAYING
    if trigger == "active-stale":
        return [], "no candidate qualifies on the last readings"
    return [], "no candidate qualifies"


def binding_of(
    acc: AccountSnapshot,
    settings: AutoSwitchSettings,
    models: tuple[str, ...],
    now: float,
    *,
    refusal: bool = True,
) -> BindingWindow | None:
    """The window holding ``acc`` back, against its own switch line (else the
    global one), on the reading and window set the engine ranks by.
    ``refusal`` off leaves out the 100% a refused probe stands for, so only
    what the reading says is named."""
    line = acc.policy.threshold
    windows = oauth.relevant_windows(acc.usage.ranking_value(now), models)
    return binding_window(
        [w for w in windows if refusal or w[0] != oauth.REJECTED_LABEL],
        settings.threshold if line is None else line,
        settings.weekly_threshold,
        scale=settings.threshold,
    )


def _spent_or_capped(
    acc: AccountSnapshot, models: tuple[str, ...], now: float
) -> bool | None:
    """Whether ``acc`` is spent (no headroom) or at its weekly cap, None where
    there is no reading to tell by."""
    if acc.usage.sentinel is not None:
        return None
    reading = acc.usage.ranking_value(now)
    if weekly_capped(acc.policy.weekly_cap, reading):
        return True
    headroom = oauth.account_headroom(reading, models)
    return None if headroom is None else headroom <= 0


def _back_at(
    snap: AccountsSnapshot, settings: AutoSwitchSettings, now: float
) -> Callable[[AccountSnapshot], float]:
    """When an account can serve again, by the engine's rule, inf where unknown."""
    rules = _engine_rules(_models=parse_model_names(settings.model))
    lines = rules._resolve_thresholds(
        settings, policies={acc.number: acc.policy for acc in snap.accounts}
    )

    def back(acc: AccountSnapshot) -> float:
        ts = rules._usable_at(
            acc.usage.ranking_value(now), acc.policy.weekly_cap,
            lines[acc.number], settings, now,
        )
        return float("inf") if ts is None else ts

    return back


def next_best_order(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    ranked: list[str],
    *,
    state: dict,
) -> list[str]:
    """Every switchable account but the active one, in the order "Next best"
    lists them: ``ranked`` (``rank_switch_candidates``) first, then those with
    room, by headroom against their own switch lines. Spent accounts and those
    at their weekly cap follow, the one that can serve again soonest first and
    an unknown moment last, any that ``ranked`` names to wait on included.
    Behind them stand the accounts with no reading to judge. Those out of
    rotation stand last, together by reason."""
    models = decision_models(snap, settings, now, snap.active_number, state=state)
    out = out_of_rotation(snap, state, now)
    place = {number: i for i, number in enumerate(ranked)}
    back = _back_at(snap, settings, now)

    def key(acc: AccountSnapshot) -> tuple:
        named = place.get(acc.number, len(place))
        if acc.usage.sentinel is not None:
            tier = (2, 0.0)
        elif _spent_or_capped(acc, models, now):
            # A name to wait on is no pick: it goes by when it is back.
            named, tier = len(place), (1, back(acc))
        elif (binding := binding_of(acc, settings, models, now)) is None:
            tier = (3, 0.0)
        else:
            tier = (0, -binding.line_headroom)
        return named, out.get(acc.number, ""), tier, acc.number

    others = [
        acc for acc in snap.accounts
        if acc.number != snap.active_number and acc.switchable
    ]
    return [acc.number for acc in sorted(others, key=key)]


def ordered_accounts(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    *,
    state: dict,
) -> list[str]:
    """Every account number in the one order the screens list them: the active
    account, then the order of "Next best", then those that cannot be switched
    to."""
    ranked, _note = rank_switch_candidates(
        snap, settings, now, snap.active_number, state=state
    )
    rows = next_best_order(snap, settings, now, ranked, state=state)
    active = [a.number for a in snap.accounts if a.number == snap.active_number]
    listed = {*active, *rows}
    return active + rows + [a.number for a in snap.accounts if a.number not in listed]


def order_name(
    snap: AccountsSnapshot,
    settings: AutoSwitchSettings,
    now: float,
    ranked: list[str],
    shown: list[str],
    *,
    rotation: list[str],
    models: tuple[str, ...],
) -> str:
    """What the "Next best" rows are sorted by, ``""`` where no one key holds.

    Spent and capped accounts are left out of ``ranked`` and ``shown`` first:
    they stand by when they are back, not where the engine named them.

    Where every row in ``rotation`` (those not out of it, in the order drawn)
    that has a reading is spent or at its weekly cap, and ``ranked`` adds none
    without one but API keys, the name is "soonest 7d reset" where their 7d
    resets run in order, else "soonest back", each with at least one time
    known, else ``""``. Where ``ranked`` does add one, no 7d reset is named.

    Otherwise ``ranked`` is whom the engine would switch to, or who would
    follow; with nobody there, or only API keys, which have no quota to sort
    by, the rows go by headroom.
    ``shown`` is those and the rows nothing sets apart, in the order drawn: the
    name is read off them, since a strategy does not always sort by its own key
    (accounts all over their lines go by room).
    """
    accounts = {acc.number: acc for acc in snap.accounts}

    def in_order(keys: list) -> bool:
        return keys == sorted(keys)

    def reset(reading: object) -> float:
        ts = _seven_day_reset_ts(reading, now)
        return float("inf") if ts is None else ts

    def unspent(numbers: list[str]) -> list[str]:
        return [n for n in numbers if not _spent_or_capped(accounts[n], models, now)]

    ranked, shown = unspent(ranked), unspent(shown)
    spent = {
        n: answer for n in rotation
        if (answer := _spent_or_capped(accounts[n], models, now)) is not None
    }
    all_spent = bool(spent) and all(spent.values())
    # A pick with no trusted reading (throttled since) may have room.
    keys_alone = all(accounts[n].kind == "api_key" for n in ranked)
    if all_spent and keys_alone:
        resets = [reset(accounts[n].usage.ranking_value(now)) for n in spent]
        if in_order(resets) and min(resets) < float("inf"):
            return "soonest 7d reset"
        # The rows run by these moments already.
        back = _back_at(snap, settings, now)
        known = min(back(accounts[n]) for n in spent) < float("inf")
        return "soonest back" if known else ""
    if settings.strategy == "best" or keys_alone:
        return "most headroom"
    readings = [accounts[n].usage.ranking_value(now) for n in shown]

    if settings.strategy == "priority-consume-first":
        if in_order([
            (-accounts[n].policy.priority, reset(reading))
            for n, reading in zip(shown, readings)
        ]):
            return "priority"
    elif all_spent:
        return ""  # ``shown`` holds no trusted reading to take a reset from
    elif in_order([reset(reading) for reading in readings]):
        return "soonest 7d reset"
    room = [oauth.account_headroom(reading, models) for reading in readings]
    if in_order([-h for h in room if h is not None]):
        return "most headroom"
    return ""


__all__ = [
    "ActionResult",
    "SnapshotSource",
    "binding_of",
    "chip_label",
    "decision_models",
    "next_best_order",
    "order_name",
    "ordered_accounts",
    "format_age",
    "format_duration",
    "last_seen_note",
    "out_of_rotation",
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
