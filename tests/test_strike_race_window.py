"""A quarantine with no exit, enterable by a race.

`_row_eligible` refuses a struck row and a strike bound to a login clears only
when the stored login moves off the refused one, so a quarantined slot can
never reach a fetch that would prove it alive. The strike can be a race artifact: not from the consume gate (both
POST sites hold `.consume-N.lock` now), but from a concurrent Claude Code or a
sibling machine rotating the same lineage, outside every lock cswap holds. The dead direction is pinned first and deliberately: this guard
trades a false alarm for a silent failure if it is one line too wide.
"""
from __future__ import annotations

import json
from dataclasses import replace

import pytest

from claude_swap import oauth
from claude_swap.autoswitch import SwitchEvent, TickOutcome
from claude_swap.json_output import USAGE_API_KEY, USAGE_TOKEN_EXPIRED
from claude_swap.usage_store import (
    AUTH_DEAD_STRIKES,
    BACKOFF_BASE_S,
    FetchRecord,
    UsageEntry,
    UsageStore,
    _row_eligible,
    with_sentinel,
)
from tests.test_autoswitch import EngineHarness, _usage

IDENT = {"1": ("a@x.com", "")}

#: A wide gap between the last success and the strike. The doubt has no time
#: bound, so the cases below supply a gap themselves to show that its width
#: does not end the doubt.
WIDE_GAP_S = 600.0


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(tmp_path, clock):
    return UsageStore(tmp_path / "cache", clock=clock)


def _row(fetched_at, strikes=AUTH_DEAD_STRIKES):
    return {"authDeadStrikes": strikes, "fetchedAt": fetched_at}


def test_a_sibling_machines_rotation_is_doubted_however_long_ago_it_was():
    """MEASURED on a three-machine fleet: one host quarantined a HEALTHY
    account and stayed there.

        fetchedAt  t+0       the last time this host's copy answered
        refused    t+6600s   one invalid_grant, 6600s later
        strikes    1
        the other two hosts polled the same account successfully all night

    The credential was not dead — a sibling had rotated the lineage, so this
    host's copy was simply the spent predecessor. That is the racer this
    window's own comment names, and a sibling rotates on ITS schedule: hours,
    not minutes. A 600s width therefore fails in exactly the case it was
    written for.

    THE COUNT IS WHAT BOUNDS THE COST, as the constant's comment already says.
    Doubt permits one POST that returns a verdict: it succeeds and saves a login
    that moved off the refused one, which clears the strike, or it lands a
    second strike no window excuses. One extra request, once, and the fleet's
    own answer decides which.
    """
    hours = 6_600.0
    entry = UsageEntry(auth_dead_strikes=AUTH_DEAD_STRIKES,
                       fetched_at=1_000.0)
    assert not entry.token_dead(), (
        "a first strike %.0fs after a success stayed quarantined; on a shared "
        "account that gap is a sibling's rotation, not a dead lineage" % hours)
    assert _row_eligible(_row(1_000.0),
                         now=1_000.0 + hours + 3_600,
                         respect_plans=False), (
        "the doubted row never reaches the fetch that would settle it")


# --- the dead direction: a real quarantine must survive all of this ---

def test_a_row_that_never_had_a_reading_is_dead_at_the_first_strike():
    entry = UsageEntry(auth_dead_strikes=AUTH_DEAD_STRIKES, fetched_at=None)
    assert entry.token_dead()
    assert not _row_eligible(_row(None), now=9_999.0, respect_plans=False)


def test_an_unstruck_row_is_unaffected_by_the_window():
    """CONTROL: the guard must not be what makes a healthy row healthy."""
    entry = UsageEntry(auth_dead_strikes=0, fetched_at=1_000.0)
    assert not entry.token_dead()
    # `token_dead` returns before the guard when unstruck, so that assert
    # alone survives every mutation of it. This call does traverse it.
    assert _row_eligible(_row(1_000.0, strikes=0), now=9_999.0,
                         respect_plans=False)


# --- the race direction: the shape measured on a live host ---

def test_a_strike_moments_after_a_success_is_not_read_as_dead():
    """310 s inside a 600 s window, the gap seen in the field."""
    entry = UsageEntry(auth_dead_strikes=AUTH_DEAD_STRIKES,
                       fetched_at=1_000.0)
    assert not entry.token_dead(), (
        "a lineage that answered 310s before it was struck was condemned"
    )


def test_a_suspected_race_is_fetched_again():
    """The escape. Display alone would leave the row quarantined forever —
    only eligibility lets the fetch that moves the stored login happen."""
    assert _row_eligible(_row(1_000.0), now=9_999.0,
                         respect_plans=False), (
        "a suspected race stayed locked out of the fetch that would settle it"
    )


def test_the_retry_that_fails_again_makes_the_strike_stick(store, clock):
    """The guard must not loop. Nothing about the SECOND strike's gap excuses
    it: what ends the doubt is that a strike already stands, so the count
    reaches two — end to end through the store, not by hand."""
    store.record({"1": FetchRecord(usage={"five_hour": {"utilization": 1}})},
                 IDENT)
    clock.advance(310)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    assert not store.entries(IDENT)["1"].token_dead(), (
        "PREMISE: the first strike must be doubted"
    )

    clock.advance(WIDE_GAP_S + 1)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    entry = store.entries(IDENT)["1"]
    assert entry.token_dead(), (
        f"a lineage that failed TWICE was still excused as a race "
        f"(second strike {WIDE_GAP_S + 311:.0f}s after its last success): "
        f"fetched_at={entry.fetched_at}"
    )


@pytest.mark.parametrize("gap,strikes,relogin", [
    (310, AUTH_DEAD_STRIKES, False),
    # THE WIDE-GAP CASE. A wide gap does not render the relogin banner: a
    # sibling machine rotates on its own schedule.
    (WIDE_GAP_S + 1, AUTH_DEAD_STRIKES, False),
    # The positive control, and what still ends the doubt: a SECOND strike.
    (310, AUTH_DEAD_STRIKES + 1, True),
])
def test_the_sentinel_tracks_the_window(
    gap, strikes, relogin, temp_home, mock_claude_config, sample_sequence_data, monkeypatch,
):
    """What the owner actually sees. The guard sits before `token_dead`'s
    fingerprint compare, so `_entry_token_dead` answers False and the collector
    sets no sentinel — but that is a chain of four calls, and reasoning it
    through is not the same as running it."""
    from unittest.mock import patch

    from claude_swap.credentials import ActiveCredentials
    from claude_swap.json_output import USAGE_RELOGIN_REQUIRED
    from claude_swap.switcher import ClaudeAccountSwitcher

    creds = json.dumps({"claudeAiOauth": {
        "accessToken": "sk-a", "refreshToken": "rt-a", "expiresAt": 99999999999000}})
    sample_sequence_data["accounts"]["2"]["email"] = "b@example.com"
    s = ClaudeAccountSwitcher()
    s._setup_directories()
    s._write_json(s.sequence_file, sample_sequence_data)
    idents = {"2": ("b@example.com", "")}

    # A success, then a strike 310 s later on the SAME stored bytes.
    s._usage_store.record({"2": FetchRecord(usage={"five_hour": {"utilization": 5}})},
                          idents)
    row = s._usage_store._read_rows()["2"]
    row["lastAttemptAt"] = row["struckAt"] = row["fetchedAt"] + gap
    row["authDeadStrikes"] = strikes
    row["struckFingerprint"] = oauth.credential_fingerprint(creds)
    s._usage_store._write_rows({"2": row})

    s._write_account_credentials("2", "b@example.com", creds)
    monkeypatch.setattr(s, "_read_active_credentials",
                        lambda: ActiveCredentials(creds, False, False))
    monkeypatch.setattr(s, "_named_account", lambda: ("b@example.com", ""))
    with patch.object(s, "current_account_number", return_value="2"):
        entries = s._collect_usage_entries(s._build_accounts_info(), fetch=set())

    # `is None`, not `!=`: a negative over a six-way sentinel enum keeps
    # passing if the row starts hitting a DIFFERENT sentinel for an unrelated
    # reason. The positive row is the control that the branch is reached.
    expected = USAGE_RELOGIN_REQUIRED if relogin else None
    assert entries["2"].sentinel == expected, (
        f"gap={gap:.0f}s rendered {entries['2'].sentinel!r}"
    )


def test_only_the_FIRST_strike_is_ever_doubted(store, clock):
    """The COUNT is the whole bound now, so it carries the cost cap alone: a
    second rejection is dead however recent the last success was, or a dead
    grant would be re-POSTed forever."""
    store.record({"1": FetchRecord(usage={"five_hour": {"utilization": 1}})}, IDENT)
    clock.advance(10)
    for _ in range(2):
        store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                     IDENT)
    entry = store.entries(IDENT)["1"]
    assert entry.token_dead(), (
        "a second rejection was excused, so a dead grant keeps being POSTed"
    )


# --- the doubt must survive an attempt that carries no new evidence ---

def test_a_transient_retry_does_not_erase_the_doubt(store, clock):
    """The bound that makes the guard worth having. `lastAttemptAt` advances
    on EVERY attempt while `fetchedAt` moves only on a success, so measuring
    the gap between them lets a timeout — which is no evidence about the
    token — widen a doubted strike out of its own window. One invalid_grant
    plus one network blip would then quarantine a healthy account for good,
    which is the state this guard exists to prevent."""
    store.record({"1": FetchRecord(usage={"five_hour": {"utilization": 1}})}, IDENT)
    clock.advance(310)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    assert not store.entries(IDENT)["1"].token_dead(), "PREMISE: doubted"

    clock.advance(WIDE_GAP_S + 1)
    store.record({"1": FetchRecord(error="http-429")}, IDENT)
    entry = store.entries(IDENT)["1"]
    assert entry.auth_dead_strikes == AUTH_DEAD_STRIKES, (
        "PREMISE: a transient error must not advance the strike count"
    )
    assert not entry.token_dead(), (
        "a timeout carried no evidence about the token and still turned a "
        "doubted strike into a permanent quarantine"
    )
    # PACED, not free. Surviving a transient is only safe because the failure
    # backoff still holds the row off; without it a doubted row would be
    # re-POSTed every collect pass forever. Measured just UNDER a base
    # interval rather than at `now`, where any backoff at all passes and a
    # one-second one would slip through. Under, not on: `_row_eligible` uses
    # a strict `now < backoff_until`, so landing exactly on the boundary
    # would read as eligible.
    assert not _row_eligible(store._read_rows()["1"],
                             now=clock.now + BACKOFF_BASE_S - 1,
                             respect_plans=False), (
        "the doubt survived the transient AND the pacing that bounds it"
    )
    # DISPLAY IS THE LESSER HALF. A fetch is what moves the stored login off
    # the refused one, so the row must stay ELIGIBLE — `now` is past the
    # failure backoff so the strike guard is the only thing that can veto.
    assert _row_eligible(store._read_rows()["1"], now=clock.now + 100_000,
                         respect_plans=False), (
        "a doubted row was locked out of the fetch that would settle it"
    )


def test_a_lease_taken_and_never_recorded_does_not_erase_the_doubt(store, clock):
    """`reserve` stamps `lastAttemptAt` BEFORE the fetch, so a collector that
    is killed mid-fetch widens the gap having learned nothing at all."""
    store.record({"1": FetchRecord(usage={"five_hour": {"utilization": 1}})}, IDENT)
    clock.advance(310)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    clock.advance(WIDE_GAP_S + 1)
    assert store.reserve(["1"], IDENT, respect_plans=False), (
        "PREMISE: a doubted row must still be eligible to retry"
    )
    assert not store.entries(IDENT)["1"].token_dead(), (
        "a lease nobody ever recorded a result for condemned the token"
    )


def test_a_row_struck_before_the_field_existed_keeps_its_doubt(store, clock):
    """THE UPGRADE. A row struck with no `struckAt` keeps its doubt: a
    condemned row is never fetched, so condemning it would cut it off."""
    store._write_rows({"1": {
        "email": "a@x.com", "organizationUuid": "",
        "authDeadStrikes": AUTH_DEAD_STRIKES,
        "struckFingerprint": "sha256:a",
        "fetchedAt": clock.now, "lastAttemptAt": clock.now + 310,
    }})
    assert not store.entries(IDENT)["1"].token_dead(), (
        "upgrading condemned a row the previous release was doubting"
    )
    assert _row_eligible(store._read_rows()["1"], now=clock.now + 100_000,
                         respect_plans=False), (
        "upgrading locked a doubted row out of the fetch that would clear it"
    )

    # AND IT MUST SURVIVE TAKING THAT RETRY, whose timeout is no evidence.
    clock.advance(700)
    assert store.reserve(["1"], IDENT, respect_plans=False)
    store.record({"1": FetchRecord(error="timeout")}, IDENT)
    entry = store.entries(IDENT)["1"]
    assert entry.auth_dead_strikes == AUTH_DEAD_STRIKES, "PREMISE: still one strike"
    assert not entry.token_dead(), (
        "a legacy row lost its doubt to a timeout, which is evidence of "
        "nothing, so the quarantine became permanent after one retry"
    )


def test_a_row_carrying_struck_at_is_read_by_the_reading_alone(store, clock):
    """An older build's stamp, here older than the reading, decides nothing."""
    store._write_rows({"1": {
        "email": "a@x.com", "organizationUuid": "",
        "authDeadStrikes": AUTH_DEAD_STRIKES,
        "struckFingerprint": "sha256:a",
        "fetchedAt": clock.now, "lastAttemptAt": clock.now - 10,
        "struckAt": clock.now - 10,
    }})
    assert not store.entries(IDENT)["1"].token_dead()
    clock.advance(700)  # stale, and past the unleased attempt's window
    assert store.reserve(["1"], IDENT, respect_plans=False)


def test_a_strike_leaves_no_stale_stamp_for_an_older_build(store, clock):
    """An older build doubts a first strike only if `struckAt`, or
    `lastAttemptAt` without one, is at or after `fetchedAt`. A stamp left from
    an earlier strike would condemn this one there."""
    store._write_rows({"1": {
        "email": "a@x.com", "organizationUuid": "",
        "authDeadStrikes": 0, "struckAt": clock.now - 1_000,
    }})
    store.record({"1": FetchRecord(usage={"five_hour": {"utilization": 1}})}, IDENT)
    clock.advance(310)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    row = store._read_rows()["1"]
    assert (row.get("struckAt") or row["lastAttemptAt"]) >= row["fetchedAt"]


# --- the engine decides on a doubted slot as on a refused one ---

IDENTS = {str(n): (f"{c}@example.com", "") for n, c in ((1, "a"), (2, "b"), (3, "c"))}


def _accounts(temp_home, monkeypatch, **settings) -> EngineHarness:
    monkeypatch.setattr("claude_swap.oauth.fetch_oauth_profile", lambda *a, **k: None)
    h = EngineHarness(temp_home, **settings)
    for num, (email, _org) in IDENTS.items():
        h.seed(int(num), email, expires_at=99_999_999_999_000)
    h.make_live("a@example.com", 1)
    monkeypatch.setattr(h.switcher, "_live_session_pids", lambda *a: [])
    return h


def _record(h, num: str, **outcome) -> None:
    h.switcher._usage_store.record({num: FetchRecord(**outcome)}, IDENTS)


def _entries(h) -> dict:
    return h.switcher._usage_store.entries(IDENTS)


def _refuse(h, num: str) -> None:
    creds = h.switcher.read_account_credentials(num, IDENTS[num][0])
    _record(h, num, error="invalid_grant",
            struck_fp=oauth.credential_fingerprint(creds))


def _rotate(h, num: str) -> None:
    h.switcher._write_account_credentials(num, IDENTS[num][0], json.dumps({
        "claudeAiOauth": {"accessToken": "sk-new", "refreshToken": "rt-new"},
    }))


def _collect(h) -> dict:
    return h.switcher._collect_usage_entries(
        h.switcher._build_accounts_info(), set()
    )


def test_a_struck_row_gives_switch_decisions_no_reading(store):
    store.record({"1": FetchRecord(usage=_usage(10))}, IDENT)
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    entry = store.entries(IDENT)["1"]
    assert not entry.token_dead(), "PREMISE: doubted"

    assert entry.decision_value() is None
    assert with_sentinel(entry, USAGE_TOKEN_EXPIRED).decision_value() is None
    assert with_sentinel(entry, USAGE_API_KEY).decision_value() == USAGE_API_KEY
    walled = replace(entry, walled=True).decision_value()
    assert walled["five_hour"]["pct"] == 100.0


def test_a_struck_row_held_for_another_machine_keeps_its_reading(store):
    store.record({"1": FetchRecord(error="invalid_grant", struck_fp="sha256:a")},
                 IDENT)
    store.adopt({"1": (_usage(10), 0.0)}, IDENT, hold_s=600.0)

    assert store.entries(IDENT)["1"].decision_value() == _usage(10)


@pytest.mark.parametrize("trigger", [
    "proactive", "consume-first", "alternation", "failover",
])
def test_no_trigger_lands_on_a_doubted_slot(temp_home, monkeypatch, trigger):
    """Slot 2 has the best stored reading and one refusal; slot 3 is healthy."""
    settings = {
        "consume-first": {"strategy": "consume-first"},
        "alternation": {"strategy": "dynamic"},
        "failover": {"unhealthy_ticks": 1},
    }.get(trigger, {})
    h = _accounts(temp_home, monkeypatch, **settings)
    soon, later, last = (
        "2024-01-05T00:00:00Z", "2024-01-08T00:00:00Z", "2024-01-09T00:00:00Z"
    )
    resets = (last, soon, later) if trigger == "consume-first" else (None,) * 3
    active = {"proactive": 95, "consume-first": 40, "alternation": 50}.get(trigger)

    def reading(pct, weekly_reset):
        usage = _usage(pct)
        if weekly_reset:
            usage["seven_day"]["resets_at"] = weekly_reset
        return usage

    if active is not None:
        _record(h, "1", usage=reading(active, resets[0]))
    else:
        _record(h, "1", error="http-403")
    _record(h, "2", usage=reading(10, resets[1]))
    _record(h, "3", usage=reading(30, resets[2]))
    h.clock.advance(60)
    _refuse(h, "2")
    if trigger == "alternation":
        since = {"1": h.clock.now - 60, "2": h.clock.now - 120,
                 "3": h.clock.now - 180}
        (h.switcher.backup_dir / "autoswitch_state.json").write_text(json.dumps({
            "schemaVersion": 1, "lastActiveAt": since,
            "alternation": {"account": "1", "since": since["1"],
                            "anchor": 30.0, "rise": 0.0, "ran": False},
        }))
    assert not _entries(h)["2"].token_dead(), "PREMISE: doubted"

    h.tick_with_entries(_entries(h))

    assert h.active_number() == 3
    assert next(
        e for e in h.events if isinstance(e, SwitchEvent)
    ).trigger == trigger


def test_a_doubted_active_slot_with_an_expired_token_is_not_idle_held(
    temp_home, monkeypatch
):
    h = _accounts(temp_home, monkeypatch, unhealthy_ticks=1)
    (h.temp_home / ".claude" / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {"accessToken": "sk-live", "refreshToken": "rt-live",
                          "expiresAt": 1000},
    }))
    for num in IDENTS:
        _record(h, num, usage=_usage(10))
    h.clock.advance(10)
    _refuse(h, "1")  # its backoff keeps this tick's fetch off the row
    monkeypatch.setattr(
        "claude_swap.oauth.try_fetch_usage_for_account",
        lambda *a, **k: oauth.UsageOutcome(_usage(10)),
    )

    assert h.engine.tick() is TickOutcome.SWITCHED
    assert h.active_number() != 1


def test_a_doubted_active_slot_that_then_429s_fails_over(temp_home, monkeypatch):
    h = _accounts(temp_home, monkeypatch, unhealthy_ticks=1)
    _record(h, "1", usage=_usage(70))
    h.clock.advance(400)
    for num in ("2", "3"):
        _record(h, num, usage=_usage(10))
        _record(h, num, error="network")  # trusted, but no verified landing
    _refuse(h, "1")
    _record(h, "1", error="http-429")

    assert h.tick_with_entries(_entries(h)) is TickOutcome.SWITCHED
    assert next(
        e for e in h.events if isinstance(e, SwitchEvent)
    ).trigger == "failover"


# --- a doubted strike goes once no stored source holds the generation ---


def test_a_doubted_strike_clears_once_no_stored_source_holds_the_generation(
    temp_home, monkeypatch
):
    h = _accounts(temp_home, monkeypatch)
    for num in IDENTS:
        _record(h, num, usage=_usage(10))
    h.clock.advance(60)
    _refuse(h, "1")  # bound to the backup's generation; the live one differs
    _refuse(h, "2")
    _rotate(h, "2")
    assert _entries(h)["2"].in_backoff(h.clock.now)

    entries = _collect(h)

    assert entries["2"].auth_dead_strikes == 0
    assert entries["2"].decision_value() == _usage(10)
    # The active slot's backup still holds the refused generation.
    assert entries["1"].auth_dead_strikes == 1
    assert entries["1"].sentinel is None
    assert not entries["1"].token_dead()


def test_a_doubted_strike_is_kept_while_the_backup_cannot_be_read(
    temp_home, monkeypatch
):
    h = _accounts(temp_home, monkeypatch)
    _record(h, "2", usage=_usage(10))
    _refuse(h, "2")
    info = h.switcher._build_accounts_info()
    monkeypatch.setattr(
        h.switcher, "_read_account_credentials_ex", lambda *a, **k: ("", True)
    )
    _rotate(h, "2")

    entry = h.switcher._collect_usage_entries(info, set())["2"]

    assert entry.auth_dead_strikes == 1
    assert entry.sentinel is None


def test_a_strike_the_fetch_binds_to_a_gone_generation_goes_in_the_same_pass(
    temp_home, monkeypatch
):
    h = _accounts(temp_home, monkeypatch)
    _record(h, "2", usage=_usage(10))
    h.clock.advance(1000)
    monkeypatch.setattr(
        h.switcher, "_fetch_account_usage",
        lambda *a, **k: FetchRecord(error="invalid_grant", struck_fp="sha256:gone"),
    )

    entry = h.switcher._collect_usage_entries(
        h.switcher._build_accounts_info(), {"2"}
    )["2"]

    assert entry.last_error == "invalid_grant", "PREMISE: it was fetched"
    assert entry.auth_dead_strikes == 0


def test_the_scan_after_the_fetch_reads_the_live_login_again(
    temp_home, monkeypatch
):
    """The login rotates while its refresh is out: the refused generation is
    gone, though the bytes this pass started with still hold it."""
    h = _accounts(temp_home, monkeypatch)
    _record(h, "1", usage=_usage(10))
    h.clock.advance(1000)
    live = h.temp_home / ".claude" / ".credentials.json"
    struck = oauth.credential_fingerprint(live.read_text())

    def refuse_a_rotated_login(*a, **k):
        live.write_text(_dated("rotated", 4_100_000_000_000))
        return FetchRecord(error="invalid_grant", struck_fp=struck)

    monkeypatch.setattr(h.switcher, "_fetch_account_usage", refuse_a_rotated_login)

    entry = h.switcher._collect_usage_entries(
        h.switcher._build_accounts_info(), {"1"}
    )["1"]

    assert entry.last_error == "invalid_grant", "PREMISE: it was fetched"
    assert entry.auth_dead_strikes == 0


# --- a login in hand ---


def _dated(tag: str, refresh_expires_at: int) -> str:
    return json.dumps({"claudeAiOauth": {
        "accessToken": f"sk-{tag}", "refreshToken": f"rt-{tag}",
        "refreshTokenExpiresAt": refresh_expires_at,
    }})


def test_a_switch_keeps_a_newer_stored_login_over_a_doubted_strike(
    temp_home, monkeypatch
):
    h = _accounts(temp_home, monkeypatch)
    newer, older = _dated("newer", 4_200_000_000_000), _dated("older", 4_100_000_000_000)
    h.switcher._write_account_credentials("2", IDENTS["2"][0], newer)
    _record(h, "2", usage=_usage(10))
    _refuse(h, "2")

    assert not h.switcher._adopt_into_dead_slot(
        "2", older, h.switcher._get_sequence_data()
    )
    assert h.switcher.read_account_credentials("2", IDENTS["2"][0]) == newer
