"""Tests for the Textual TUI: data service units + Pilot-driven app tests.

The Pilot tests run the real app headlessly against a ``FakeSwitcher`` that
implements exactly the structured surface the TUI consumes
(``accounts_snapshot``, ``switch_to``/``switch``/``remove_account``/add
flows) — no scraping, no real credentials, no network.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from rich.cells import cell_len

from claude_swap import oauth, pin
from claude_swap.autoswitch import ConfigWarningEvent, NoSwitchEvent, SwitchEvent
from claude_swap.json_output import (
    USAGE_API_KEY,
    USAGE_NO_CREDENTIALS,
    USAGE_RELOGIN_REQUIRED,
    USAGE_TOKEN_EXPIRED,
)
from claude_swap.models import AccountPolicy, AccountSnapshot, AccountsSnapshot
from claude_swap.poll_policy import NO_PLAN_ERROR
from claude_swap.settings import AutoSwitchSettings
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.tui import data as tui_data
from claude_swap.tui.autoview import _candidate_note, _full_candidates
from claude_swap.tui.theme import Palette
from claude_swap.tui.widgets import _full_marks, full_minis
from claude_swap.usage_store import STALE_OK_S, UsageEntry
from tests.test_switcher import _TWO_ORGS, _managing


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _iso_in(seconds: float) -> str:
    return (
        (datetime.now(timezone.utc) + timedelta(seconds=seconds))
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def make_entry(
    pct5: float | None = 25.0,
    pct7: float | None = 10.0,
    *,
    sentinel: str | None = None,
    age_s: float = 5.0,
    scoped: list[tuple[str, float]] | None = None,
    spend: dict | None = None,
) -> UsageEntry:
    """``pct5``/``pct7`` of None omit that window (e.g. annual plans lack 7d)."""
    if sentinel is not None:
        return UsageEntry(sentinel=sentinel)
    last_good: dict = {}
    if pct5 is not None:
        last_good["five_hour"] = {"pct": pct5, "resets_at": _iso_in(7200)}
    if pct7 is not None:
        last_good["seven_day"] = {"pct": pct7, "resets_at": _iso_in(86400 * 3)}
    if scoped is not None:
        last_good["scoped"] = [
            {"name": name, "pct": pct, "resets_at": _iso_in(86400 * 2)}
            for name, pct in scoped
        ]
    if spend is not None:
        last_good["spend"] = spend
    return UsageEntry(
        last_good=last_good,
        fetched_at=time.time() - age_s,
        age_s=age_s,
    )


def _spend(pct: float) -> dict:
    """A monthly budget ``pct`` percent used, with a reset still to come."""
    return {
        "used": pct,
        "limit": 100.0,
        "pct": pct,
        "currency": "USD",
        "resets_at": _iso_in(86400 * 9),
    }


def make_account(
    number: int | str,
    *,
    active: bool = False,
    switchable: bool = True,
    kind: str = "oauth",
    entry: UsageEntry | None = None,
    email: str | None = None,
    alias: str = "",
    disabled: bool = False,
    access_token_fp: str | None = None,
) -> AccountSnapshot:
    return AccountSnapshot(
        number=str(number),
        email=email or f"user{number}@example.com",
        org_name="",
        org_uuid="",
        is_active=active,
        kind=kind,
        switchable=switchable,
        usage=entry if entry is not None else make_entry(),
        alias=alias,
        disabled=disabled,
        access_token_fp=access_token_fp,
    )


def make_usage_at(
    fetched_at: float | None,
    pct: float = 25.0,
    *,
    sentinel: str | None = None,
) -> UsageEntry:
    return UsageEntry(
        sentinel=sentinel,
        last_good={"five_hour": {"pct": pct, "resets_at": _iso_in(7200)}},
        fetched_at=fetched_at,
        age_s=(time.time() - fetched_at) if fetched_at is not None else None,
    )


class FakeSwitcher:
    """Structured-surface stand-in for ClaudeAccountSwitcher."""

    def __init__(self, accounts: list[AccountSnapshot], backup_dir: Path):
        self._accounts = list(accounts)
        self.backup_dir = backup_dir
        self.active = next(
            (a.number for a in accounts if a.is_active), None
        )
        self.calls: list[tuple] = []
        self.fetch_sets: list[set[str] | None] = []
        self.plan_refreshes = 0
        self.desktop_notes: dict[str, str] = {}
        #: The ``shown`` row each add-token was handed.
        self.shown: list[dict | None] = []

    # -- surface the TUI consumes ------------------------------------------

    def desktop_removal_note(self, account_num: str) -> str | None:
        return self.desktop_notes.get(str(account_num))

    def refresh_subscription_plans(self) -> None:
        self.plan_refreshes += 1

    def accounts_snapshot(self, fetch: set[str] | None = None) -> AccountsSnapshot:
        self.fetch_sets.append(fetch)
        return AccountsSnapshot(
            active_number=self.active,
            accounts=tuple(self._accounts),
            taken_at=time.time(),
        )

    def current_account_number(self) -> str | None:
        return self.active

    def account_policies(self) -> dict:
        return {}

    def switchable_account_numbers(self) -> list[str]:
        return []

    def switch_to(
        self, identifier: str, json_output: bool = False, force: bool = False
    ) -> dict:
        self.calls.append(("switch_to", str(identifier)))
        old = self.active
        self.active = str(identifier)
        self._accounts = [
            dataclasses.replace(a, is_active=(a.number == self.active))
            for a in self._accounts
        ]
        return {
            "switched": True,
            "from": {"number": int(old) if old else None, "email": ""},
            "to": {
                "number": int(identifier),
                "email": f"user{identifier}@example.com",
            },
            "reason": "requested",
        }

    def switch(self, strategy: str | None = None, json_output: bool = False) -> dict:
        self.calls.append(("switch", strategy))
        return {"switched": False, "from": None, "to": None, "reason": "no-better-target"}

    def remove_account(
        self, identifier: str, assume_yes: bool = False, shown: dict | None = None
    ) -> None:
        self.calls.append(("remove", str(identifier), assume_yes))
        self._accounts = [a for a in self._accounts if a.number != str(identifier)]
        print(f"Removed account {identifier}")

    def set_account_weekly_cap(
        self, identifier: str, cap: float | None, shown: dict | None = None
    ) -> None:
        self.calls.append(("set_weekly_cap", str(identifier), cap))
        self._accounts = [
            dataclasses.replace(a, policy=AccountPolicy(weekly_cap=cap))
            if a.number == str(identifier)
            else a
            for a in self._accounts
        ]

    def set_account_disabled(self, identifier: str, disabled: bool) -> None:
        self.calls.append(("set_disabled", str(identifier), disabled))
        self._accounts = [
            dataclasses.replace(a, disabled=disabled)
            if a.number == str(identifier)
            else a
            for a in self._accounts
        ]
        verb = "Disabled" if disabled else "Enabled"
        print(f"{verb} Account-{identifier}")

    def add_account(self, slot: int | None = None, assume_yes: bool = False) -> None:
        self.calls.append(("add", slot, assume_yes))
        print("Added Account 9: fresh@example.com")

    def add_account_from_token(
        self,
        token: str,
        email: str | None = None,
        slot: int | None = None,
        assume_yes: bool = False,
        shown: dict | None = None,
    ) -> None:
        self.shown.append(shown)
        self.calls.append(("add_token", token, email, slot, assume_yes))
        print(f"Added Account {slot or 9}")

    def login_account(self) -> None:
        self.calls.append(("login",))
        print("Added Account 9: signed-in@example.com")

    def set_poll_policy_inputs(
        self, threshold: float, weekly_threshold: float | None,
        models: tuple[str, ...], active_models: tuple[str, ...] | None = None,
        include_usage_billed: bool = False,
    ) -> None:
        self._poll_inputs_override = (threshold, weekly_threshold, models)

    def clear_poll_policy_inputs(self) -> None:
        self._poll_inputs_override = None


class BlockingSnapshotSwitcher(FakeSwitcher):
    """Fake switcher with independently gated normal/store snapshot lanes."""

    def __init__(
        self,
        normal_account: AccountSnapshot,
        store_account: AccountSnapshot,
        backup_dir: Path,
    ):
        super().__init__([normal_account], backup_dir)
        self.normal_account = normal_account
        self.store_account = store_account
        self.normal_started = threading.Event()
        self.normal_release = threading.Event()
        self.normal_done = threading.Event()
        self.store_started = threading.Event()
        self.store_release = threading.Event()
        self.store_done = threading.Event()
        self.block_store = False

    def accounts_snapshot(self, fetch: set[str] | None = None) -> AccountsSnapshot:
        self.fetch_sets.append(fetch)
        if fetch is None:
            self.normal_started.set()
            self.normal_release.wait(timeout=2)
            self.normal_done.set()
            account = self.normal_account
        else:
            self.store_started.set()
            if self.block_store:
                self.store_release.wait(timeout=2)
            self.store_done.set()
            account = self.store_account
        return AccountsSnapshot(
            active_number=account.number,
            accounts=(account,),
            taken_at=time.time(),
        )


class RealRosterSwitcher(FakeSwitcher):
    """The dashboard's snapshot and remove over a real account list."""

    def __init__(self, real: ClaudeAccountSwitcher, backup_dir: Path):
        super().__init__([], backup_dir)
        self.real = real

    def rows(self) -> dict:
        return self.real._get_sequence_data()["accounts"]

    def accounts_snapshot(self, fetch: set[str] | None = None) -> AccountsSnapshot:
        self._accounts = [
            dataclasses.replace(
                make_account(int(num), email=row["email"]),
                org_name=row["organizationName"],
                org_uuid=row["organizationUuid"],
            )
            for num, row in sorted(self.rows().items())
        ]
        return super().accounts_snapshot(fetch)

    def remove_account(self, identifier: str, assume_yes: bool = False, **shown) -> None:
        self.real.remove_account(identifier, assume_yes, **shown)

    def set_account_weekly_cap(self, identifier: str, cap: float | None, **shown) -> None:
        self.real.set_account_weekly_cap(identifier, cap, **shown)


def _capped_week_ended() -> AccountSnapshot:
    """Account 2: 60% of a week that has ended, under a weekly cap of 50%."""
    ended = make_entry(10.0, 60.0)
    ended.last_good["seven_day"]["resets_at"] = _iso_in(-60)
    return dataclasses.replace(
        make_account(2, entry=ended), policy=AccountPolicy(weekly_cap=50.0)
    )


def make_app(fake: FakeSwitcher):
    from claude_swap.tui.app import CswapApp

    return CswapApp(fake)


async def settle(pilot) -> None:
    """Let thread workers finish and their UI updates apply.

    The (fake) auto engine worker deliberately runs until its screen stops
    it, so waiting on it would block; wait on everything else.
    """
    app = pilot.app
    pending = [w for w in app.workers if w.group != "engine"]
    if pending:
        await app.workers.wait_for_complete(pending)
    await pilot.pause()
    await pilot.pause()


async def wait_event(event: threading.Event, timeout: float = 1.0) -> None:
    assert await asyncio.to_thread(event.wait, timeout)


async def menu_select(pilot, action_id: str) -> None:
    """Drive the dashboard menu: highlight the entry by id, press Enter."""
    from textual.widgets import ListView

    from claude_swap.tui.widgets import MenuItem

    menu = pilot.app.screen.query_one("#menu", ListView)
    items = list(menu.query(MenuItem))
    menu.index = next(
        i for i, item in enumerate(items) if item.action_id == action_id
    )
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()


# ---------------------------------------------------------------------------
# Data service units (sync)
# ---------------------------------------------------------------------------


class TestFormatting:
    def test_format_duration(self):
        assert tui_data.format_duration(42) == "42s"
        assert tui_data.format_duration(180) == "3m"
        assert tui_data.format_duration(7980) == "2h 13m"
        assert tui_data.format_duration(3600 * 26) == "1d 2h"

    def test_format_age_fresh_is_silent(self):
        # Ages inside the serve TTL are the polling cadence at work, not
        # staleness worth flagging.
        assert tui_data.format_age(3.0) is None
        assert tui_data.format_age(120) is None
        assert tui_data.format_age(None) is None
        assert tui_data.format_age(400) == "· 6m ago"

    def test_sentinel_labels_match_cswap_list(self):
        # The TUI must describe sentinel states with the exact wording `cswap
        # list` prints — owned-and-expired means Claude Code refreshes the
        # active account, not that the user must re-login.
        assert (
            tui_data.sentinel_label(USAGE_TOKEN_EXPIRED)
            == "token expired — refresh deferred this pass; retries automatically"
        )
        from claude_swap.switcher import SENTINEL_NOTES

        for sentinel, note in SENTINEL_NOTES.items():
            assert tui_data.sentinel_label(sentinel) == note
        assert tui_data.sentinel_label("unknown state") == "unknown state"

    def test_sentinel_card_shows_last_seen_like_cswap_list(self):
        # A sentinel is a live overlay — the entry can still carry the last
        # good measurement, and `cswap list` prints it as a "last seen" line.
        # The card must too (except for API-key accounts, which have no quota).
        from claude_swap.tui.widgets import account_card_text

        entry = UsageEntry(
            sentinel=USAGE_TOKEN_EXPIRED,
            last_good={"five_hour": {"pct": 53.0}},
            fetched_at=time.time() - 720,
            age_s=720.0,
        )
        card = account_card_text(make_account(1, active=True, entry=entry), 80).plain
        assert "token expired — refresh deferred this pass; retries automatically" in card
        assert "last seen 53% used" in card

        no_history = account_card_text(
            make_account(1, entry=UsageEntry(sentinel=USAGE_TOKEN_EXPIRED)), 80
        ).plain
        assert "last seen" not in no_history

        api_key = account_card_text(
            make_account(
                1,
                kind="api_key",
                entry=dataclasses.replace(entry, sentinel=USAGE_API_KEY),
            ),
            80,
        ).plain
        assert "last seen" not in api_key

    def test_account_card_uses_light_palette_when_passed(self):
        from claude_swap.tui.theme import ACCENT_LIGHT, CSWAP_LIGHT, Palette
        from claude_swap.tui.widgets import account_card_text

        acc = make_account(1, active=True, entry=make_entry(pct5=95.0))
        text = account_card_text(acc, 100, palette=Palette.from_theme(CSWAP_LIGHT))
        styles = {str(span.style) for span in text.spans}
        assert any(ACCENT_LIGHT in s for s in styles)  # active marker uses light accent

    def test_window_helpers(self):
        entry = make_entry(pct5=47.0)
        assert tui_data.window_pct(entry.last_good, "five_hour") == 47.0
        assert tui_data.window_pct(None, "five_hour") is None
        text = tui_data.window_reset_text(entry.last_good, "five_hour", time.time())
        assert text is not None and text.startswith("resets ")
        assert tui_data.window_reset_text(None, "five_hour", time.time()) is None

    def test_reset_clock(self):
        # Same-day reset → bare HH:MM; a reset days out carries its date.
        now = time.time()
        entry = make_entry()  # 5h resets in 2h, 7d in 3d
        clock5 = tui_data.reset_clock(entry.last_good["five_hour"], now)
        assert clock5 is not None and clock5.count(":") == 1
        clock7 = tui_data.reset_clock(entry.last_good["seven_day"], now)
        import calendar

        months = list(calendar.month_abbr)[1:]
        assert clock7 is not None and any(m in clock7 for m in months)

    def test_reset_clock_unknown_or_elapsed_is_none(self):
        now = time.time()
        assert tui_data.reset_clock(None, now) is None
        assert tui_data.reset_clock({"pct": 5.0}, now) is None
        assert tui_data.reset_clock({"resets_at": "garbage"}, now) is None
        # elapsed reset: the row says "resets now" — no clock to show
        elapsed = {"resets_at": _iso_in(-60)}
        assert tui_data.reset_clock(elapsed, now) is None
        assert tui_data.reset_text(elapsed, now) == "resets now"

    def test_window_past_its_reset_is_a_row_drawn_as_unknown(self):
        # Issue #376: the stored figure describes the window that ended, so
        # the row has none and no at-limit or pace marker, and says how long
        # ago it ended and when.
        from claude_swap.tui.widgets import mini_account_text, usage_rows

        entry = make_entry(pct5=19.0, pct7=22.0, scoped=[("Fable", 100.0)])
        entry.last_good["five_hour"]["resets_at"] = _iso_in(-(3 * 3600 + 330))
        entry.last_good["scoped"][0]["resets_at"] = _iso_in(-(3 * 3600 + 330))
        now = time.time()
        five, seven, fable = usage_rows(entry.last_good, now, entry.fetched_at)
        assert five[:3] == ("5h", None, "reset 3h 5m ago")
        assert five[3].startswith("reset 3h 5m ago · ")
        assert seven[:2] == ("7d", 22.0) and seven[2].startswith("resets ")
        assert fable[:3] == ("Fable", None, "reset 3h 5m ago")
        mini = mini_account_text(make_account(2, entry=entry), now).plain
        assert "5h ? · 7d 22%" in mini and "Fable" not in mini


def _bump(path: Path) -> None:
    """A write as a stat stamp sees it: a later mtime, same size and inode."""
    ns = path.stat().st_mtime_ns + 1_000_000
    os.utime(path, ns=(ns, ns))


class TestSnapshotSource:
    def _source(self, tmp_path: Path, accounts=None):
        fake = FakeSwitcher(
            accounts
            or [make_account(1, active=True), make_account(2)],
            tmp_path,
        )
        return fake, tui_data.SnapshotSource(fake)

    def test_every_pass_is_store_governed(self, tmp_path):
        # Pacing lives in the usage store (poll plans + freshness + atomic
        # reservation), so every take is the same on-demand pass `cswap list`
        # runs — including the user's explicit refresh, which cannot bypass
        # the store's per-account cadence.
        fake, source = self._source(tmp_path)
        source.take()
        source.take()
        source.take(full=True)
        assert fake.fetch_sets == [None, None, None]

    def test_store_only_never_fetches(self, tmp_path):
        fake, source = self._source(tmp_path)
        source.take(store_only=True)
        assert fake.fetch_sets == [set()]

    # -- the store-only poll re-reads only when a tracked stamp moved ---------

    def _stamped(self, tmp_path):
        """A source over a macOS-shaped scratch HOME: a login keychain file, the
        plaintext credentials file, the backup root with its state directories,
        and a clock the test moves."""
        home = Path.home()
        files = [
            home / "Library" / "Keychains" / "login.keychain-db",
            home / ".claude" / ".credentials.json",
        ]
        for path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        dirs = [tmp_path / "cache", tmp_path / "credentials"]
        for path in dirs:
            path.mkdir()
        clock = [1000.0]
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        source = tui_data.SnapshotSource(fake, clock=lambda: clock[0])
        return fake, source, clock, {"keychain": files[0], "plaintext": files[1],
                                     "state": tmp_path, "cache": dirs[0],
                                     "credentials": dirs[1]}

    def test_store_only_polls_inside_the_floor_read_the_store_once(self, tmp_path):
        fake, source, clock, _ = self._stamped(tmp_path)
        fake._accounts = [make_account(1, active=True, entry=make_usage_at(990.0))]
        source.take(store_only=True)
        for _ in range(9):  # nine more 3 s polls, all inside 30 s
            clock[0] += 3.0
            polled = source.take(store_only=True)
        assert fake.fetch_sets == [set()]
        # The reused snapshot is as of now, not of the read.
        assert polled.taken_at == 1027.0
        assert polled.accounts[0].usage.age_s == 37.0

    def test_an_invalidate_during_a_take_is_not_lost(self, tmp_path):
        fake, source, _, _ = self._stamped(tmp_path)
        real = fake.accounts_snapshot

        def invalidated_meanwhile(fetch=None):
            snap = real(fetch=fetch)
            if len(fake.fetch_sets) == 1:
                source.invalidate()
            return snap

        fake.accounts_snapshot = invalidated_meanwhile
        source.take(store_only=True)
        source.take(store_only=True)
        assert fake.fetch_sets == [set(), set()]

    def test_plans_refresh_only_after_the_store_was_read(self, tmp_path):
        """refresh_plans re-reads every slot's credential, so a poll that reused
        the snapshot owes none: the reread floor would otherwise be moot."""
        fake, source, clock, handles = self._stamped(tmp_path)
        for _ in range(5):  # five 3 s polls, all inside 30 s
            source.take(store_only=True)
            source.refresh_plans()
            clock[0] += 3.0
        assert fake.plan_refreshes == 1
        _bump(handles["keychain"])
        source.take(store_only=True)
        source.refresh_plans()
        source.refresh_plans()  # nothing was read in between
        assert fake.plan_refreshes == 2

    @pytest.mark.parametrize("move, kwargs", [
        (lambda h, c, s: _bump(h["keychain"]), {"store_only": True}),
        (lambda h, c, s: _bump(h["plaintext"]), {"store_only": True}),
        (lambda h, c, s: _bump(h["state"]), {"store_only": True}),
        # a file replaced inside one of these does not move the root
        (lambda h, c, s: _bump(h["cache"]), {"store_only": True}),
        (lambda h, c, s: _bump(h["credentials"]), {"store_only": True}),
        (lambda h, c, s: c.__setitem__(0, c[0] + 30.0), {"store_only": True}),
        (lambda h, c, s: c.__setitem__(0, c[0] - 1.0), {"store_only": True}),  # went back
        (lambda h, c, s: s.invalidate(), {"store_only": True}),  # the TUI forces one
        (lambda h, c, s: None, {"store_only": True, "full": True}),
        (lambda h, c, s: None, {}),  # a fetch-eligible pass is never skipped
    ])
    def test_a_moved_stamp_a_forced_refresh_or_the_floor_reads_again(
        self, tmp_path, move, kwargs
    ):
        fake, source, clock, handles = self._stamped(tmp_path)
        source.take(store_only=True)
        move(handles, clock, source)
        source.take(**kwargs)
        assert len(fake.fetch_sets) == 2

    def test_a_rewritten_pin_identity_reads_again(self, tmp_path):
        # One directory down: writing it moves no stamped directory.
        fake, source, _, handles = self._stamped(tmp_path)
        identity = handles["state"] / pin.PIN_DIRNAME / pin.PIN_IDENTITY_FILENAME
        identity.parent.mkdir()
        identity.write_bytes(b"x")
        source.take(store_only=True)
        _bump(identity)
        source.take(store_only=True)
        assert len(fake.fetch_sets) == 2

    def test_without_a_keychain_stamp_every_poll_reads(self, tmp_path):
        fake, source, _, handles = self._stamped(tmp_path)
        handles["keychain"].unlink()  # not macOS, or unreadable: today's cadence
        source.take(store_only=True)
        source.take(store_only=True)
        assert len(fake.fetch_sets) == 2

    def test_expired_sentinel_retained_until_fetched_at_advances(self, tmp_path):
        # The credential is still the rejected bytes (same access_token_fp on
        # both passes): the worker just has not produced a new fetch yet.
        expired = make_account(
            1,
            active=True,
            entry=make_usage_at(100.0, sentinel=USAGE_TOKEN_EXPIRED),
            access_token_fp="fp-rejected",
        )
        fresh_same_stamp = make_account(
            1, active=True, entry=make_usage_at(100.0),
            access_token_fp="fp-rejected",
        )
        fresh_new_stamp = make_account(1, active=True, entry=make_usage_at(101.0))
        fake, source = self._source(tmp_path, [expired])

        assert source.take().accounts[0].usage.sentinel == USAGE_TOKEN_EXPIRED
        fake._accounts = [fresh_same_stamp]
        assert source.take(store_only=True).accounts[0].usage.sentinel == USAGE_TOKEN_EXPIRED
        fake._accounts = [fresh_new_stamp]
        assert source.take(store_only=True).accounts[0].usage.sentinel is None

    def test_expired_sentinel_clears_once_credential_is_healthy_again(self, tmp_path):
        # Claude Code refreshed the rejected credential (a new fingerprint)
        # while a 429 backoff held `fetched_at` still: the badge must go.
        expired = make_account(
            1,
            active=True,
            entry=make_usage_at(100.0, sentinel=USAGE_TOKEN_EXPIRED),
            access_token_fp="fp-rejected",
        )
        healthy_same_stamp = make_account(
            1, active=True, entry=make_usage_at(100.0),
            access_token_fp="fp-refreshed",
        )
        fake, source = self._source(tmp_path, [expired])

        assert source.take().accounts[0].usage.sentinel == USAGE_TOKEN_EXPIRED
        fake._accounts = [healthy_same_stamp]
        assert source.take(store_only=True).accounts[0].usage.sentinel is None

    def test_expired_sentinel_clears_on_superseding_sentinel(self, tmp_path):
        expired = make_account(
            1,
            active=True,
            entry=make_usage_at(100.0, sentinel=USAGE_TOKEN_EXPIRED),
        )
        api_key = make_account(
            1,
            active=True,
            kind="api_key",
            entry=make_usage_at(None, sentinel=USAGE_API_KEY),
        )
        fake, source = self._source(tmp_path, [expired])

        source.take()
        fake._accounts = [api_key]
        assert source.take(store_only=True).accounts[0].usage.sentinel == USAGE_API_KEY

    def test_expired_sentinel_clears_on_identity_replacement(self, tmp_path):
        expired = make_account(
            1,
            active=True,
            email="old@example.com",
            entry=make_usage_at(100.0, sentinel=USAGE_TOKEN_EXPIRED),
        )
        replacement = make_account(
            1,
            active=True,
            email="new@example.com",
            entry=make_usage_at(100.0),
        )
        fake, source = self._source(tmp_path, [expired])

        source.take()
        fake._accounts = [replacement]
        assert source.take(store_only=True).accounts[0].usage.sentinel is None

    def test_late_worker_fetched_at_regression_is_rejected(self, tmp_path):
        newer = make_account(1, active=True, entry=make_usage_at(200.0, pct=80.0))
        older = make_account(1, active=True, entry=make_usage_at(100.0, pct=10.0))
        fake, source = self._source(tmp_path, [newer])

        source.take()
        fake._accounts = [older]
        snap = source.take(store_only=True)
        usage = snap.accounts[0].usage
        assert usage.fetched_at == 200.0
        assert usage.last_good["five_hour"]["pct"] == 80.0

    def test_late_expired_sentinel_cannot_replace_newer_usage(self, tmp_path):
        newer = make_account(1, active=True, entry=make_usage_at(200.0, pct=80.0))
        older = make_account(
            1,
            active=True,
            entry=make_usage_at(100.0, pct=10.0, sentinel=USAGE_TOKEN_EXPIRED),
        )
        fake, source = self._source(tmp_path, [newer])

        source.take()
        fake._accounts = [older]
        usage = source.take(store_only=True).accounts[0].usage
        assert usage.sentinel is None
        assert usage.fetched_at == 200.0
        assert usage.last_good["five_hour"]["pct"] == 80.0


class TestUsageRows:
    """The card's rows must mirror the CLI's _format_usage_lines semantics."""

    def test_absent_window_produces_no_row(self):
        from claude_swap.tui.widgets import usage_rows

        entry = make_entry(pct5=47.0, pct7=None)  # annual plan: no 7d window
        labels = [label for label, *_ in usage_rows(entry.last_good, time.time())]
        assert labels == ["5h"]

    def test_scoped_models_and_over_limit_marker(self):
        from claude_swap.tui.widgets import usage_rows

        entry = make_entry(scoped=[("Fable", 100.0), ("Opus", 12.0)])
        rows = usage_rows(entry.last_good, time.time())
        labels = [label for label, *_ in rows]
        assert labels == ["5h", "7d", "Fable", "Opus"]
        fable = next(row for row in rows if row[0] == "Fable")
        assert "(!)" in fable[2]
        # the marker stays terminal in the clock-extended variant too
        assert fable[3].endswith("(!)") and " · " in fable[3]

    def test_spend_row_first_with_amounts(self):
        from claude_swap.tui.widgets import usage_rows

        entry = make_entry(spend={"used": 12.5, "limit": 50.0, "pct": 25.0, "currency": "USD"})
        rows = usage_rows(entry.last_good, time.time())
        assert rows[0][0] == "$$"
        assert "$12.50 / $50.00" in rows[0][2]

    def test_suffix_full_extends_countdown_with_clock(self):
        from claude_swap.tui.widgets import usage_rows

        entry = make_entry(pct5=47.0)
        row5 = usage_rows(entry.last_good, time.time())[0]
        assert row5[2].startswith("resets ")
        assert row5[3].startswith(row5[2] + " · ")

    def test_spend_clock_sits_with_reset_not_after_amounts(self):
        from claude_swap.tui.widgets import usage_rows

        entry = make_entry(
            spend={
                "used": 12.5,
                "limit": 50.0,
                "pct": 25.0,
                "currency": "USD",
                "resets_at": _iso_in(7200),
            }
        )
        spend = usage_rows(entry.last_good, time.time())[0]
        assert spend[0] == "$$"
        assert " · " in spend[3]
        assert spend[3].index(" · ") < spend[3].index("$12.50")

    def test_no_data_no_rows(self):
        from claude_swap.tui.widgets import usage_rows

        assert usage_rows(None, time.time()) == []
        assert usage_rows({}, time.time()) == []

    def test_window_without_a_figure_is_a_row_drawn_as_unknown(self):
        # ``utilization: null`` keeps its row with no pct; the card draws it as
        # "usage unknown".
        from claude_swap.tui.widgets import account_card_text, mini_account_text, usage_rows

        entry = make_entry(pct5=47.0, pct7=12.0)
        entry.last_good["five_hour"]["pct"] = None
        now = time.time()
        rows = usage_rows(entry.last_good, now)
        assert [(label, pct) for label, pct, *_ in rows] == [("5h", None), ("7d", 12.0)]
        assert rows[0][2].startswith("resets ")
        card = account_card_text(make_account(1, entry=entry), 80, now=now).plain
        assert "5h" in card and "usage unknown" in card and " 0%" not in card
        mini = mini_account_text(make_account(2, entry=entry), now).plain
        assert "5h ? · 7d 12%" in mini

    @pytest.mark.parametrize("key", ["five_hour", "seven_day"])
    @pytest.mark.parametrize("width", [60, 70, 80])
    def test_unknown_row_stays_within_the_card_width(self, key, width):
        # "usage unknown" is wider than " NNN%": the row must budget for it
        # when deciding whether the clock-extended reset suffix fits.
        from claude_swap.tui.widgets import account_card_text

        entry = make_entry(pct5=47.0, pct7=12.0)
        entry.last_good[key]["pct"] = None
        card = account_card_text(make_account(1, entry=entry), width, now=time.time()).plain
        assert all(len(line) <= width for line in card.splitlines()), card

    def test_seven_day_ahead_of_pace_marker(self):
        # 1 day elapsed of the week, 50% used -> far ahead of the ~14% expected.
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {"seven_day": {"pct": 50.0, "resets_at": _iso_in(86400 * 6)}}
        row = usage_rows(last_good, now, now)[0]
        assert "(ahead of pace)" in row[2]
        assert "(ahead of pace)" in row[3]

    def test_five_hour_never_shows_pace_marker(self):
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {"five_hour": {"pct": 90.0, "resets_at": _iso_in(3600 * 4)}}
        row = usage_rows(last_good, now, now)[0]
        assert "pace" not in row[2]

    def test_scoped_ahead_of_pace_marker(self):
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {"scoped": [{"name": "Fable", "pct": 50.0, "resets_at": _iso_in(86400 * 6)}]}
        row = usage_rows(last_good, now, now)[0]
        assert "(ahead of pace)" in row[2]

    def test_maxed_scoped_marker_wins_over_pace(self):
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {"scoped": [{"name": "Fable", "pct": 100.0, "resets_at": _iso_in(86400 * 6)}]}
        row = usage_rows(last_good, now, now)[0]
        assert "(!)" in row[2]
        assert "ahead of pace" not in row[2]

    def test_rejected_probe_shows_a_maxed_row(self):
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {
            "five_hour": {"pct": 20.0},
            "seven_day": {"pct": 30.0},
            "rejected": {"retry_after_s": 3600.0, "resets_at": _iso_in(3600)},
            "source": "headers",
        }
        label, pct, suffix, _full = usage_rows(last_good, now, now)[-1]
        assert (label, pct) == ("probe", 100.0)
        assert suffix.startswith("rejected (!)") and "resets" in suffix

    def test_no_pace_marker_without_fetched_at(self):
        from claude_swap.tui.widgets import usage_rows

        now = time.time()
        last_good = {"seven_day": {"pct": 50.0, "resets_at": _iso_in(86400 * 6)}}
        row = usage_rows(last_good, now)[0]
        assert "pace" not in row[2]

    def test_card_shows_clock_only_where_it_fits(self):
        # Per-row degradation: the wide card shows every clock, a mid width
        # keeps 5h/7d clocks while the longer spend row falls back to its
        # countdown, and a narrow card is exactly the old countdown-only look.
        from claude_swap.tui.widgets import account_card_text

        entry = make_entry(
            spend={
                "used": 12.5,
                "limit": 50.0,
                "pct": 25.0,
                "currency": "USD",
                "resets_at": _iso_in(7200),
            }
        )
        acc = make_account(1, active=True, entry=entry)

        wide = account_card_text(acc, 100).plain
        assert wide.count(" · ") == 3

        mid_lines = account_card_text(acc, 78).plain.splitlines()
        spend_line = next(line for line in mid_lines if "$12.50" in line)
        assert " · " not in spend_line
        for line in mid_lines:
            if "resets" in line and "$12.50" not in line:
                assert " · " in line

        narrow = account_card_text(acc, 40).plain
        assert " · " not in narrow


class TestMiniAccountText:
    def test_rejected_probe_is_flagged(self):
        from claude_swap.tui.widgets import mini_account_text

        now = time.time()
        entry = UsageEntry(
            last_good={
                "five_hour": {"pct": 20.0},
                "seven_day": {"pct": 30.0},
                "rejected": {"retry_after_s": None, "resets_at": None},
            },
            fetched_at=now,
            age_s=0.0,
        )
        text = mini_account_text(make_account(1, entry=entry), now).plain
        assert text.endswith("5h 20% · 7d 30% · rejected (!)")

    def test_seven_day_ahead_of_pace_marker(self):
        from claude_swap.tui.widgets import mini_account_text

        now = time.time()
        entry = UsageEntry(
            last_good={"seven_day": {"pct": 50.0, "resets_at": _iso_in(86400 * 6)}},
            fetched_at=now,
            age_s=0.0,
        )
        acc = make_account(1, entry=entry)
        assert "(ahead)" in mini_account_text(acc, now).plain

    def test_five_hour_never_shows_pace_marker(self):
        from claude_swap.tui.widgets import mini_account_text

        now = time.time()
        entry = UsageEntry(
            last_good={"five_hour": {"pct": 90.0, "resets_at": _iso_in(3600 * 4)}},
            fetched_at=now,
            age_s=0.0,
        )
        acc = make_account(1, entry=entry)
        assert "pace" not in mini_account_text(acc, now).plain

    def test_no_pace_marker_without_fetched_at(self):
        from claude_swap.tui.widgets import mini_account_text

        now = time.time()
        entry = UsageEntry(
            last_good={"seven_day": {"pct": 50.0, "resets_at": _iso_in(86400 * 6)}},
            fetched_at=None,
            age_s=None,
        )
        acc = make_account(1, entry=entry)
        assert "pace" not in mini_account_text(acc, now).plain

    @pytest.mark.parametrize(
        "pct5, pct7, scoped, spent, usage",
        [
            (30.0, 50.0, None, 95.0, "5h 30% · 7d 50% · $$ 95%"),
            (30.0, None, [("Fable", 100.0)], 95.0, "5h 30% · Fable (!) · $$ 95%"),
            (None, None, None, 95.0, "$$ 95%"),
            (None, None, None, 100.0, "$$ 100%"),
        ],
    )
    def test_spend_percentage_ends_the_usage(self, pct5, pct7, scoped, spent, usage):
        from claude_swap.tui.widgets import mini_account_text

        entry = make_entry(pct5, pct7, scoped=scoped, spend=_spend(spent))
        text = mini_account_text(make_account(1, entry=entry), time.time()).plain
        assert text.partition("]   ")[2] == usage

    def test_stale_spend_percentage_is_dimmed(self):
        from claude_swap.tui.widgets import mini_account_text
        from claude_swap.usage_store import STALE_OK_S

        entry = make_entry(spend=_spend(95.0), age_s=STALE_OK_S + 1)
        text = mini_account_text(make_account(1, entry=entry), time.time())
        (style,) = [s.style for s in text.spans if text.plain[s.start:s.end] == "95%"]
        assert str(style).endswith(" dim")

    @pytest.mark.parametrize("show", [True, False])
    def test_org_tag_follows_show_tag(self, show):
        from claude_swap.tui.widgets import account_card_text, mini_account_text

        acc = dataclasses.replace(make_account(1, active=True), org_name="acme")
        card = account_card_text(acc, 80, show_tag=show).plain
        mini = mini_account_text(acc, time.time(), show_tag=show).plain
        assert ("[acme]" in card) is show
        assert ("[acme]" in mini) is show


class TestOrgTagSetting:
    @pytest.mark.parametrize(
        "mode, shown", [("on", (True, True, True)), ("off", (False, False, False))]
    )
    def test_org_tag_on_and_off_ignore_email_sharing(self, tmp_path, mode, shown):
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"orgTag": mode}}))
        accounts = [
            make_account(n, email=email)
            for n, email in ((1, "dup@example.com"), (2, "dup@example.com"), (3, "solo@example.com"))
        ]
        app = make_app(FakeSwitcher(accounts, tmp_path))
        app.snapshot = AccountsSnapshot(
            active_number=None, accounts=tuple(accounts), taken_at=time.time()
        )
        assert tuple(app.tag_shown(a) for a in accounts) == shown


class TestRunAction:
    def test_captures_output_and_payload(self):
        def fn():
            print("hello")
            return {"switched": True}

        result = tui_data.run_action(fn)
        assert result.ok and result.payload == {"switched": True}
        assert "hello" in result.output

    def test_switch_error_is_captured_not_raised(self):
        from claude_swap.exceptions import ClaudeSwitchError

        def fn():
            raise ClaudeSwitchError("boom")

        result = tui_data.run_action(fn)
        assert not result.ok
        assert "boom" in result.output

    def test_unexpected_input_becomes_eoferror(self):
        def fn():
            input("should not block")

        result = tui_data.run_action(fn)
        assert not result.ok
        assert "interactive input" in result.output

    def test_first_line_strips_ansi(self):
        def fn():
            print("\x1b[1mBold headline\x1b[0m")

        assert tui_data.run_action(fn).first_line == "Bold headline"


# ---------------------------------------------------------------------------
# Pilot tests (async)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestDashboard:
    async def test_panel_shows_active_full_and_others_mini(self, tmp_path):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(47.0, 63.0)),
                make_account(2, entry=make_entry(92.0, 71.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            assert "user1@example.com" in panel and "● active" in panel
            assert "resets" in panel  # the active card is the full one
            assert "user2@example.com" in panel and "92%" in panel
            # the mini line has no bars — bar glyphs only in the active card
            mini_part = panel.split("user2@example.com", 1)[1]
            assert "━" not in mini_part

    async def test_the_active_cards_tick_is_at_the_accounts_own_line(self, tmp_path):
        from claude_swap.tui.widgets import AccountsPanel
        from claude_swap.usage_bars import bar_cells

        active = dataclasses.replace(
            make_account(1, active=True), policy=AccountPolicy(threshold=50.0)
        )
        app = make_app(FakeSwitcher([active, make_account(2)], tmp_path))
        async with app.run_test(size=(80, 40)) as pilot:
            await settle(pilot)
            card = app.screen.query_one(AccountsPanel).render().plain
        line = next(ln for ln in card.splitlines() if ln.strip().startswith("5h"))
        bar = line.split()[1]
        width = len(bar)
        assert bar == bar_cells(25.0, width, threshold=50.0).plain
        assert bar != bar_cells(25.0, width, threshold=90.0).plain

    @pytest.mark.parametrize("columns", [80, 140])
    async def test_compact_rows_start_their_usage_at_one_column(
        self, columns, tmp_path, monkeypatch
    ):
        from claude_swap.tui import widgets

        def account(number, email, org="", **kwargs):
            acc = make_account(number, email=email, **kwargs)
            return dataclasses.replace(acc, org_name=org)

        accounts = [
            make_account(1, active=True),
            account(2, "a@b.io"),
            account(3, "firstname.lastname@example.com", "Example Engineering Organization"),
            account(4, "u4@acme.io", "work", alias="w", disabled=True),
            account(5, "u5@b.io", entry=make_entry(5.0, None)),
            account(6, "u6@b.io", entry=make_entry(100.0, 40.0)),
            account(7, "u7@b.io", entry=make_entry(sentinel=USAGE_API_KEY)),
            account(8, "u8@b.io", entry=make_entry(3.0, 50.0, spend=_spend(95.0))),
        ]
        app = make_app(FakeSwitcher(accounts, tmp_path))
        app.org_tag = "on"
        async with app.run_test(size=(columns, 60)) as pilot:
            await settle(pilot)
            panel = app.screen.query_one(widgets.AccountsPanel)

            async def drawn():
                panel.refresh(layout=True)
                await pilot.pause()
                rows = {
                    words[0]: line
                    for line in panel.render().plain.splitlines()
                    if (words := line.split()) and words[0] in "2345678"
                }
                return rows, panel.size.height

            real = widgets.mini_account_text
            with monkeypatch.context() as patch:
                patch.setattr(
                    widgets, "mini_account_text",
                    lambda *args, column=None, **kwargs: real(*args, **kwargs),
                )
                unpadded, unpadded_height = await drawn()
            rows, height = await drawn()
            width = panel.size.width

        padded = {n for n in rows if rows[n] != unpadded[n]}
        # The long name has no room on the narrow panel and stays as it was.
        assert padded == set("245678") | ({"3"} if columns == 140 else set())
        usage = re.compile("5h |" + re.escape(tui_data.sentinel_label(USAGE_API_KEY)))
        assert len({usage.search(rows[n]).start() for n in padded}) == 1, rows
        assert len({rows[n].index("7d ") for n in "248"}) == 1, rows
        assert all(len(rows[n]) <= width for n in padded), rows
        if columns == 80:
            assert len(rows["6"]) == width  # a row as long as the panel stays whole
        assert height == unpadded_height

    async def test_disabled_marker_on_active_card_and_mini(self, tmp_path):
        # A disabled account is still shown; it's just annotated so the user
        # can see it's held out of auto-rotation — on the full card when it's
        # the active login, and on the one-line form otherwise.
        fake = FakeSwitcher(
            [
                make_account(1, active=True, disabled=True),
                make_account(2, disabled=True),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            assert "● active" in panel  # still the active card
            # both the active card and the mini row carry the marker
            assert panel.count("(disabled)") == 2

    async def test_active_card_skips_absent_window_and_shows_scoped(self, tmp_path):
        fake = FakeSwitcher(
            [
                make_account(
                    1,
                    active=True,
                    entry=make_entry(pct5=47.0, pct7=None, scoped=[("Fable", 62.0)]),
                )
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            assert "5h" in panel
            assert "7d" not in panel  # annual plan: no invented row
            assert "usage unknown" not in panel
            assert "Fable" in panel and "62%" in panel

    async def test_mini_line_skips_absent_window(self, tmp_path):
        fake = FakeSwitcher(
            [
                make_account(1, active=True),
                make_account(2, entry=make_entry(pct5=92.0, pct7=None)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            mini_part = panel.split("user2@example.com", 1)[1]
            assert "5h  92%" in mini_part
            assert "7d" not in mini_part

    async def test_mini_line_shows_a_budget_only_account(self, tmp_path):
        fake = FakeSwitcher(
            [
                make_account(1, active=True),
                make_account(2, entry=make_entry(None, None, spend=_spend(95.0))),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            mini_part = panel.split("user2@example.com", 1)[1]
            assert "$$ 95%" in mini_part
            assert "usage unknown" not in mini_part

    async def test_a_refusal_is_worded_unless_a_full_window_says_why(self, tmp_path):
        def entry(pct7, ends_in=1800):
            made = make_entry(25.0, pct7)
            ends = _iso_in(ends_in)
            made.last_good["rejected"] = {"retry_after_s": None, "resets_at": ends}
            return made

        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=entry(10.0)),
                make_account(2, entry=entry(10.0, ends_in=-60)),
                make_account(3, entry=entry(100.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
        card, others = panel.split("user2@example.com")
        with_room, full = others.split("user3@example.com")
        assert "rejected (!)" in card and "rejected" not in with_room  # ended
        assert "100%" in full and "rejected" not in full

    @pytest.mark.parametrize(
        "pct5, pct7, scoped, age_s, told",
        [
            (25.0, 99.0, None, 5.0, "7d  99% used · rejected (!)"),
            (25.0, 100.0, None, 5.0, "7d 100% used"),
            # Not watched, so the row does not name it and the word stays.
            (25.0, 30.0, [("Fable", 100.0)], 5.0, "7d  30% used · rejected (!)"),
            (None, None, None, 5.0, "rejected (!)"),
            # Too old to rank by, and the refusal still runs.
            (25.0, 30.0, None, 7200.0, "usage unknown · rejected (!)"),
        ],
    )
    async def test_a_refused_next_best_row_names_no_figure_of_the_refusal(
        self, tmp_path, fake_engine, pct5, pct7, scoped, age_s, told
    ):
        made = make_entry(pct5, pct7, scoped=scoped, age_s=age_s)
        made.last_good["rejected"] = {"retry_after_s": None, "resets_at": _iso_in(1800)}
        with_room = make_account(3, entry=make_entry(80.0, 10.0))
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2, entry=made), with_room],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("g")
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
        plain = plain.replace(f"\n  {tui_data.STAYING}", "")  # a note, not a row
        rows = plain.splitlines()[1:]
        # Ranked at its limit, whatever the row names.
        assert rows[0].endswith("user3@example.com  5h  80% used")
        assert rows[1].endswith(f"user2@example.com  {told}")

    async def test_a_refused_next_best_row_prints_the_line_of_the_window_it_names(
        self, tmp_path, fake_engine
    ):
        (tmp_path / "settings.json").write_text('{"autoswitch": {"weeklyThreshold": 97}}')
        made = make_entry(25.0, 10.0)
        made.last_good["rejected"] = {"retry_after_s": None, "resets_at": _iso_in(1800)}
        fake = FakeSwitcher([make_account(1, active=True), make_account(2, entry=made)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("g")
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
        plain = plain.replace(f"\n  {tui_data.STAYING}", "")  # a note, not a row
        # The refusal is judged on the weekly line; the 5h window is not.
        assert plain.splitlines()[1].endswith("5h  25% used (line 90%) · rejected (!)")

    async def test_menu_is_default_navigation_and_nests(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView

            from claude_swap.tui.widgets import MenuItem

            menu = app.screen.query_one("#menu", ListView)
            ids = [item.action_id for item in menu.query(MenuItem)]
            assert ids == [
                "switch",
                "watch",
                "auto",
                "add-menu",
                "disable-menu",
                "cap-menu",
                "remove-menu",
                "theme-menu",
                "quit",
            ]
            # nest into Add (index 3), then back out with escape
            await pilot.press("down", "down", "down", "enter")
            await pilot.pause()
            ids = [item.action_id for item in menu.query(MenuItem)]
            assert ids == ["add-signin", "add-login", "add-token", "back"]
            await pilot.press("escape")
            await pilot.pause()
            ids = [item.action_id for item in menu.query(MenuItem)]
            assert ids[0] == "switch"

    async def test_remove_menu_shows_alias_before_email(self, tmp_path):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, alias="dev"),
                make_account(2, email="plain@example.com"),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView

            from claude_swap.tui.widgets import MenuItem

            await menu_select(pilot, "remove-menu")
            from textual.widgets import Static

            menu = app.screen.query_one("#menu", ListView)
            labels = [
                item.query_one(Static).render().plain for item in menu.query(MenuItem)
            ]
            assert any("dev (user1@example.com)" in label for label in labels)
            assert any("plain@example.com" in label for label in labels)
            assert not any("(plain@example.com)" in label for label in labels)

    async def test_remove_menu_label_renders_bracket_tag_literally(self, tmp_path):
        # The remove menu labels each account with `[{display_tag}]`, and an
        # org name of "red" makes that literally "[red]" — a valid Rich
        # color markup tag. MenuItem must render it as text, not consume it
        # as styling (which would silently drop the tag from the label).
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"orgTag": "on"}}))
        fake = FakeSwitcher(
            [dataclasses.replace(make_account(1, active=True), org_name="red")],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView, Static

            from claude_swap.tui.widgets import MenuItem

            await menu_select(pilot, "remove-menu")
            menu = app.screen.query_one("#menu", ListView)
            labels = [
                item.query_one(Static).render().plain for item in menu.query(MenuItem)
            ]
            assert any("[red]" in label for label in labels)

    async def test_org_tag_auto_tags_only_shared_email_on_every_view(self, tmp_path):
        from textual.widgets import ListView, Static

        from claude_swap.tui.widgets import AccountCard, AccountsPanel, MenuItem

        accounts = [
            dataclasses.replace(
                make_account(n, active=n == 1, email=email), org_name=org
            )
            for n, email, org in (
                (1, "dup@example.com", "orgA"),
                (2, "dup@example.com", "orgB"),
                (3, "solo@example.com", "solo"),
            )
        ]
        app = make_app(FakeSwitcher(accounts, tmp_path))

        def tags(text: str) -> set[str]:
            return {o for o in ("orgA", "orgB", "solo") if f"[{o}]" in text}

        async with app.run_test(size=(100, 32)) as pilot:
            # Menus entered by action, not keys: one pause instead of five.
            await app.workers.wait_for_complete(
                [w for w in app.workers if w.group != "engine"]
            )
            assert tags(app.screen.query_one(AccountsPanel).render().plain) == {
                "orgA", "orgB"
            }
            await app.screen._dispatch("remove-menu")
            menu = app.screen.query_one("#menu", ListView)
            labels = " ".join(
                item.query_one(Static).render().plain for item in menu.query(MenuItem)
            )
            assert tags(labels) == {"orgA", "orgB"}
            app.screen.action_open_switch()
            await pilot.pause()
            cards = " ".join(c.render().plain for c in app.screen.query(AccountCard))
            assert tags(cards) == {"orgA", "orgB"}

    async def test_back_menu_entry_pops_submenu(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView

            from claude_swap.tui.widgets import MenuItem

            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "back")
            menu = app.screen.query_one("#menu", ListView)
            ids = [item.action_id for item in menu.query(MenuItem)]
            assert ids[0] == "switch"

    async def test_vim_keys_move_menu_cursor(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView

            menu = app.screen.query_one("#menu", ListView)
            assert menu.index == 0
            await pilot.press("j")
            assert menu.index == 1
            await pilot.press("k")
            assert menu.index == 0

    async def test_s_opens_switch_screen_and_enter_switches(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await pilot.press("s")
            await pilot.pause()
            from textual.widgets import ListView

            from claude_swap.tui.dashboard import DashboardScreen, SwitchScreen
            from claude_swap.tui.widgets import AccountItem

            assert isinstance(app.screen, SwitchScreen)
            listview = app.screen.query_one("#accounts", ListView)
            items = list(listview.query(AccountItem))
            assert [item.number for item in items] == ["1", "2"]
            assert listview.index == 0  # starts on the active account
            await pilot.press("down", "enter")
            await settle(pilot)
            assert ("switch_to", "2") in fake.calls
            assert isinstance(app.screen, DashboardScreen)  # popped back
            assert app.snapshot.active_number == "2"

    async def test_switch_screen_escape_backs_out(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await pilot.press("enter")  # menu: Switch account…
            await pilot.pause()
            from claude_swap.tui.dashboard import DashboardScreen, SwitchScreen

            assert isinstance(app.screen, SwitchScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, DashboardScreen)
            assert not any(call[0] == "switch_to" for call in fake.calls)

    async def test_sign_in_via_menu_hands_over_the_terminal_and_shows_the_result(
        self, tmp_path, monkeypatch
    ):
        """The headless test driver cannot suspend, so ``suspend`` is replaced
        by a marker that records the sign-in ran inside it."""
        import contextlib

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        suspended: list[int] = []

        @contextlib.contextmanager
        def suspend():
            yield
            suspended.append(len(fake.calls))

        monkeypatch.setattr(app, "suspend", suspend)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "add-signin")
            from claude_swap.tui.modals import ConfirmModal, OutputModal

            assert isinstance(app.screen, ConfirmModal)
            assert not fake.calls
            await pilot.press("y")
            await settle(pilot)
            assert fake.calls == [("login",)]
            assert suspended == [1]
            assert isinstance(app.screen, OutputModal)
            assert app.busy is False

    async def test_sign_in_via_menu_cancel_is_safe(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "add-signin")
            await pilot.press("n")
            await settle(pilot)
            assert not fake.calls

    async def test_an_unexpected_sign_in_error_keeps_the_dashboard_open(
        self, tmp_path, monkeypatch
    ):
        """Reported like the error of any other action, once the app has the
        terminal back."""
        import contextlib

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        resumed: list[bool] = []

        @contextlib.contextmanager
        def suspend():
            yield
            resumed.append(True)

        def login_account():
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(app, "suspend", suspend)
        monkeypatch.setattr(fake, "login_account", login_account)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            app._on_signin_confirm(True)
            await settle(pilot)
            from claude_swap.tui.dashboard import DashboardScreen

            assert resumed == [True]
            assert isinstance(app.screen, DashboardScreen)
            assert [n.message for n in app._notifications] == [
                "Action failed: [Errno 28] No space left on device"
            ]

    async def test_sign_in_where_the_terminal_cannot_be_handed_over(self, tmp_path):
        """No sign-in is started; the notice names the command to run."""
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            app._on_signin_confirm(True)
            await settle(pilot)
            from claude_swap.tui.dashboard import DashboardScreen

            assert not fake.calls
            assert isinstance(app.screen, DashboardScreen)

    async def test_remove_via_menu_confirms_then_removes(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "remove-menu")
            await menu_select(pilot, "remove:2")
            from claude_swap.tui.modals import ConfirmModal

            assert isinstance(app.screen, ConfirmModal)
            await pilot.press("y")
            await settle(pilot)
            assert ("remove", "2", True) in fake.calls

    async def test_remove_confirmation_names_the_desktop_folder(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        fake.desktop_notes["2"] = "Its Claude Desktop folder (3 MB) is deleted too."
        app = make_app(fake)
        seen: list[str] = []
        pushed = app.push_screen

        def push(screen, *args, **kwargs):
            seen.append(getattr(screen, "_message", ""))
            return pushed(screen, *args, **kwargs)

        app.push_screen = push
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            app.confirm_remove(make_account(2))
            await settle(pilot)
            app.confirm_remove(make_account(1))
            await settle(pilot)
        asked = [m for m in seen if "Remove account" in m]
        assert "Its Claude Desktop folder (3 MB) is deleted too." in asked[0]
        assert "Claude Desktop" not in asked[1]

    async def test_remove_via_menu_cancel_is_safe(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "remove-menu")
            await menu_select(pilot, "remove:1")
            await pilot.press("n")
            await settle(pilot)
            assert not any(call[0] == "remove" for call in fake.calls)

    async def test_disable_via_menu_toggles_without_confirm(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "disable-menu")
            await menu_select(pilot, "disable:2")  # no modal — direct action
            await settle(pilot)
            assert ("set_disabled", "2", True) in fake.calls
            # the submenu pops back to root after the toggle
            from textual.widgets import ListView

            from claude_swap.tui.widgets import MenuItem

            menu = app.screen.query_one("#menu", ListView)
            ids = [item.action_id for item in menu.query(MenuItem)]
            assert ids[0] == "switch"

    async def test_disable_menu_row_reflects_state_and_re_enables(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2, disabled=True)],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "disable-menu")
            from textual.widgets import ListView, Static

            from claude_swap.tui.widgets import MenuItem

            menu = app.screen.query_one("#menu", ListView)
            labels = [
                item.query_one(Static).render().plain for item in menu.query(MenuItem)
            ]
            # the already-disabled account offers to enable; the active one to disable
            assert any("(disabled)" in label and "enable" in label for label in labels)
            assert any("disable" in label and "(disabled)" not in label for label in labels)
            # selecting the disabled account flips it back on
            await menu_select(pilot, "disable:2")
            await settle(pilot)
            assert ("set_disabled", "2", False) in fake.calls

    async def test_cap_menu_sets_and_clears_a_weekly_cap(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2, alias="dev")], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from textual.widgets import ListView, Static

            from claude_swap.tui.widgets import MenuItem

            menu = app.screen.query_one("#menu", ListView)
            for state, value in (("none", "80"), ("80%", "none")):
                await menu_select(pilot, "cap-menu")
                row = list(menu.query(MenuItem))[1]
                assert row.query_one(Static).render().plain == (
                    f"2  dev (user2@example.com)   {state}"
                )
                await menu_select(pilot, "cap:2")
                await menu_select(pilot, f"set-cap:2:{value}")
                await settle(pilot)
                assert list(menu.query(MenuItem))[0].action_id == "switch"
                await settle(pilot)  # the refresh the action started
                panel = app.screen.query_one("#accounts-panel").render().plain
                assert ("cap 80%" if value == "80" else "user2") in panel
                assert ("cap" in panel) is (value == "80")
            assert fake.calls == [
                ("set_weekly_cap", "2", 80.0),
                ("set_weekly_cap", "2", None),
            ]

    async def test_modal_arrow_keys_choose_button(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "remove-menu")
            await menu_select(pilot, "remove:2")  # → confirm modal
            # focus starts on the confirm button; → moves to Cancel, enter presses it
            await pilot.press("right", "enter")
            await settle(pilot)
            assert not any(call[0] == "remove" for call in fake.calls)
            # reopen (menu index still on account 2), ← back to confirm, press it
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("right", "left", "enter")
            await settle(pilot)
            assert ("remove", "2", True) in fake.calls

    async def test_full_refresh_binding(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await pilot.press("f")
            await settle(pilot)
            assert fake.fetch_sets[-1] is None  # full on-demand pass

    async def test_a_requested_refresh_makes_the_source_read(self, tmp_path, monkeypatch):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        invalidated = []
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            monkeypatch.setattr(app.source, "invalidate", lambda: invalidated.append(1))
            app.request_refresh()  # a switch or any user action asks for one this way
            assert invalidated == [1]

    async def test_add_token_via_menu_passes_assume_yes(self, tmp_path):
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "add-token")
            from textual.widgets import Input

            app.screen.query_one("#token", Input).value = "sk-ant-oat01-test"
            app.screen.query_one("#slot", Input).value = "5"
            await pilot.click("#add")
            await settle(pilot)
            assert ("add_token", "sk-ant-oat01-test", None, 5, True) in fake.calls
            assert fake.shown == [{}]  # slot 5 was shown as free

    async def test_add_token_overwrite_hands_over_the_row_it_named(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "add-token")
            from textual.widgets import Input

            app.screen.query_one("#token", Input).value = "sk-ant-oat01-test"
            app.screen.query_one("#slot", Input).value = "2"
            await pilot.click("#add")
            await pilot.pause()
            fake._accounts[1] = make_account(2, email="later@example.com")
            app.snapshot = fake.accounts_snapshot()
            await pilot.press("y")
            await settle(pilot)
            assert [row["email"] for row in fake.shown] == ["user2@example.com"]

    async def test_add_token_with_a_slot_waits_for_the_account_list(self, tmp_path):
        release = threading.Event()

        class NoListYet(FakeSwitcher):
            def accounts_snapshot(self, fetch: set[str] | None = None):
                release.wait(timeout=5)
                return super().accounts_snapshot(fetch)

        fake = NoListYet([make_account(2)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            try:
                await menu_select(pilot, "add-menu")
                await menu_select(pilot, "add-token")
                from textual.widgets import Input

                app.screen.query_one("#token", Input).value = "sk-ant-oat01-test"
                app.screen.query_one("#slot", Input).value = "2"
                await pilot.click("#add")
                await pilot.pause()
                said = [n.message for n in app._notifications]
            finally:
                release.set()
            await settle(pilot)
        assert any("account list is still loading" in message for message in said)
        assert not any(call[0] == "add_token" for call in fake.calls)

    async def test_remove_acts_on_the_row_the_user_picked(self, temp_home):
        """The list is drawn once and the snapshot is polled under it: the slot
        holds another account by the pick, and a third by the answer."""
        switcher = _managing(_TWO_ORGS)
        fake = RealRosterSwitcher(switcher, temp_home)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "remove-menu")
            ClaudeAccountSwitcher().swap_accounts("1", "2")
            app.snapshot = fake.accounts_snapshot()
            await menu_select(pilot, "remove:2")
            dialog = app.screen.query_one(".modal-body").render().plain
            ClaudeAccountSwitcher().add_account_from_token(
                "tok-c", "c@x.com", slot=2, assume_yes=True
            )
            app.snapshot = fake.accounts_snapshot()
            await pilot.press("y")
            await settle(pilot)
            from claude_swap.tui.modals import OutputModal

            assert isinstance(app.screen, OutputModal)
            screen = app.screen.query_one(".modal-output Static").render().plain
        assert "Remove account 2 (me@x.com [org-two])?" in dialog
        assert "Slot 2 now holds c@x.com [personal]; it held me@x.com [org-two]" in (
            " ".join(screen.split())
        )
        assert sorted(row["email"] for row in fake.rows().values()) == [
            "c@x.com", "me@x.com",
        ]

    async def test_cap_goes_to_the_account_the_user_picked(self, temp_home):
        """The slots are swapped while the value menu is open."""
        email = "a.rather.long.mailbox.name.for.a.narrow.screen@example.com"
        switcher = _managing(
            {num: (tag, email, org) for num, (tag, _, org) in _TWO_ORGS.items()}
        )
        fake = RealRosterSwitcher(switcher, temp_home)
        app = make_app(fake)
        async with app.run_test(size=(80, 32)) as pilot:
            await settle(pilot)

            await menu_select(pilot, "cap-menu")
            await menu_select(pilot, "cap:2")
            heading = app.screen.query_one("#menu-title")
            title = "".join(
                line.text for line in heading.render_lines(heading.size.region)
            )
            values_height = app.screen.query_one("#menu").size.height
            ClaudeAccountSwitcher().swap_accounts("1", "2")
            app.snapshot = fake.accounts_snapshot()
            await menu_select(pilot, "set-cap:2:80")
            await settle(pilot)
            from claude_swap.tui.modals import OutputModal

            assert isinstance(app.screen, OutputModal)
            screen = app.screen.query_one(".modal-output Static").render().plain
        assert "[org-two]" in title  # wrapped onto a second row, not cut off
        assert values_height > 1
        assert f"it held {email} [org-two]" in " ".join(screen.split())
        assert not any("weeklyCap" in row for row in fake.rows().values())

    async def test_remove_line_keeps_its_row_when_the_menu_is_built_twice(
        self, tmp_path
    ):
        fake = FakeSwitcher([make_account(1, active=True), make_account(2)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "remove-menu")
            fake._accounts[1] = make_account(2, email="later@example.com")
            app.snapshot = fake.accounts_snapshot()
            await app.screen._dispatch("remove-menu")  # a second Enter, before a redraw
            await pilot.pause()
            await menu_select(pilot, "back")
            from textual.widgets import ListView, Static

            line = app.screen.query_one("#menu", ListView).children[1]
            label = line.query_one(Static).render().plain
            await menu_select(pilot, "remove:2")
            dialog = app.screen.query_one(".modal-body").render().plain
        assert "user2@example.com" in label
        assert "user2@example.com" in dialog

    async def test_add_token_occupied_slot_asks_first(self, tmp_path):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "add-menu")
            await menu_select(pilot, "add-token")
            from textual.widgets import Input

            app.screen.query_one("#token", Input).value = "sk-ant-oat01-test"
            app.screen.query_one("#slot", Input).value = "2"
            await pilot.click("#add")
            await pilot.pause()
            from claude_swap.tui.modals import ConfirmModal

            assert isinstance(app.screen, ConfirmModal)  # overwrite confirm
            await pilot.press("n")
            await settle(pilot)
            assert not any(call[0] == "add_token" for call in fake.calls)

    async def test_empty_state_hint_in_panel(self, tmp_path):
        fake = FakeSwitcher([], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            from claude_swap.tui.widgets import AccountsPanel

            panel = app.screen.query_one(AccountsPanel).render().plain
            assert "No managed accounts yet" in panel

    async def test_palette_is_disabled(self, tmp_path):
        from claude_swap.tui.app import CswapApp

        assert CswapApp.ENABLE_COMMAND_PALETTE is False


@pytest.mark.asyncio
class TestWatchScreen:
    def _fake(self, tmp_path):
        return FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )

    async def test_w_opens_monitor_without_cursor(self, tmp_path):
        app = make_app(self._fake(tmp_path))
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("w")
            await pilot.pause()
            from textual.widgets import ListView

            from claude_swap.tui.dashboard import WatchScreen
            from claude_swap.tui.widgets import AccountItem

            assert isinstance(app.screen, WatchScreen)
            listview = app.screen.query_one("#accounts", ListView)
            assert len(list(listview.query(AccountItem))) == 2  # full cards
            assert listview.index is None  # monitor mode: no cursor
            await pilot.press("enter")  # inert while just watching
            await settle(pilot)
            assert not any(call[0] == "switch_to" for call in fake_calls(app))

    async def test_s_arms_selection_switch_stays_watching(self, tmp_path):
        fake = self._fake(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("w")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            from textual.widgets import ListView

            from claude_swap.tui.dashboard import WatchScreen

            listview = app.screen.query_one("#accounts", ListView)
            assert listview.index == 0  # cursor armed, on the active account
            await pilot.press("down", "enter")
            await settle(pilot)
            assert ("switch_to", "2") in fake.calls
            assert isinstance(app.screen, WatchScreen)  # stayed watching
            assert app.screen.query_one("#accounts", ListView).index is None
            assert app.snapshot.active_number == "2"

    async def test_escape_disarms_then_leaves(self, tmp_path):
        fake = self._fake(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("w")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            await pilot.press("escape")  # disarm selection only
            await pilot.pause()
            from textual.widgets import ListView

            from claude_swap.tui.dashboard import DashboardScreen, WatchScreen

            assert isinstance(app.screen, WatchScreen)
            assert app.screen.query_one("#accounts", ListView).index is None
            await pilot.press("escape")  # now leave
            await pilot.pause()
            assert isinstance(app.screen, DashboardScreen)
            assert not any(call[0] == "switch_to" for call in fake.calls)

    async def test_menu_watch_entry_opens_it(self, tmp_path):
        app = make_app(self._fake(tmp_path))
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await menu_select(pilot, "watch")
            from claude_swap.tui.dashboard import WatchScreen

            assert isinstance(app.screen, WatchScreen)

    async def test_app_start_watch_stacks_over_dashboard(self, tmp_path):
        from claude_swap.tui.app import CswapApp

        app = CswapApp(self._fake(tmp_path), start="watch")
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            from claude_swap.tui.dashboard import DashboardScreen, WatchScreen

            assert isinstance(app.screen, WatchScreen)
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, DashboardScreen)

    async def test_blocked_normal_allows_store_only_repaint_without_stale_overpaint(
        self, tmp_path
    ):
        normal = make_account(1, active=True, entry=make_usage_at(100.0, pct=10.0))
        store = make_account(1, active=True, entry=make_usage_at(200.0, pct=80.0))
        fake = BlockingSnapshotSwitcher(normal, store, tmp_path)
        app = make_app(fake)

        async with app.run_test(size=(100, 40)) as pilot:
            await wait_event(fake.normal_started)
            app._tick()
            await wait_event(fake.store_done)
            await pilot.pause()
            assert app.snapshot.accounts[0].usage.last_good["five_hour"]["pct"] == 80.0

            fake.normal_release.set()
            await wait_event(fake.normal_done)
            await pilot.pause()
            assert app.snapshot.accounts[0].usage.last_good["five_hour"]["pct"] == 80.0
            assert fake.fetch_sets == [None, set()]

    async def test_late_normal_can_advance_usage_after_store_repaint(self, tmp_path):
        normal = make_account(1, active=True, entry=make_usage_at(200.0, pct=80.0))
        store = make_account(1, active=True, entry=make_usage_at(100.0, pct=10.0))
        fake = BlockingSnapshotSwitcher(normal, store, tmp_path)
        app = make_app(fake)

        async with app.run_test(size=(100, 40)) as pilot:
            await wait_event(fake.normal_started)
            app._tick()
            await wait_event(fake.store_done)
            await pilot.pause()
            assert app.snapshot.accounts[0].usage.last_good["five_hour"]["pct"] == 10.0

            fake.normal_release.set()
            await wait_event(fake.normal_done)
            await pilot.pause()
            assert app.snapshot.accounts[0].usage.last_good["five_hour"]["pct"] == 80.0

    async def test_repeated_ticks_keep_store_lane_single_flight(self, tmp_path):
        normal = make_account(1, active=True, entry=make_usage_at(100.0, pct=10.0))
        store = make_account(1, active=True, entry=make_usage_at(200.0, pct=80.0))
        fake = BlockingSnapshotSwitcher(normal, store, tmp_path)
        fake.block_store = True
        app = make_app(fake)

        async with app.run_test(size=(100, 40)):
            await wait_event(fake.normal_started)
            app._tick()
            await wait_event(fake.store_started)
            app._tick()
            app._tick()
            assert fake.fetch_sets == [None, set()]
            fake.store_release.set()
            fake.normal_release.set()
            await wait_event(fake.store_done)
            await wait_event(fake.normal_done)

    async def test_store_only_mode_launches_only_store_lane(self, tmp_path):
        fake = self._fake(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            fake.fetch_sets.clear()
            app.set_store_only(True)
            await settle(pilot)
            assert fake.fetch_sets == [set()]

    async def test_auto_mode_refreshes_plans_outside_the_snapshot(self, tmp_path):
        fake = self._fake(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            assert fake.plan_refreshes == 0
            app.set_store_only(True)
            await settle(pilot)
            assert fake.plan_refreshes >= 1

    async def test_watch_title_shows_snapshot_age_and_long_refresh(self, tmp_path):
        app = make_app(self._fake(tmp_path))
        async with app.run_test(size=(100, 40)) as pilot:
            await settle(pilot)
            await pilot.press("w")
            await pilot.pause()
            from textual.widgets import Static

            title = app.screen.query_one("#list-title", Static)
            # Fresh snapshots stay quiet; the age note is a staleness alarm.
            assert "snapshot" not in title.render().plain
            app.snapshot = dataclasses.replace(
                app.snapshot, taken_at=time.time() - app.SNAPSHOT_AGE_NOTE_S - 1.0
            )
            app._update_refresh_status()
            await pilot.pause()
            assert "snapshot 1m ago" in title.render().plain
            app._normal_refreshing = True
            app._normal_started_at = time.time() - app.POLL_INTERVAL_S - 1.0
            app._update_refresh_status()
            await pilot.pause()
            assert "refreshing" in title.render().plain


def fake_calls(app) -> list[tuple]:
    return app.switcher.calls



class _FakeEngine:
    """Stands in for AutoSwitchEngine: records construction, blocks until stop."""

    instances: list["_FakeEngine"] = []
    held_out_active = None

    def __init__(self, switcher, settings, on_event, *, dry_run=False, **kwargs):
        self.settings = settings
        self.on_event = on_event
        self.dry_run = dry_run
        self.demoted_from_live = False
        self.stopped = False
        self.applied_thresholds: list[float] = []
        self.wakes = 0
        self._stop = threading.Event()
        _FakeEngine.instances.append(self)

    def run_loop(self) -> int:
        self.on_event(NoSwitchEvent(reason="cooldown"))
        self._stop.wait(30)
        return 0

    def stop(self, reason: str = "stopped") -> None:
        self.stopped = reason
        self._stop.set()

    def apply_threshold(self, threshold: float) -> None:
        self.settings = dataclasses.replace(self.settings, threshold=threshold)
        self.applied_thresholds.append(threshold)

    def apply_strategy(self, strategy: str) -> None:
        self.settings = dataclasses.replace(self.settings, strategy=strategy)

    def wake(self) -> None:
        self.wakes += 1


@pytest.fixture
def fake_engine(monkeypatch):
    _FakeEngine.instances = []
    monkeypatch.setattr(
        "claude_swap.tui.autoview.AutoSwitchEngine", _FakeEngine
    )
    return _FakeEngine


@pytest.mark.asyncio
class TestAutoScreen:
    async def _open(self, pilot):
        await settle(pilot)
        await pilot.press("g")
        await pilot.pause()

    async def test_opens_in_dry_run_and_store_only(self, tmp_path, fake_engine):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            from claude_swap.tui.autoview import AutoScreen

            assert isinstance(app.screen, AutoScreen)
            assert len(fake_engine.instances) == 1
            assert fake_engine.instances[0].dry_run is True
            assert app._store_only is True
            await settle(pilot)
            # engine event reached the log via call_from_thread
            from textual.widgets import RichLog

            assert len(app.screen.query_one("#event-log", RichLog).lines) > 0

    async def test_the_auto_flag_opens_the_view_and_starts_live(
        self, tmp_path, fake_engine
    ):
        """Both halves in one: `--auto` must SHOW the auto view (not merely
        construct it and never push it) and the engine it starts must be LIVE."""
        from textual.widgets import Static

        from claude_swap.tui.app import CswapApp
        from claude_swap.tui.autoview import AutoScreen

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = CswapApp(fake, start="auto")
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause(0)  # `pause()` waits for cpu idle, about 0.1 s
            assert isinstance(app.screen, AutoScreen)
            assert fake_engine.instances, "no engine was constructed"
            assert fake_engine.instances[-1].dry_run is False, (
                "--auto did not start a LIVE engine"
            )
            badge = app.screen.query_one("#mode-badge", Static)
            assert badge.render().plain.strip() == "LIVE"

    async def test_summary_shows_snapshot_age(self, tmp_path, fake_engine):
        """An old snapshot, or a refresh running long, leads the summary line:
        the auto screen only reads the store, so a hung read must show."""
        from textual.widgets import Static

        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)  # on_mount starts a store worker
            summary = app.screen.query_one("#auto-summary", Static)
            assert "snapshot" not in summary.render().plain
            app.snapshot = dataclasses.replace(
                app.snapshot, taken_at=time.time() - app.SNAPSHOT_AGE_NOTE_S - 1.0
            )
            app._update_refresh_status()
            await pilot.pause()
            # leading: the title row is one line and clips the end of the text
            assert summary.render().plain.startswith("snapshot 1m ago · auto-switch")
            app._normal_refreshing = True
            app._normal_started_at = time.time() - app.POLL_INTERVAL_S - 1.0
            app._update_refresh_status()
            await pilot.pause()
            assert "refreshing" in summary.render().plain

    async def test_go_live_requires_confirmation(self, tmp_path, fake_engine):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("l")
            await pilot.pause()
            from claude_swap.tui.modals import ConfirmModal

            assert isinstance(app.screen, ConfirmModal)
            await pilot.press("y")
            await settle(pilot)
            assert len(fake_engine.instances) == 2
            assert fake_engine.instances[0].stopped == "switched to LIVE"
            assert fake_engine.instances[1].dry_run is False
            await pilot.press("l")
            await settle(pilot)
            assert fake_engine.instances[1].stopped == "switched to dry-run"

    async def test_back_stops_engine_and_restores_fetching(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("escape")
            await settle(pilot)
            from claude_swap.tui.dashboard import DashboardScreen

            assert isinstance(app.screen, DashboardScreen)
            assert fake_engine.instances[0].stopped == "view closed"
            assert app._store_only is False

    async def test_threshold_adjust_is_session_only(self, tmp_path, fake_engine):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            screen = app.screen
            assert app.threshold_pct == 90.0  # mount syncs to the file value
            await pilot.press("right")  # inert outside adjust mode
            await pilot.pause()
            assert screen._settings.threshold == 90.0
            await pilot.press("t", "right", "right", "right")
            await pilot.pause()
            assert screen._settings.threshold == 93.0
            assert app.threshold_pct == 93.0
            engine = fake_engine.instances[0]
            assert engine.applied_thresholds == [91.0, 92.0, 93.0]
            from textual.widgets import Static

            summary = screen.query_one("#auto-summary", Static)
            assert "threshold 93% (session)" in summary.render().plain
            await pilot.press("enter")
            await pilot.pause()
            assert engine.wakes == 1  # one forced tick on leaving the mode
            # the override lives in memory only — nothing was persisted
            assert not (tmp_path / "settings.json").exists()
            # a dry↔live restart rebuilds the engine from the adjusted copy
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            assert fake_engine.instances[1].settings.threshold == 93.0
            await pilot.press("escape")
            await settle(pilot)
            # leaving the screen reverts the tick and unpins poll planning
            assert app.threshold_pct == 90.0
            assert fake._poll_inputs_override is None

    async def test_threshold_adjust_escape_exits_mode_not_screen(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            from claude_swap.tui.autoview import AutoScreen

            await pilot.press("t")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert isinstance(app.screen, AutoScreen)
            # no net change → no forced tick
            assert fake_engine.instances[0].wakes == 0
            await pilot.press("escape")
            await settle(pilot)
            from claude_swap.tui.dashboard import DashboardScreen

            assert isinstance(app.screen, DashboardScreen)

    async def test_threshold_clamps_and_keeps_meaningful_decimals(
        self, tmp_path, fake_engine
    ):
        import json as _json

        (tmp_path / "settings.json").write_text(_json.dumps({
            "schemaVersion": 1, "autoswitch": {"threshold": 99.0},
        }))
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            screen = app.screen
            await pilot.press("t", "right", "right")
            await pilot.pause()
            assert screen._settings.threshold == 99.9  # spec's upper bound
            from textual.widgets import Static

            summary = screen.query_one("#auto-summary", Static)
            # never a lying "100%"
            assert "threshold 99.9% (session)" in summary.render().plain
            screen.action_threshold_step(-60.0)
            await pilot.pause()
            assert screen._settings.threshold == 40.0  # spec's lower bound

    async def test_strategy_key_is_session_only(
        self, tmp_path, fake_engine, monkeypatch
    ):
        import json as _json

        from textual.widgets import RichLog, Static

        from claude_swap.settings import AUTOSWITCH_STRATEGIES
        from claude_swap.tui import autoview

        def settle_after(seconds: float) -> None:
            monkeypatch.setattr(autoview, "STRATEGY_SETTLE_S", seconds)

        settle_after(60.0)  # no timer fires unless the test asks for it
        # The last of the tuple, so the first press has to wrap.
        configured = AUTOSWITCH_STRATEGIES[-1]
        saved = _json.dumps({
            "schemaVersion": 1, "autoswitch": {"strategy": configured},
        })
        (tmp_path / "settings.json").write_text(saved)
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            summary = app.screen.query_one("#auto-summary", Static)
            engine = fake_engine.instances[0]
            assert f"90% · {configured} · poll" in summary.render().plain
            screen = app.screen
            for strategy in AUTOSWITCH_STRATEGIES:  # a full round
                await pilot.press("s")
                await pilot.pause()
                mark = "" if strategy == configured else " (session)"
                assert f"90% · {strategy}{mark} · poll" in summary.render().plain
                assert engine.wakes == 0
                assert engine.settings.strategy == configured
            screen._apply_strategy()
            assert engine.wakes == 0  # back where it was: nothing to decide

            # A press restarts the wait, so the first one's timer never fires.
            settle_after(0.01)
            screen.action_cycle_strategy()
            settle_after(60.0)
            screen.action_cycle_strategy()
            await pilot.pause(0.1)
            assert engine.wakes == 0

            settle_after(0.01)
            await pilot.press("s")
            for _ in range(100):
                if engine.wakes:
                    break
                await pilot.pause(0.01)
            assert engine.wakes == 1
            assert engine.settings.strategy == AUTOSWITCH_STRATEGIES[2]
            log = screen.query_one("#event-log", RichLog)
            assert [
                line.text.strip()
                for line in log.lines
                if "strategy set to" in line.text
            ] == [f"— strategy set to {AUTOSWITCH_STRATEGIES[2]} for this session —"]

            # A restart before the wait ends is built with the chosen one.
            settle_after(60.0)
            await pilot.press("s", "s")
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            assert fake_engine.instances[1].settings.strategy == AUTOSWITCH_STRATEGIES[4]
            assert (tmp_path / "settings.json").read_text() == saved

    async def test_the_threshold_key_works_under_dynamic(
        self, tmp_path, fake_engine
    ):
        from textual.widgets import Static

        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1, "autoswitch": {"strategy": "dynamic"},
        }))
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            summary = app.screen.query_one("#auto-summary", Static)
            assert "90% · dynamic · poll" in summary.render().plain
            await pilot.press("t", "left")
            await pilot.pause()
            assert "89% (session) · dynamic · poll" in summary.render().plain
            assert fake_engine.instances[0].settings.threshold == 89.0
            assert app.threshold_pct == 89.0

    async def test_candidates_ranked_by_headroom(self, tmp_path, fake_engine):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(80.0, 10.0)),
                make_account(3, entry=make_entry(15.0, 5.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )

    async def test_candidates_rank_no_window_past_its_reset(
        self, tmp_path, fake_engine
    ):
        ended = make_entry(100.0, 10.0)
        for window in ended.last_good.values():
            window["resets_at"] = _iso_in(-60)
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(40.0, 10.0)),
                make_account(3, entry=ended),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )
            assert "user3@example.com  5h ?" in plain

    async def test_a_row_shows_no_cap_reached_in_a_week_that_has_ended(self):
        from claude_swap.tui.widgets import mini_account_text

        acc = _capped_week_ended()
        assert "  cap 50%" in mini_account_text(acc, time.time()).plain

    async def test_candidates_show_no_cap_reached_in_a_week_that_has_ended(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                _capped_week_ended(),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert "(cap 50%)" not in plain

    async def test_candidate_with_a_reading_too_old_to_trust_ranks_last(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(5.0, 5.0, age_s=STALE_OK_S + 1)),
                make_account(3, entry=make_entry(80.0, 10.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert "user2@example.com  usage unknown" in plain
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )

    async def test_candidates_rank_by_policy_headroom_under_a_weekly_line(
        self, tmp_path, fake_engine
    ):
        """The 'Next best' list is the engine's own ordering: under a weekly
        line a 7d 93% account outranks a 5h 95% one (18.5 vs 5 policy points;
        raw pct would put it last), each row names the window that binds and
        the line it is judged against, and the summary shows the line."""
        import json as _json

        (tmp_path / "settings.json").write_text(_json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"threshold": 85, "weeklyThreshold": 97},
        }))
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(5.0, 93.0)),
                make_account(3, entry=make_entry(95.0, 47.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user2@example.com") < plain.index(
                "user3@example.com"
            )
            assert "7d  93% used (line 97%)" in plain
            assert "5h  95% used (line 85%)" in plain
            summary = app.screen.query_one("#auto-summary", Static).render().plain
            assert "threshold 85%" in summary and "weekly 97%" in summary
            assert app.weekly_threshold_pct == 97.0

    async def test_candidates_list_a_spent_account_after_one_with_room(
        self, tmp_path, fake_engine
    ):
        """Under a weekly line above 99, a 7d 99% account scores more policy
        points than a 5h 95% one, but it is spent and no switch lands on it."""
        import json as _json

        (tmp_path / "settings.json").write_text(_json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"threshold": 90, "weeklyThreshold": 99.5},
        }))
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(0.0, 99.0)),
                make_account(3, entry=make_entry(95.0, 20.0)),
                dataclasses.replace(
                    make_account(4, entry=make_entry(0.0, 50.0)),
                    policy=AccountPolicy(weekly_cap=40.0),
                ),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            places = [plain.index(f"user{n}@example.com") for n in (3, 2, 4)]
            assert places == sorted(places), plain
            assert "7d  99% used (line 99.5%)" in plain

    async def test_candidates_follow_a_session_threshold_adjust(
        self, tmp_path, fake_engine
    ):
        """The list ranks by the lines in force: a session adjust must re-rank
        it and move the 5h rows' line label at once, not at the next snapshot.
        At 85/97 the 7d 93% row (18.5 policy points) outranks the 5h 83% row
        (17); at 88/97 it falls to 15.6 and the order flips."""
        import json as _json

        (tmp_path / "settings.json").write_text(_json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"threshold": 85, "weeklyThreshold": 97},
        }))
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(83.0, 10.0)),
                make_account(3, entry=make_entry(5.0, 93.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index("user2@example.com")
            assert "5h  83% used (line 85%)" in plain
            await pilot.press("t", "right", "right", "right")
            await pilot.pause()
            assert app.screen._settings.threshold == 88.0
            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user2@example.com") < plain.index("user3@example.com")
            assert "5h  83% used (line 88%)" in plain
            assert "7d  93% used (line 97%)" in plain

    async def test_candidates_put_a_capped_account_behind_every_reading(
        self, tmp_path, fake_engine
    ):
        """The engine never lands on an account at its weekly cap, however much
        room it has under its line."""
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(None, None)),
                make_account(3, entry=make_entry(sentinel=USAGE_API_KEY)),
                dataclasses.replace(
                    make_account(4, entry=make_entry(5.0, 60.0)),
                    policy=AccountPolicy(weekly_cap=50.0),
                ),
                make_account(5, entry=make_entry(70.0, 10.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            rows = plain.splitlines()[1:]
            assert [row.split()[0] for row in rows] == ["5", "4", "3", "2"]
            assert rows[1].endswith("7d  60% used (cap 50%)")

    async def test_candidates_show_no_line_without_a_weekly_one(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(2, entry=make_entry(42.0, 10.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert "5h  42% used" in plain
            assert "(line" not in plain
            summary = app.screen.query_one("#auto-summary", Static).render().plain
            assert "weekly" not in summary
            assert app.weekly_threshold_pct is None

    async def test_candidates_ranking_honors_configured_model(
        self, tmp_path, fake_engine
    ):
        """The 'Next best' ranking must use the same window set as the
        engine: with autoswitch.model set, a Fable-bound account ranks by
        its Fable pct, not its roomy 5h."""
        import json as _json

        (tmp_path / "settings.json").write_text(_json.dumps({
            "schemaVersion": 1, "autoswitch": {"model": "Fable"},
        }))
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                make_account(
                    2, entry=make_entry(10.0, 5.0, scoped=[("Fable", 95.0)])
                ),
                make_account(
                    3, entry=make_entry(50.0, 5.0, scoped=[("Fable", 20.0)])
                ),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            # On 5h alone #2 (10% used) would rank first; Fable 95% binds it
            # below #3 (50% binding).
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )

    async def test_a_promoted_engine_updates_the_badge(
        self, tmp_path, contended_fake_engine
    ):
        """Another engine holds the lock, then exits: the screen says dry-run
        for the refused LIVE request, and LIVE once the engine promotes."""
        from textual.widgets import RichLog, Static

        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            engine = contended_fake_engine.instances[-1]
            badge = app.screen.query_one("#mode-badge", Static)
            log = app.screen.query_one("#event-log", RichLog)
            assert badge.has_class("dry")
            assert "LIVE (will" not in "".join(line.text for line in log.lines)

            engine.promote.set()
            await wait_event(engine.promoted)

            assert badge.has_class("live")

    async def test_a_paused_engine_says_so_where_it_would_say_live(
        self, tmp_path
    ):
        """The real engine on an account held out of rotation, at 80 columns."""
        from textual.widgets import RichLog, Static

        held_out = [True]
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        fake.account_email = "user{}@example.com".format
        fake.is_account_disabled = lambda num: held_out[0]
        fake.recorded_account_number = lambda: "1"
        fake.was_disabled_in_use = lambda num: False
        fake.disabled_account_numbers = list
        fake.ended_login_numbers = set
        fake.account_kind_for = lambda num: "oauth"
        fake.usage_entries_by_account = lambda **kwargs: {"1": make_entry()}
        app = make_app(fake)

        async def until(done):
            for _ in range(200):
                if done():
                    break
                await asyncio.sleep(0.01)
            assert done()

        async with app.run_test(size=(80, 24)) as pilot:
            await self._open(pilot)
            badge = app.screen.query_one("#mode-badge", Static)
            log = app.screen.query_one("#event-log", RichLog)
            await until(lambda: "no switch" in "".join(l.text for l in log.lines))
            assert str(badge.render()) == " DRY-RUN "

            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            paused = " PAUSED: account 1 held out "
            await until(lambda: str(badge.render()) == paused)
            await pilot.pause()
            assert badge.region.width == len(paused)
            assert badge.region.right <= 80

            held_out[0] = False
            app.screen._engine.wake()
            await until(lambda: str(badge.render()) == " LIVE ")

    async def test_a_dead_engine_does_not_keep_the_live_badge(
        self, tmp_path, monkeypatch
    ):
        """The real engine, ending on an error rather than by `stop()`: the
        badge redraws on the event the exit emits."""
        from textual.widgets import Static

        from claude_swap.autoswitch import AutoSwitchEngine, TickOutcome

        die = threading.Event()

        def broken_wait(timeout=None):
            raise RuntimeError("boom")

        def tick(engine):
            die.wait(5)
            engine._wake.wait = broken_wait
            return TickOutcome.NO_ACTION

        monkeypatch.setattr(AutoSwitchEngine, "tick", tick)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            engine = app.screen._engine
            badge = app.screen.query_one("#mode-badge", Static)
            assert badge.has_class("live")

            die.set()
            for _ in range(200):
                if badge.has_class("dry"):
                    break
                await asyncio.sleep(0.01)

            assert engine.dry_run is True
            assert badge.has_class("dry")

    async def test_the_key_asks_again_after_a_demoted_engine_dies(
        self, tmp_path, monkeypatch
    ):
        """A crashed engine waits for no lock, so there is no request to
        withdraw."""
        from textual.widgets import RichLog

        from claude_swap.autoswitch import (
            LIVE_LOCK_FILENAME,
            AutoSwitchEngine,
            TickOutcome,
        )
        from claude_swap.locking import FileLock
        from claude_swap.tui.modals import ConfirmModal

        die = threading.Event()

        def broken_wait(timeout=None):
            raise RuntimeError("boom")

        def tick(engine):
            die.wait(5)
            engine._wake.wait = broken_wait
            return TickOutcome.NO_ACTION

        monkeypatch.setattr(AutoSwitchEngine, "tick", tick)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        holder = FileLock(fake.backup_dir / LIVE_LOCK_FILENAME, timeout=0)
        assert holder.acquire()
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            engine = app.screen._engine
            assert engine.demoted_from_live

            log = app.screen.query_one("#event-log", RichLog)
            die.set()
            for _ in range(200):
                if "engine stopped" in "".join(line.text for line in log.lines):
                    break
                await asyncio.sleep(0.01)
            assert "engine stopped" in "".join(line.text for line in log.lines)

            await pilot.press("l")
            await pilot.pause()

            assert isinstance(app.screen, ConfirmModal)
        holder.release()

    async def test_the_key_withdraws_a_waiting_live_request(
        self, tmp_path, monkeypatch
    ):
        """The real engine, demoted by a held lock, shows standby: the key
        returns it to a plain dry run, which does not take over when the lock
        comes free."""
        from textual.widgets import RichLog, Static

        from claude_swap.autoswitch import (
            LIVE_LOCK_FILENAME,
            AutoSwitchEngine,
            TickOutcome,
        )
        from claude_swap.locking import FileLock
        from claude_swap.tui.modals import ConfirmModal

        monkeypatch.setattr(
            AutoSwitchEngine, "tick", lambda engine: TickOutcome.NO_ACTION
        )
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        holder = FileLock(fake.backup_dir / LIVE_LOCK_FILENAME, timeout=0)
        assert holder.acquire()
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await pilot.press("l")
            await pilot.pause()
            await pilot.press("y")
            await settle(pilot)
            assert app.screen._engine.demoted_from_live
            badge = app.screen.query_one("#mode-badge", Static)
            log = app.screen.query_one("#event-log", RichLog)
            assert str(badge.render()) == " STANDBY "
            assert "engine started: STANDBY" in "".join(l.text for l in log.lines)

            await pilot.press("l")
            await pilot.pause()

            assert not isinstance(app.screen, ConfirmModal)
            engine = app.screen._engine
            holder.release()
            engine._retry_live_promotion()
            assert engine.dry_run and not engine.demoted_from_live
            assert str(badge.render()) == " DRY-RUN "

    async def test_the_key_withdraws_a_request_being_promoted(
        self, tmp_path, monkeypatch, fake_engine
    ):
        """A promotion landing while the key reads the flags: still a
        withdrawal, with no question asked."""
        from claude_swap.tui.modals import ConfirmModal

        class Promoting(fake_engine):
            armed = False

            @property
            def dry_run(self):
                value = self._dry_run
                if self.armed:
                    self._dry_run = self.demoted_from_live = False
                return value

            @dry_run.setter
            def dry_run(self, value):
                self._dry_run = value

        monkeypatch.setattr(
            "claude_swap.tui.autoview.AutoSwitchEngine", Promoting
        )
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            screen = app.screen
            engine = screen._engine
            engine.demoted_from_live = True
            toggle = screen.action_toggle_live

            def toggle_armed():
                # Armed at the key press, so no earlier redraw uses it up.
                engine.armed = True
                toggle()

            monkeypatch.setattr(screen, "action_toggle_live", toggle_armed)

            await pilot.press("l")
            await pilot.pause()

            assert engine.armed
            assert not isinstance(app.screen, ConfirmModal)
            assert engine.stopped and app.screen._engine.dry_run

    async def test_candidates_show_the_spend_of_a_budget_only_account(
        self, tmp_path, fake_engine
    ):
        fake = FakeSwitcher(
            [
                make_account(1, active=True),
                make_account(2, entry=make_entry(None, None, spend=_spend(95.0))),
                make_account(3, entry=make_entry(42.0, 10.0, spend=_spend(60.0))),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            rows = plain.splitlines()[2:]  # after the title and the heading
            # Ranked last, as an account without a binding window is.
            assert rows[0].endswith("user3@example.com  5h  42% used")
            assert rows[1].endswith("user2@example.com  $$  95%")

    @pytest.mark.parametrize("columns", [80, 140])
    async def test_candidates_line_up_in_columns(
        self, tmp_path, fake_engine, columns
    ):
        """Usage starts at one column and the percentages stand under each
        other. #8 fits an 80-column box only as it is, so it stays unpadded
        there and no row takes a second line."""
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"threshold": 85, "weeklyThreshold": 97, "model": "Fable"},
        }))
        emails = {
            "2": "abcd@example.com",
            "3": "a" * 23 + "@example.com",
            "4": "\uff41\uff42@example.com",  # two columns a character
            "5": "spend-only@example.com",
            "6": "an-api-key@example.com",
            "7": "no-figures@example.com",
            "8": "x" * 33 + "@example.com",
        }
        entries = {
            "2": make_entry(42.0, 10.0),
            "3": make_entry(5.0, 93.0),
            "4": make_entry(10.0, 5.0, scoped=[("Fable", 95.0)]),
            "5": make_entry(None, None, spend=_spend(95.0)),
            "6": make_entry(sentinel=USAGE_API_KEY),
            "7": make_entry(None, None),
            "8": make_entry(42.0, 10.0),
        }
        fake = FakeSwitcher(
            # Over its line: the list carries no note above its rows.
            [make_account(1, active=True, entry=make_entry(95.0))]
            + [make_account(n, email=emails[n], entry=entries[n]) for n in emails],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(columns, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            box = app.screen.query_one("#candidates", Static)
            lines = box.render().plain.splitlines()[1:]
            rows = {line.split()[0]: line for line in lines}
            assert len(lines) == len(emails) == box.size.height - 1
            assert all(cell_len(row) <= box.size.width for row in lines)
            if columns == 80:
                assert rows.pop("8") == f"   8  {emails['8']}  5h  42% used (line 85%)"
            starts, ends = set(), set()
            for number, row in rows.items():
                usage = row.partition(emails[number])[2].lstrip()
                starts.add(cell_len(row) - cell_len(usage))
                if "%" in usage:
                    ends.add(cell_len(row[: row.index("%")]))
            longest = max(cell_len(emails[number]) for number in rows)
            assert starts == {len("   2  ") + longest + len("  ")}
            assert len(ends) == 1

    async def test_candidates_are_padded_again_when_the_terminal_narrows(
        self, tmp_path, fake_engine, monkeypatch
    ):
        from textual.widgets import Static

        from claude_swap.tui.app import CswapApp

        # No poll: only the resize can redraw the list.
        monkeypatch.setattr(CswapApp, "POLL_INTERVAL_S", 3600)
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1, "autoswitch": {"model": "Fable"},
        }))
        long_label = make_entry(10.0, 5.0, scoped=[("Fable", 50.0)])
        fake = FakeSwitcher(
            [
                make_account(1, active=True),
                make_account(2, email="abcd@example.com"),
                make_account(3, email="abcde@example.com"),
                make_account(4, email="x" * 45 + "@example.com", entry=long_label),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(140, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            box = app.screen.query_one("#candidates", Static)
            short = "   2  abcd@example.com"
            assert f"{short}{' ' * 41}  5h     25% used" in box.render().plain
            await pilot.resize_terminal(80, 40)
            await pilot.pause()
            # #4 has no room here, so its longer label widens no other gap.
            assert f"{short}   5h  25% used" in box.render().plain

    async def test_candidates_line_up_every_kind_of_short_row(
        self, tmp_path, fake_engine
    ):
        """A capped week, a window past its reset (no "%" to line up, so the
        one of its "(line N%)" must not be taken), a spend and a plain window.
        A reason heading is not padded."""
        emails = {
            "2": "ab@example.com",
            "3": "a-much-longer-address@example.com",
            "4": "reset-passed@example.com",
            "5": "spend-only@example.com",
            "6": "off@example.com",
        }
        ended = make_entry(90.0, None)
        ended.last_good["five_hour"]["resets_at"] = _iso_in(-60)
        accounts = [
            make_account(1, active=True, entry=make_entry(95.0)),
            make_account(2, email=emails["2"], entry=make_entry(42.0, 10.0)),
            dataclasses.replace(
                make_account(3, email=emails["3"], entry=make_entry(5.0, 70.0)),
                policy=AccountPolicy(weekly_cap=60.0),
            ),
            dataclasses.replace(
                make_account(4, email=emails["4"], entry=ended),
                policy=AccountPolicy(threshold=75.0),
            ),
            make_account(
                5, email=emails["5"],
                entry=make_entry(None, None, spend=_spend(95.0)),
            ),
            make_account(6, email=emails["6"], disabled=True),
        ]

        lines = await self._panel(tmp_path, "best", accounts)

        def row(number: str, usage: str) -> str:
            return f"   {number}  {emails[number]:<{len(emails['3'])}}{usage}"

        assert sorted(lines[1:-2]) == [
            row("2", "  5h  42% used"),
            row("3", "  7d  70% used (cap 60%)"),
            row("4", "  5h ? (line 75%)"),
            row("5", "  $$  95%"),
        ]
        assert lines[-2:] == ["  disabled:", row("6", "  5h  25% used")]

    async def test_full_candidates_are_drawn_again_on_a_resize(
        self, tmp_path, fake_engine, monkeypatch
    ):
        from claude_swap.tui.app import CswapApp

        # No poll: only the resize can redraw the list.
        monkeypatch.setattr(CswapApp, "POLL_INTERVAL_S", 3600)
        _rows_settings(tmp_path)
        # An address that full rows cut at 80 columns and not at 140.
        accounts = [
            make_account(1, active=True, entry=_week(99.5)),
            make_account(2, email="x" * 45 + "@example.com", entry=_week(20, 5)),
            make_account(3, entry=_week(30, 5)),
        ]

        async def opened(columns: int, resized_to: int | None = None) -> list[str]:
            app = make_app(FakeSwitcher(accounts, tmp_path))
            async with app.run_test(size=(columns, 40)) as pilot:
                await self._open(pilot)
                await settle(pilot)
                if resized_to:
                    await pilot.resize_terminal(resized_to, 40)
                    await pilot.pause()
                return _best_lines(app)

        wide, narrow = await opened(140), await opened(80)

        assert wide != narrow
        assert all("⟳" in line for line in narrow[1:])  # still the full rows
        assert await opened(140, resized_to=80) == narrow

    async def test_leaving_with_a_redraw_pending(
        self, tmp_path, fake_engine, monkeypatch
    ):
        """Esc can land between a resize, the first layout's included, and the
        redraw it schedules."""
        from claude_swap.tui.autoview import AutoScreen

        on_resize = AutoScreen.on_resize

        def resize_then_leave(screen):
            on_resize(screen)
            screen.app.pop_screen()

        monkeypatch.setattr(AutoScreen, "on_resize", resize_then_leave)
        fake = FakeSwitcher(
            [make_account(1, active=True), make_account(2)], tmp_path
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            assert app.return_code is None
            assert not isinstance(app.screen, AutoScreen)

    async def _panel(
        self, tmp_path, strategy: str, accounts: list, width: int = 100,
        **autoswitch,
    ) -> list[str]:
        """The 'Next best' panel's lines."""
        from textual.widgets import Static

        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"strategy": strategy, **autoswitch},
        }))
        app = make_app(FakeSwitcher(accounts, tmp_path))
        async with app.run_test(size=(width, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            return app.screen.query_one("#candidates", Static).render().plain.split("\n")

    @staticmethod
    def _weekly(pct5: float, days: float, pct7: float = 10.0) -> UsageEntry:
        """A reading whose weekly window resets ``days`` ahead."""
        entry = make_entry(pct5, pct7)
        entry.last_good["seven_day"]["resets_at"] = _iso_in(days * 86400)
        return entry

    async def test_candidates_list_the_engines_pick_first(
        self, tmp_path, fake_engine
    ):
        lines = await self._panel(
            tmp_path, "weekly-first",
            [
                make_account(1, active=True, entry=self._weekly(95.0, 5)),
                make_account(2, entry=self._weekly(10.0, 4)),  # most room
                make_account(3, entry=self._weekly(40.0, 1)),  # soonest reset
                make_account(4, entry=self._weekly(100.0, 2)),
            ],
        )

        assert [line.split()[1] for line in lines[1:]] == [
            f"user{n}@example.com" for n in (3, 2, 4)
        ]
        # An account the engine passes over keeps its row as it is.
        assert lines[3] == "   4  user4@example.com  5h 100% used"

    @pytest.mark.parametrize(
        ("strategy", "order"),
        [
            ("best", (5, 2, 3)),
            # Who would follow first: "5" has more room than "2", and its
            # weekly window resets later. "3" is spent.
            ("weekly-first", (2, 5, 3)),
            ("consume-first", (2, 5, 3)),
            ("priority-consume-first", (2, 5, 3)),
        ],
    )
    async def test_candidates_below_the_line_say_the_engine_stays(
        self, tmp_path, fake_engine, strategy, order
    ):
        lines = await self._panel(
            tmp_path, strategy,
            [
                make_account(1, active=True, entry=self._weekly(20.0, 2)),
                make_account(2, entry=self._weekly(60.0, 3)),
                make_account(3, entry=self._weekly(10.0, 0.5, 100.0)),  # spent
                make_account(4, entry=self._weekly(10.0, 1), disabled=True),
                make_account(5, entry=self._weekly(10.0, 4)),
            ],
        )

        assert lines[1] == "  active account below its line: staying"
        assert [line.split()[1] if "@" in line else line for line in lines[2:]] == [
            *(f"user{n}@example.com" for n in order),
            "  disabled:", "user4@example.com",
        ]

    async def test_candidates_of_a_spent_account_begin_with_the_one_back_first(
        self, tmp_path, fake_engine
    ):
        lines = await self._panel(
            tmp_path, "best",
            [
                make_account(1, active=True, entry=self._weekly(10.0, 5, 100.0)),
                make_account(2, entry=self._weekly(10.0, 3, 100.0)),
                make_account(3, entry=self._weekly(10.0, 1, 100.0)),
            ],
        )

        assert [line.split()[1] for line in lines[1:]] == [
            "user3@example.com", "user2@example.com",
        ]

    async def test_candidates_go_by_headroom_when_nobody_would_follow(
        self, tmp_path, fake_engine
    ):
        lines = await self._panel(
            tmp_path, "weekly-first",
            [
                make_account(1, active=True, entry=self._weekly(20.0, 2)),
                make_account(2, entry=self._weekly(100.0, 1)),
                make_account(3, entry=self._weekly(10.0, 3), disabled=True),
                make_account(4, entry=self._weekly(10.0, 0.5, 100.0)),
            ],
        )

        assert lines[1] == "  active account below its line: staying"
        # However soon a weekly window resets.
        assert [line.split()[1] if "@" in line else line for line in lines[2:]] == [
            "user2@example.com", "user4@example.com",
            "  disabled:", "user3@example.com",
        ]

    @pytest.mark.parametrize(
        "peers, spent",
        [
            # (7d pct, days to its reset, own switch line): the soonest reset,
            # the most headroom, one over its own line.
            (((90, 2, None), (10, 4, None), (60, 3, 50)), {"4"}),
            # All over their lines: whoever follows is still said to be.
            (((80, 2, 50), (60, 4, 50), (70, 3, 50)), {"2", "3", "4"}),
        ],
        ids=["one-over-its-line", "all-over-their-lines"],
    )
    async def test_staying_lists_begin_with_whom_the_engine_takes_at_the_line(
        self, tmp_path, temp_home, fake_engine, peers, spent
    ):
        from unittest.mock import patch

        from tests.test_autoswitch import EngineHarness, _entry_for, _iso_at, _usage7

        h = EngineHarness(
            temp_home, strategy="dynamic", model="Fable",
            threshold=98.0, hysteresis_pct=2.0,  # as `_rows_settings` writes
        )
        h.clock.now = time.time()  # the screens read the real clock
        for number in range(1, 5):
            h.seed(number, f"user{number}@example.com")
        h.make_live("user1@example.com", 1)
        h.engine = h._make_engine(dry_run=True)
        for number, (_pct, _days, line) in enumerate(peers, 2):
            if line is not None:
                h.switcher.set_account_threshold(str(number), line)

        def entry(pct7: float, days: float) -> UsageEntry:
            reset = _iso_at(h.clock.now + days * 86400)
            return _entry_for(_usage7(10, pct7, reset), h.clock.now)

        entries = {
            str(number): entry(pct, days)
            for number, (pct, days, _line) in enumerate(peers, 2)
        }
        entries["1"] = entry(50, 1)
        with patch.object(
            h.switcher, "_collect_usage_entries", return_value=entries
        ):
            accounts = list(h.switcher.accounts_snapshot(fetch=set()).accounts)
        h.tick_with_entries(entries)
        assert not [e for e in h.events if isinstance(e, SwitchEvent)], h.events
        h.tick_with_entries({**entries, "1": entry(98, 1)})
        (taken,) = [
            str(e.to_ref["number"]) for e in h.events if isinstance(e, SwitchEvent)
        ]
        _rows_settings(tmp_path, threshold=98)

        dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        rows = {row.split()[0]: row for row in best if "@" in row}
        assert dashboard[0].split()[0] == taken, dashboard
        assert next(iter(rows)) == taken, best
        assert best[0] == (
            "Next best (soonest 7d reset)" if len(spent) == 1
            else "Next best (most headroom)"
        )
        assert not [row for row in rows.values() if "no headroom left" in row], best
        assert {n for n, row in rows.items() if row.endswith("%")} >= spent, best
        assert [row.split()[0] for row in dashboard] == list(rows), dashboard

    async def test_candidates_out_of_rotation_stand_last_under_their_reason(
        self, tmp_path, fake_engine
    ):
        (tmp_path / "autoswitch_state.json").write_text(
            json.dumps({"quarantine": {"3": {}, "7": {}}})
        )

        lines = await self._panel(
            tmp_path, "best",
            [
                make_account(1, active=True, entry=make_entry(95.0)),
                # Disabled with the most room.
                make_account(2, entry=make_entry(5.0, 1.0), disabled=True),
                dataclasses.replace(
                    make_account(3, entry=make_entry(20.0)),
                    login_expires_at=time.time() - 60,
                ),
                dataclasses.replace(
                    make_account(4, entry=make_entry(30.0)),
                    login_expires_at=time.time() - 60,
                ),
                make_account(5, entry=make_entry(40.0)),
                make_account(6, entry=make_entry(60.0)),
                # Also quarantined and past its login's end: one heading.
                dataclasses.replace(
                    make_account(
                        7, entry=make_entry(None, None, spend=_spend(95.0)),
                        disabled=True,
                    ),
                    login_expires_at=time.time() - 60,
                ),
            ],
            width=80,
        )

        assert lines == [
            "Next best",
            "   5  user5@example.com  5h  40% used",
            "   6  user6@example.com  5h  60% used",
            "  disabled:",
            "   2  user2@example.com  5h   5% used",
            "   7  user7@example.com  $$  95%  re-login needed",
            "  login ended:",
            "   4  user4@example.com  5h  30% used  re-login needed",
            "  quarantined:",
            "   3  user3@example.com  5h  20% used  re-login needed",
        ]

    async def test_candidates_leave_full_model_windows_out_with_dynamic(
        self, tmp_path, fake_engine
    ):
        """The watched model is spent everywhere: the rows show the windows
        the engine decides on."""
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"strategy": "dynamic", "model": "Fable"},
        }))
        spent = [("Fable", 100.0)]
        app = make_app(FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(99.0, 20.0, scoped=spent)),
                make_account(2, entry=make_entry(40.0, 10.0, scoped=spent)),
            ],
            tmp_path,
        ))
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain

        assert plain.split("\n") == [
            "Next best", "   2  user2@example.com  5h  40% used",
        ]

    async def test_candidates_count_a_model_window_over_its_line_and_not_spent(
        self, tmp_path, fake_engine
    ):
        """The account in use is spent on the model: a peer over its line that
        still has it keeps the model counted, and is listed first."""
        lines = await self._panel(
            tmp_path, "dynamic",
            [
                make_account(1, active=True, entry=make_entry(
                    50.0, 50.0, scoped=[("Fable", 99.0)])),
                make_account(2, entry=make_entry(
                    5.0, 5.0, scoped=[("Fable", 99.0)])),
                make_account(3, entry=make_entry(
                    40.0, 10.0, scoped=[("Fable", 96.0)])),
            ],
            model="Fable", weeklyThreshold=95.0,
        )

        assert [line.split()[0] for line in lines[1:]] == ["3", "2"]

    @pytest.mark.parametrize(("own", "active", "peers", "order"), [
        # Staying: "1" resets first and is spent on the model, so the engine
        # does not move to it, and it would follow last.
        (2, (10.0, 96.0), {1: (99.0, 1), 3: (96.0, 6)}, ["active", "3", "1"]),
        # Leaving by the 5h, the same way round.
        (1, (92.0, 50.0), {2: (99.0, 1), 3: (96.0, 6)}, ["3", "2"]),
        (1, (100.0, 50.0), {2: (99.0, 1), 3: (96.0, 6)}, ["3", "2"]),
    ])
    async def test_candidates_put_a_peer_spent_on_a_dropped_model_last(
        self, tmp_path, fake_engine, own, active, peers, order
    ):
        def entry(pct5: float, fable: float, days: float) -> UsageEntry:
            made = make_entry(pct5, 10.0, scoped=[("Fable", fable)])
            made.last_good["seven_day"]["resets_at"] = _iso_in(days * 86400)
            return made

        lines = await self._panel(
            tmp_path, "dynamic",
            [
                make_account(num, active=True, entry=entry(*active, 4))
                if num == own else
                make_account(num, entry=entry(10.0, *peers[num]))
                for num in sorted((own, *peers))
            ],
            model="Fable", weeklyThreshold=95.0,
        )

        assert [line.split()[0] for line in lines[1:]] == order

    @pytest.mark.parametrize("strategy", ["best", "dynamic"])
    async def test_candidates_keep_a_capped_account_in_rotation(
        self, tmp_path, fake_engine, strategy
    ):
        """A weekly cap is no reason to leave the rotation: behind every
        reading and above the headings, under no heading of its own."""
        lines = await self._panel(
            tmp_path, strategy,
            [
                make_account(1, active=True, entry=make_entry(100.0, 20.0)),
                dataclasses.replace(
                    make_account(2, entry=make_entry(5.0, 60.0)),
                    policy=AccountPolicy(weekly_cap=50.0),
                ),
                make_account(3, entry=make_entry(5.0, 1.0), disabled=True),
                make_account(4, entry=make_entry(40.0, 30.0)),
            ],
        )

        assert lines == [
            "Next best",
            "   4  user4@example.com  5h  40% used",
            "   2  user2@example.com  7d  60% used (cap 50%)",
            "  disabled:",
            "   3  user3@example.com  5h   5% used",
        ]

    @pytest.mark.parametrize(
        ("active", "heading"),
        [
            ({"entry": make_entry(95.0)}, "no candidate qualifies"),
            (
                {"entry": dataclasses.replace(
                    make_entry(70.0, age_s=3600), last_error="http-429",
                    consecutive_failures=1, trust_extended=True,
                )},
                "no candidate qualifies on the last readings",
            ),
            ({"active": False}, "no managed active account: nothing judged"),
            (
                {"kind": "api_key"},
                "active account is an API key with no quota to watch: "
                "nothing judged",
            ),
        ],
    )
    async def test_candidates_say_why_nobody_ranks(
        self, tmp_path, fake_engine, active, heading
    ):
        lines = await self._panel(
            tmp_path, "best",
            [
                make_account(1, **{"active": True, **active}),
                make_account(2, entry=make_entry(100.0, age_s=250)),
            ],
        )

        assert lines[1] == f"  {heading}"

    async def test_candidates_say_an_api_key_stays(self, tmp_path, fake_engine):
        lines = await self._panel(
            tmp_path, "best",
            [
                make_account(
                    1, active=True, kind="api_key",
                    entry=make_entry(sentinel=USAGE_API_KEY),
                ),
                make_account(2, entry=make_entry(95.0)),
            ],
            includeApiKeyAccounts=True,
        )

        assert lines[1] == (
            "  staying on the API key until an account is below its switch lines"
        )

    async def test_candidates_rank_a_counted_spend_among_the_others(
        self, tmp_path, fake_engine
    ):
        billed = make_entry(None, None, spend=_spend(95.0))
        billed = dataclasses.replace(
            billed, last_good=oauth.with_spend_window(billed.last_good, time.time())
        )
        fake = FakeSwitcher(
            [
                make_account(1, active=True),
                make_account(2, entry=make_entry(97.0, 10.0)),
                make_account(3, entry=billed),
                make_account(4, entry=make_entry(42.0, 10.0)),
            ],
            tmp_path,
        )
        app = make_app(fake)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            rows = plain.splitlines()[2:]  # after the title and the heading
            assert [row.split()[1:] for row in rows] == [
                ["user4@example.com", "5h", "42%", "used"],
                ["user3@example.com", "$$", "95%", "used"],
                ["user2@example.com", "5h", "97%", "used"],
            ]


    @pytest.mark.parametrize("rows", ["short", "full"])
    async def test_candidates_show_a_counted_spend_once(
        self, tmp_path, fake_engine, rows
    ):
        """``$$`` once a row, with its percent, and in the full rows the reset
        of the window the engine ranks by."""
        def billed(number: int, pct: float, ahead_s: float | None) -> object:
            spend = _spend(pct)
            del spend["resets_at"]
            if ahead_s is not None:
                spend["resets_at"] = _iso_in(ahead_s)
            entry = make_entry(None, None, spend=spend)
            counted = oauth.with_spend_window(entry.last_good, time.time())
            return make_account(
                number, entry=dataclasses.replace(entry, last_good=counted)
            )

        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"includeUsageBilledAccounts": True},
            "ui": {"rows": rows},
        }))
        dashboard, best = await _both_lists(
            tmp_path,
            [
                make_account(1, active=True, entry=make_entry(95.0)),
                billed(2, 95.0, None),  # resets with the month
                billed(3, 100.0, 86400 * 9),
                billed(4, 95.0, -60),
            ],
            (160, 50),
        )

        by_number = {line.split()[0]: line for line in best if "@" in line}
        assert sorted(by_number) == ["2", "3", "4"]
        for line in by_number.values():
            assert line.count("$$") == 1 and "spend(" not in line, line
        assert "$$ ?" in by_number["4"] and "95%" not in by_number["4"]
        assert "100%" in by_number["3"]
        assert "spend limit reached" in by_number["3"] or rows == "short"
        words = by_number["2"].split()
        assert words[words.index("$$") + 1] == "95%"
        if rows == "full":
            assert "resets" in by_number["2"]
            (listed,) = [line for line in dashboard if line.split()[0] == "2"]
            assert listed.count("$$") == 1 and "resets" in listed

    @pytest.mark.parametrize(
        "rows, columns, form",
        [("short", 100, "short"), ("full", 160, "full"), ("full", 44, "short")],
    )
    async def test_candidates_show_an_ended_spend_too_old_to_rank_by(
        self, tmp_path, fake_engine, rows, columns, form
    ):
        spend = {**_spend(95.0), "resets_at": _iso_in(-60)}
        entry = make_entry(None, None, spend=spend, age_s=400.0)
        ended = dataclasses.replace(
            entry,
            last_good=oauth.with_spend_window(entry.last_good, entry.fetched_at),
            trust_extended=False,
        )
        _rows_settings(tmp_path, rows, includeUsageBilledAccounts=True)

        _dashboard, best = await _both_lists(
            tmp_path,
            [
                make_account(1, active=True),
                make_account(2, entry=ended),
                make_account(3, entry=make_entry(42.0, 10.0)),
            ],
            (columns, 40),
        )

        (line,) = [line for line in best if line.split()[:1] == ["2"]]
        assert "$$ ?" in line and "95%" not in line, line
        assert ("used" in "\n".join(best)) == (form == "short"), best


class _ContendedFakeEngine:
    """An engine that always starts demoted, as one does while another holds
    the LIVE lock; setting ``promote`` makes it take over from its worker."""

    instances: list["_ContendedFakeEngine"] = []
    held_out_active = None

    def __init__(self, switcher, settings, on_event, *, dry_run=False, **kwargs):
        self.settings = settings
        self.on_event = on_event
        self.dry_run = True
        self.demoted_from_live = not dry_run
        self.promote = threading.Event()
        # set once the UI has handled the promotion's event
        self.promoted = threading.Event()
        self._stop = threading.Event()
        _ContendedFakeEngine.instances.append(self)

    def run_loop(self) -> int:
        while not self._stop.is_set():
            if self.promote.wait(0.05):
                self.promote.clear()
                self.dry_run = self.demoted_from_live = False
                self.on_event(ConfigWarningEvent(message="now LIVE"))
                self.promoted.set()
        return 0

    def stop(self, reason: str = "stopped") -> None:
        self._stop.set()


@pytest.fixture
def contended_fake_engine(monkeypatch):
    _ContendedFakeEngine.instances = []
    monkeypatch.setattr(
        "claude_swap.tui.autoview.AutoSwitchEngine", _ContendedFakeEngine
    )
    return _ContendedFakeEngine


class TestEventText:
    def test_switch_event_styling_and_content(self):
        event = SwitchEvent(
            trigger="proactive",
            from_ref={"number": 1, "email": "a@x.com"},
            to_ref={"number": 2, "email": "b@x.com"},
        )
        from claude_swap.tui.autoview import event_text

        assert event.human() in event_text(event).plain

    def test_event_text_uses_light_accent_for_switch(self):
        from claude_swap.tui.autoview import event_text
        from claude_swap.tui.theme import ACCENT_LIGHT, CSWAP_LIGHT, Palette

        event = SwitchEvent(
            trigger="proactive",
            from_ref={"number": 1, "email": "a@x.com"},
            to_ref={"number": 2, "email": "b@x.com"},
        )
        text = event_text(event, palette=Palette.from_theme(CSWAP_LIGHT))
        assert any(ACCENT_LIGHT in str(s.style) for s in text.spans)


# ---------------------------------------------------------------------------
# accounts_snapshot on the real switcher
# ---------------------------------------------------------------------------


class TestAccountsSnapshot:
    def test_one_pass_snapshot(self, temp_home, mock_claude_config):
        switcher = ClaudeAccountSwitcher()
        switcher._setup_directories()
        switcher._init_sequence_file()
        data = switcher._get_sequence_data()
        data["sequence"] = [1, 2]
        data["accounts"] = {
            "1": {"email": "test@example.com", "uuid": "test-uuid-1234"},
            "2": {"email": "other@example.com", "uuid": "uuid-2"},
        }
        switcher._write_json(switcher.sequence_file, data)

        snap = switcher.accounts_snapshot(fetch=set())  # store-only: no network
        assert snap.active_number == "1"
        assert [acc.number for acc in snap.accounts] == ["1", "2"]
        active = snap.accounts[0]
        assert active.is_active and active.email == "test@example.com"
        assert all(acc.kind == "oauth" for acc in snap.accounts)
        # No stored credential backups: nothing is switchable, and usage is
        # sentinel'd rather than fetched.
        assert all(not acc.switchable for acc in snap.accounts)
        assert all(acc.usage.sentinel is not None for acc in snap.accounts)
        assert isinstance(snap.taken_at, float)


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


class TestBareInvocation:
    def test_bare_tty_launches_tui(self, monkeypatch, temp_home):
        import claude_swap.cli as cli
        import claude_swap.tui as tui

        launched = {}

        def fake_run(switcher, start="dashboard", mouse=True):
            launched["switcher"] = switcher
            launched["start"] = start
            launched["mouse"] = mouse
            return 0

        monkeypatch.setattr(sys, "argv", ["cswap"])
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(tui, "run", fake_run)
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 0
        assert "switcher" in launched
        assert launched["start"] == "dashboard"
        assert launched["mouse"] is True

    def test_bare_non_tty_keeps_usage_error(self, monkeypatch, temp_home):
        import claude_swap.cli as cli

        monkeypatch.setattr(sys, "argv", ["cswap"])
        monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 2  # argparse usage error

    def test_cswap_watch_opens_tui_on_watch_page(self, monkeypatch, temp_home):
        import claude_swap.cli as cli
        import claude_swap.tui as tui

        launched = {}

        def fake_run(switcher, start="dashboard", mouse=True):
            launched["start"] = start
            launched["mouse"] = mouse
            return 0

        monkeypatch.setattr(sys, "argv", ["cswap", "watch"])
        monkeypatch.setattr(tui, "run", fake_run)
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 0
        assert launched["start"] == "watch"
        assert launched["mouse"] is True


class TestNoMouse:
    @pytest.mark.parametrize("command", ["tui", "watch"])
    def test_flag_starts_the_dashboard_without_mouse(
        self, command, monkeypatch, temp_home
    ):
        import claude_swap.cli as cli
        from claude_swap.tui.app import CswapApp

        ran = []
        monkeypatch.setattr(CswapApp, "run", lambda self, **kwargs: ran.append(kwargs))
        for argv in (["cswap", command], ["cswap", command, "--no-mouse"]):
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(SystemExit) as excinfo:
                cli.main()
            assert excinfo.value.code == 0
        assert ran == [{"mouse": True}, {"mouse": False}]

    def test_flag_is_rejected_for_other_commands(self, monkeypatch, temp_home, capsys):
        import claude_swap.cli as cli

        monkeypatch.setattr(sys, "argv", ["cswap", "list", "--no-mouse"])
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 2
        assert "--no-mouse can only be used with 'tui' or 'watch'" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Theme wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestThemeWiring:
    async def test_mount_selects_light_theme_from_settings(self, tmp_path):
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"theme": "light"}}))
        fake = FakeSwitcher([make_account("1", active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test() as pilot:
            await settle(pilot)
            assert app.theme == "cswap-light"

    async def test_auto_setting_uses_detected_light(self, tmp_path):
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"theme": "auto"}}))
        fake = FakeSwitcher([make_account("1", active=True)], tmp_path)
        from claude_swap.tui.app import CswapApp
        app = CswapApp(fake, detected="light")
        async with app.run_test() as pilot:
            await settle(pilot)
            assert app.theme == "cswap-light"

    async def test_auto_setting_no_detection_falls_back_to_dark(self, tmp_path):
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"theme": "auto"}}))
        fake = FakeSwitcher([make_account("1", active=True)], tmp_path)
        from claude_swap.tui.app import CswapApp
        app = CswapApp(fake, detected=None)
        async with app.run_test() as pilot:
            await settle(pilot)
            assert app.theme == "cswap-dark"

    async def test_toggle_cycles_dark_light_auto(self, tmp_path):
        (tmp_path / "settings.json").write_text(json.dumps({"ui": {"theme": "dark"}}))
        fake = FakeSwitcher([make_account("1", active=True)], tmp_path)
        from claude_swap.tui.app import CswapApp
        app = CswapApp(fake, detected="light")
        async with app.run_test() as pilot:
            await settle(pilot)
            assert app.theme == "cswap-dark"          # setting dark
            app.action_toggle_theme(); await pilot.pause()
            assert app.theme == "cswap-light"          # → light
            app.action_toggle_theme(); await pilot.pause()
            assert app.theme == "cswap-light"          # → auto, detected=light
            assert json.loads((tmp_path / "settings.json").read_text())["ui"]["theme"] == "auto"
            app.action_toggle_theme(); await pilot.pause()
            assert app.theme == "cswap-dark"           # → back to dark

    async def test_theme_menu_marks_current_and_applies(self, tmp_path):
        from textual.widgets import ListView, Static

        from claude_swap.tui.widgets import MenuItem

        fake = FakeSwitcher([make_account("1", active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            assert app._theme_name == "auto"  # default
            await menu_select(pilot, "theme-menu")
            menu = app.screen.query_one("#menu", ListView)
            labels = [it.query_one(Static).render().plain for it in menu.query(MenuItem)]
            assert any("dark" in lbl for lbl in labels)
            assert any("light" in lbl for lbl in labels)
            current = next(lbl for lbl in labels if "auto" in lbl)
            assert "●" in current  # the current theme is marked
            await menu_select(pilot, "theme:light")
            assert app._theme_name == "light"
            assert app.theme == "cswap-light"


class TestWeeklyTick:
    def test_the_weekly_rows_tick_at_the_weekly_line(self):
        from claude_swap.tui.widgets import account_card_text
        from claude_swap.usage_bars import BAR_TICK

        acc = make_account(
            1, active=True, entry=make_entry(50.0, 50.0, scoped=[("Fable", 50.0)])
        )

        def ticks(**lines):
            plain = account_card_text(acc, 100, **lines).plain
            rows = {
                ln.split()[0]: ln
                for ln in plain.splitlines()
                if ln.strip().startswith(("5h", "7d", "Fable"))
            }
            return {label: ln.index(BAR_TICK) for label, ln in rows.items()}

        with_weekly = ticks(threshold=85.0, weekly_threshold=97.0)
        assert with_weekly["7d"] > with_weekly["5h"]
        assert with_weekly["Fable"] == with_weekly["7d"]
        without = ticks(threshold=85.0)
        assert without["5h"] == without["7d"] == without["Fable"] == with_weekly["5h"]

    def test_a_counted_spend_ticks_at_the_weekly_line(self):
        from claude_swap.tui.widgets import account_card_text
        from claude_swap.usage_bars import BAR_TICK

        plain_entry = make_entry(None, None, spend=_spend(50.0))
        counted = oauth.with_spend_window(plain_entry.last_good, time.time())

        def tick(last_good, **lines):
            acc = make_account(
                1, active=True, entry=dataclasses.replace(plain_entry, last_good=last_good)
            )
            card = account_card_text(acc, 100, **lines).plain
            (row,) = [ln for ln in card.splitlines() if ln.strip().startswith("$$")]
            return row.index(BAR_TICK)

        at_threshold = tick(plain_entry.last_good, threshold=85.0)
        assert tick(plain_entry.last_good, threshold=85.0, weekly_threshold=97.0) == (
            at_threshold
        )
        assert tick(counted, threshold=85.0) == at_threshold
        assert tick(counted, threshold=85.0, weekly_threshold=97.0) > at_threshold


@pytest.mark.asyncio
@pytest.mark.parametrize("past", [False, True])
@pytest.mark.parametrize("counted", [True, False])
async def test_card_and_short_rows_date_a_counted_spend_by_its_window(
    tmp_path, fake_engine, counted, past
):
    """A counted spend without a reset of its own ends with the month, and one
    past its reset has no figure. An uncounted one reads as it is."""
    def billed(number: int, pct: float, **account) -> object:
        spend = _spend(pct)
        del spend["resets_at"]
        if past:
            spend["resets_at"] = _iso_in(-3600)
        entry = make_entry(None, None, spend=spend)
        if counted:
            entry = dataclasses.replace(
                entry,
                last_good=oauth.with_spend_window(entry.last_good, time.time()),
            )
        return make_account(number, entry=entry, **account)

    app = make_app(
        FakeSwitcher([billed(1, 95.0, active=True), billed(2, 100.0)], tmp_path)
    )
    async with app.run_test(size=(140, 40)) as pilot:
        await settle(pilot)
        from claude_swap.tui.widgets import AccountsPanel

        panel = app.screen.query_one(AccountsPanel).render().plain
        (card,) = [ln for ln in panel.splitlines() if ln.strip().startswith("$$")]
        (mini,) = _panel_rows(app)

    if counted and past:
        assert "usage unknown" in card and "reset 1h" in card and " ago" in card
        assert "95%" not in card and "$95.00" not in card
        assert mini.rstrip().endswith("$$ ?")
    elif counted:
        assert "95%  resets " in card and card.rstrip().endswith("$95.00 / $100.00")
        assert "$$ 100% (resets " in mini
    else:
        reset = "resets now  " if past else ""
        assert f"95%  {reset}$95.00 / $100.00" in card
        assert mini.rstrip().endswith("$$ 100%")


@pytest.mark.asyncio
@pytest.mark.parametrize("live", ["1", "3"])  # the card form, the mini form
async def test_only_the_pinned_organization_is_marked(temp_home, monkeypatch, live):
    from claude_swap.tui.widgets import AccountsPanel
    from tests.test_pin import package

    rows = {"1": ("same@example.com", "org-a"),
            "2": ("same@example.com", "org-b"),
            "3": ("other@example.com", "")}
    accounts = {
        num: {"email": email, "organizationUuid": org, "organizationName": org}
        for num, (email, org) in rows.items()
    }
    package(monkeypatch, remembered_pin_identity=lambda certdir: {
        "emailAddress": "same@example.com", "organizationUuid": "org-a",
    })
    switcher = ClaudeAccountSwitcher()
    switcher._setup_directories()
    (switcher.backup_dir / "pin-proxy").mkdir()
    (switcher.backup_dir / "pin-proxy" / "pin-identity.json").write_text("{}")
    switcher._write_json(switcher.sequence_file, {
        "activeAccountNumber": int(live), "sequence": [1, 2, 3],
        "accounts": accounts,
    })
    switcher._write_json(switcher._get_claude_config_path(), {"oauthAccount": {
        "emailAddress": rows[live][0], "organizationUuid": rows[live][1],
    }})
    monkeypatch.setattr(
        switcher, "_collect_usage_entries",
        lambda info, **_: {str(row[0]): make_entry() for row in info},
    )
    monkeypatch.setattr(switcher, "_plans_for_pass", lambda *_: {})

    app = make_app(switcher)
    async with app.run_test(size=(100, 32)) as pilot:
        await settle(pilot)
        panel = app.screen.query_one(AccountsPanel).render().plain

    marked = [line for line in panel.splitlines() if "○ cloud" in line]
    assert len(marked) == 1 and "[org-a]" in marked[0], panel


# ---------------------------------------------------------------------------
# The full account rows (`ui.rows`), and the one order of the account lists
# ---------------------------------------------------------------------------

_SIZES = (24, 22, 35, 18, 27, 16, 31, 20, 29, 25)
#: number -> (7d pct, Fable pct or None, seconds to the weekly reset)
_LEVELS = {
    1: (91, 4, 6 * 3600 + 22 * 60 + 40),
    2: (75, 2, 6 * 86400 + 5400),
    3: (97, 22, 4 * 86400 + 19 * 3600 + 1800),
    4: (96, 13, 4 * 86400 + 5 * 3600 + 1800),
    5: (99, 0, 3 * 86400 + 17 * 3600 + 1800),
    6: (96, 2, 86400 + 15 * 3600 + 1800),
    7: (99, 2, 3 * 86400 + 16 * 3600 + 1800),
    8: (80, 5, 3 * 86400 + 2 * 3600 + 1800),
    9: (0, 0, 6 * 86400 + 7 * 3600 + 1800),
    10: (0, None, 4 * 86400 + 20 * 3600 + 1800),
}


def _address(number: int) -> str:
    stem = f"acct{number}." + "abcdefghijklmnopqrstuvwxyz" * 2
    return stem[: _SIZES[number - 1] - 7] + "@ex.com"


def _week(
    week: float, fable: float | None = None, after_s: float = 3 * 86400 + 1800,
    **fields,
) -> UsageEntry:
    """A reading of the weekly windows alone, ``after_s`` before their reset."""
    last_good: dict = {"seven_day": {"pct": week, "resets_at": _iso_in(after_s)}}
    if fable is not None:
        last_good["scoped"] = [
            {"name": "Fable", "pct": fable, "resets_at": _iso_in(after_s)}
        ]
    return UsageEntry(
        last_good=last_good, fetched_at=time.time() - 5, age_s=5.0, **fields
    )


def _planned(acc: AccountSnapshot, name: str) -> AccountSnapshot:
    plan = {"plan": {"planDisplayName": name}, "fetchedAt": time.time()}
    return dataclasses.replace(acc, subscription_plan=plan)


def _ten_accounts() -> list[AccountSnapshot]:
    """Ten accounts with addresses of 16 to 35 characters: the active one, a
    pinned and two capped ones, a disabled one with a login about to end."""
    accounts = []
    for number, (week, fable, after_s) in _LEVELS.items():
        acc = make_account(
            number, email=_address(number), active=number == 2,
            disabled=number == 10, entry=_week(week, fable, after_s),
        )
        accounts.append(_planned(acc, "Enterprise" if number == 10 else "Ultra"))
    cap = lambda acc, pct: dataclasses.replace(
        acc, policy=AccountPolicy(weekly_cap=pct)
    )
    accounts[0] = dataclasses.replace(cap(accounts[0], 90.0), cloud_pinned=True)
    accounts[7] = cap(accounts[7], 80.0)
    accounts[9] = dataclasses.replace(
        accounts[9], login_expires_at=time.time() + 2 * 86400 + 14 * 3600 + 1800
    )
    return accounts


def _rows_settings(tmp_path, rows="full", strategy="dynamic", **autoswitch) -> None:
    if strategy == "dynamic":
        # The fleets here sit at a 99% line with 2 points of landing room.
        autoswitch = {"threshold": 99, "hysteresisPct": 2, **autoswitch}
    (tmp_path / "settings.json").write_text(json.dumps({
        "schemaVersion": 1,
        "autoswitch": {"strategy": strategy, "model": "Fable", **autoswitch},
        "ui": {"rows": rows},
    }))


def _panel_rows(app) -> list[str]:
    """The dashboard's one-line rows, without the active account's card."""
    from claude_swap.tui.widgets import AccountsPanel

    text = app.screen.query_one(AccountsPanel).render().plain
    return [
        line for line in text.splitlines()
        if re.match(r" ?\d+  \S", line) and "● active" not in line
    ]


def _best_lines(app) -> list[str]:
    """The "Next best" block of the open auto view, heading first."""
    from textual.widgets import Static

    return app.screen.query_one("#candidates", Static).render().plain.split("\n")


async def _both_lists(tmp_path, accounts, size) -> tuple[list[str], list[str]]:
    app = make_app(FakeSwitcher(accounts, tmp_path))
    async with app.run_test(size=size) as pilot:
        await settle(pilot)
        dashboard = _panel_rows(app)
        await pilot.press("g")
        await settle(pilot)
        return dashboard, _best_lines(app)


def _cut_to(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


@pytest.mark.asyncio
class TestFullRows:
    @pytest.mark.parametrize(
        "columns, dash_name, best_name, login",
        [(119, 23, 29, "2d"), (162, 35, 35, "2d 14h")],
    )
    async def test_account_lists_line_up(
        self, tmp_path, fake_engine, columns, dash_name, best_name, login
    ):
        _rows_settings(tmp_path)
        accounts = _ten_accounts()
        accounts[8] = dataclasses.replace(  # below its cap
            accounts[8], policy=AccountPolicy(weekly_cap=90.0)
        )

        dashboard, best = await _both_lists(tmp_path, accounts, (columns, 50))

        def mine(number, figures, marks, note=""):
            name = _cut_to(_address(number), dash_name)
            row = f"{number:>2}  {name:<{dash_name}}  {figures:<35}  {marks:<30}"
            return (row + note).rstrip()

        assert dashboard == [
            mine(6, "7d(⟳1d15h): 96%  Fable(⟳1d15h):  2%", "(ahead) · Ultra"),
            mine(4, "7d(⟳4d05h): 96%  Fable(⟳4d05h): 13%", "(ahead) · Ultra"),
            mine(3, "7d(⟳4d19h): 97%  Fable(⟳4d19h): 22%", "(ahead) · Ultra"),
            mine(9, "7d(⟳6d07h):  0%  Fable(⟳6d07h):  0%", "cap 90% · Ultra"),
            mine(1, "7d(⟳6h22m): 91%  Fable(⟳6h22m):  4%",
                 "cap 90% CAPPED ○ cloud · Ultra"),
            mine(8, "7d(⟳3d02h): 80%  Fable(⟳3d02h):  5%",
                 "cap 80% CAPPED (ahead) · Ultra"),
            mine(7, "7d(⟳3d16h): 99%  Fable(⟳3d16h):  2%", "(ahead) · Ultra"),
            mine(5, "7d(⟳3d17h): 99%  Fable(⟳3d17h):  0%", "(ahead) · Ultra"),
            mine(10, "7d(⟳4d20h):  0%", "(disabled) · Enterprise",
                 f" · re-login in {login}"),
        ]

        def theirs(number, figures, note="", end=""):
            name = _cut_to(_address(number), best_name)
            row = f"  {number:>2}  {name:<{best_name}}  {figures:<34}  {note:<26}"
            return (row + end).rstrip()

        assert best == [
            "Next best (soonest 7d reset)",
            theirs(6, "7d(⟳1d15h):96% · Fable(⟳1d15h): 2%"),
            theirs(4, "7d(⟳4d05h):96% · Fable(⟳4d05h):13%"),
            theirs(3, "7d(⟳4d19h):97% · Fable(⟳4d19h):22%"),
            theirs(9, "7d(⟳6d07h): 0% · Fable(⟳6d07h): 0%", "cap: 90%"),
            theirs(1, "7d(⟳6h22m):91% · Fable(⟳6h22m): 4%",
                   "cap: 90% reached · ○ cloud"),
            theirs(8, "7d(⟳3d02h):80% · Fable(⟳3d02h): 5%", "cap: 80% reached"),
            theirs(7, "7d(⟳3d16h):99% · Fable(⟳3d16h): 2%"),
            theirs(5, "7d(⟳3d17h):99% · Fable(⟳3d17h): 0%"),
            theirs(10, "7d(⟳4d20h): 0%", "auto-swap off", f"  re-login in {login}"),
        ]
        for rows in (dashboard, best[1:]):
            for part in ("acct", "7d(", "Fable("):
                assert len({r.index(part) for r in rows if part in r}) == 1, part
            assert len({r.index("re-login") for r in rows if "re-login" in r}) == 1

    async def test_a_cap_unreached_or_beside_a_note_moves_no_other_row(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path)
        plain = [  # no mark in the whole list, and one login note
            dataclasses.replace(
                acc, policy=AccountPolicy(), cloud_pinned=False, disabled=False
            )
            for acc in _ten_accounts()
        ]
        plain[3] = dataclasses.replace(
            plain[3], usage=make_entry(None, None, spend=_spend(95.0))
        )
        capped = list(plain)
        capped[8] = dataclasses.replace(
            plain[8], policy=AccountPolicy(weekly_cap=90.0)
        )

        _dashboard, before = await _both_lists(tmp_path, plain, (119, 50))
        _dashboard, after = await _both_lists(tmp_path, capped, (119, 50))

        assert any("re-login in 2d" in row for row in before), before
        assert any("$$ 95%" in row for row in before), before
        changed = [(old, new) for old, new in zip(before, after) if old != new]
        assert len(before) == len(after) and len(changed) == 1, after
        (old, new), = changed
        assert new.split()[0] == "9" and new.startswith(old), after
        assert new[len(old):].strip() == "cap: 90%", after

        due = list(capped)  # with a login note of its own, its cap note counts
        due[8] = dataclasses.replace(
            capped[8], login_expires_at=plain[9].login_expires_at
        )
        _dashboard, best = await _both_lists(tmp_path, due, (119, 50))
        starts = [row.index("re-login") for row in best if "re-login" in row]
        assert len(starts) == 2 and len(set(starts)) == 1, best

        reached = dataclasses.replace(
            plain[7], policy=AccountPolicy(weekly_cap=80.0)
        )
        off = list(plain)
        # No spend-alone row: its wider figures leave the capped row no room.
        off[3] = _ten_accounts()[3]
        off[7] = dataclasses.replace(plain[7], disabled=True)
        capped_off = list(off)
        capped_off[7] = dataclasses.replace(reached, disabled=True)
        _dashboard, before = await _both_lists(tmp_path, off, (119, 50))
        _dashboard, after = await _both_lists(tmp_path, capped_off, (119, 50))

        changed = [(old, new) for old, new in zip(before, after) if old != new]
        assert len(before) == len(after) and len(changed) == 1, after
        (old, new), = changed
        assert new == old.replace(
            "auto-swap off", "cap: 80% reached · auto-swap off"
        ), after

        rows = _full_candidates(
            [reached, capped[8]], [], {}, AutoSwitchSettings(), (), time.time(),
            119, Palette.DARK,
        )[0]
        assert [  # the last span over the words is the colour drawn
            [s.style for s in row.spans if row.plain[s.start:s.end] == words][-1]
            for row, words in zip(rows, ("cap: 80% reached", "cap: 90%"))
        ] == [Palette.DARK.sev_warn, Palette.DARK.muted]

    async def test_dashboard_rows_drop_the_login_note_to_stay_full(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path)
        accounts = _ten_accounts()
        # One address twice, so that both draw their org tag.
        accounts[3] = dataclasses.replace(
            accounts[3], email=accounts[5].email, org_name="Acme"
        )
        accounts[8] = dataclasses.replace(
            accounts[8], policy=AccountPolicy(weekly_cap=80.0)
        )
        spend = {"used": 512.30, "limit": 512.0, "pct": 100.0, "currency": "USD"}
        accounts[9] = dataclasses.replace(
            accounts[9], usage=make_entry(None, None, spend=spend)
        )
        app = make_app(FakeSwitcher(accounts, tmp_path))

        async with app.run_test(size=(119, 50)) as pilot:
            await settle(pilot)
            dashboard = _panel_rows(app)

        def mine(number, figures, marks, tag="", address=None):
            name = _cut_to(_address(address or number), 28)
            return f"{number:>2}  {name:<28}  {tag:<10}  {figures:<35}  {marks}".rstrip()

        assert dashboard == [
            mine(6, "7d(⟳1d15h): 96%  Fable(⟳1d15h):  2%", "(ahead) · Ultra",
                 "[personal]"),
            mine(4, "7d(⟳4d05h): 96%  Fable(⟳4d05h): 13%", "(ahead) · Ultra",
                 "[Acme]", address=6),
            mine(3, "7d(⟳4d19h): 97%  Fable(⟳4d19h): 22%", "(ahead) · Ultra"),
            mine(9, "7d(⟳6d07h):  0%  Fable(⟳6d07h):  0%", "cap 80% · Ultra"),
            mine(1, "7d(⟳6h22m): 91%  Fable(⟳6h22m):  4%",
                 "cap 90% CAPPED ○ cloud · Ultra"),
            mine(8, "7d(⟳3d02h): 80%  Fable(⟳3d02h):  5%",
                 "cap 80% CAPPED (ahead) · Ultra"),
            mine(7, "7d(⟳3d16h): 99%  Fable(⟳3d16h):  2%", "(ahead) · Ultra"),
            mine(5, "7d(⟳3d17h): 99%  Fable(⟳3d17h):  0%", "(ahead) · Ultra"),
            mine(10, "$$ 100% · $512.30 / $512.00", "(disabled) · Enterprise"),
        ]

    @pytest.mark.parametrize(
        "strategy, note",
        [("dynamic", "Fable(⟳T):100%"), ("best", "limit 90% reached")],
    )
    async def test_a_row_the_engine_would_switch_to_is_not_said_to_be_at_its_line(
        self, tmp_path, fake_engine, strategy, note
    ):
        _rows_settings(
            tmp_path, strategy=strategy,
            **({"threshold": 98} if strategy == "dynamic" else {}),
        )
        accounts = [
            make_account(1, active=True, entry=_week(100, 1)),
            make_account(2, entry=_week(98, 1, 86400)),
            make_account(3, entry=_week(98, 1, 4 * 86400)),
            make_account(4, entry=_week(98, 100, 86400)),  # its model is full
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        rows = {row.split()[0]: _words(row) for row in best if "@" in row}
        assert list(rows) == ["2", "3", "4"], best
        assert rows["2"].endswith("Fable(⟳T): 1%"), best
        assert rows["3"].endswith("Fable(⟳T): 1%"), best
        assert rows["4"].endswith(note), best

    async def test_a_line_or_an_old_reading_does_not_hide_a_row_from_the_heading(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path, strategy="consume-first", weeklyThreshold=97)
        accounts = [
            make_account(1, active=True, entry=_week(50, 1, 2 * 86400)),
            make_account(2, entry=_week(5, 1, 86400)),
            make_account(3, entry=_week(10, 1, 6 * 86400, consecutive_failures=2)),
            make_account(4, entry=_week(50, 1, 3 * 86400)),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        rows = [row for row in best[1:] if "@" in row]
        assert [row.split()[0] for row in rows] == ["2", "3", "4"], best
        assert "usage out of date" in rows[1] and "limit 97%" in rows[2], best
        assert best[0] == "Next best (most headroom)", best

    async def test_a_reading_too_old_to_rank_by_does_not_change_the_heading(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path, strategy="priority-consume-first")
        old = dataclasses.replace(
            _week(20, 1, consecutive_failures=2),
            fetched_at=time.time() - STALE_OK_S - 60, age_s=STALE_OK_S + 60,
        )
        accounts = [
            make_account(1, active=True, entry=_week(95, 1)),
            dataclasses.replace(
                make_account(2, entry=_week(10, 1)),
                policy=AccountPolicy(priority=1),
            ),
            dataclasses.replace(
                make_account(3, entry=old), policy=AccountPolicy(priority=5)
            ),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        rows = [row for row in best[1:] if "@" in row]
        assert [row.split()[0] for row in rows] == ["2", "3"], best
        assert "usage out of date" in rows[1], best
        assert best[0] == "Next best (priority)", best

    async def test_too_narrow_for_full_rows_draws_the_short_ones(
        self, tmp_path, fake_engine
    ):
        accounts = _ten_accounts()
        drawn = {}
        for rows in ("short", "full"):
            _rows_settings(tmp_path, rows)
            drawn[rows] = await _both_lists(tmp_path, accounts, (80, 50))

        assert drawn["full"] == drawn["short"]
        dashboard, best = drawn["full"]
        assert len(dashboard) == 9 and "⟳" not in "".join(dashboard + best)
        assert all(len(line) <= 80 - 4 for line in best), best

    async def test_ctrl_s_changes_both_lists_and_is_saved(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path, "short")
        saved = lambda: json.loads((tmp_path / "settings.json").read_text())["ui"]
        accounts = _ten_accounts()
        app = make_app(FakeSwitcher(accounts, tmp_path))
        async with app.run_test(size=(140, 50)) as pilot:
            await settle(pilot)
            short = _panel_rows(app)
            assert "⟳" not in "".join(short)
            await pilot.press("ctrl+s")
            await settle(pilot)
            assert "7d(⟳1d15h): 96%" in _panel_rows(app)[0]
            assert saved() == {"rows": "full"}
            await pilot.press("g")
            await settle(pilot)
            assert "7d(⟳1d15h):96%" in _best_lines(app)[1]
            await pilot.press("ctrl+s")
            await settle(pilot)
            assert "⟳" not in "".join(_best_lines(app))
            assert saved() == {"rows": "short"}
            await pilot.press("escape")
            await settle(pilot)
            assert _panel_rows(app) == short
            await pilot.press("ctrl+s")
            await settle(pilot)

        again = make_app(FakeSwitcher(accounts, tmp_path))
        async with again.run_test(size=(140, 50)) as pilot:
            await settle(pilot)
            assert "7d(⟳1d15h): 96%" in _panel_rows(again)[0]

    async def test_a_row_form_that_cannot_be_saved_warns(
        self, tmp_path, monkeypatch
    ):
        def refuse(*_args):
            raise OSError("read-only")

        monkeypatch.setattr("claude_swap.tui.app.set_setting", refuse)
        app = make_app(FakeSwitcher(_ten_accounts(), tmp_path))
        async with app.run_test(size=(140, 50)) as pilot:
            await settle(pilot)
            await pilot.press("ctrl+s")
            await settle(pilot)
            assert "7d(⟳1d15h): 96%" in "".join(_panel_rows(app))
            assert any(
                "Could not save" in n.message and n.severity == "warning"
                for n in app._notifications
            )

    async def test_rows_without_figures_start_in_the_first_figure_column(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path)
        unknown = UsageEntry()
        accounts = [
            make_account(1, active=True, entry=_week(95, 1)),
            make_account(2, entry=_week(40, 3)),
            make_account(3, entry=UsageEntry(last_error=NO_PLAN_ERROR)),
            make_account(4, kind="api_key", entry=make_entry(sentinel=USAGE_API_KEY)),
            make_account(5, entry=unknown),
            make_account(6, entry=make_entry(None, None, spend=_spend(95.0))),
            make_account(7, disabled=True, entry=_week(10, 1)),
        ]

        dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        best = [row for row in best if "@" in row]
        for rows, plan_word in ((dashboard, "no plan"), (best, None)):
            by_number = {int(row.split()[0]): row for row in rows}
            column = by_number[2].index("7d(")
            firsts = {3: plan_word, 4: "API key", 5: "usage unknown", 6: "$$ 95%"}
            for number, word in firsts.items():
                if word:
                    assert by_number[number].index(word) == column, by_number[number]
        by_number = {int(row.split()[0]): row for row in best}
        assert by_number[3].index("no active plan") == by_number[7].index(
            "auto-swap off"
        )
        assert "$100.00" in by_number[6], by_number[6]

    async def test_a_long_note_is_cut_and_does_not_shorten_the_rows(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path)
        accounts = _ten_accounts()
        accounts[4] = dataclasses.replace(
            accounts[4], usage=make_entry(sentinel=USAGE_TOKEN_EXPIRED),
            disabled=True,  # a note of its own follows the long one
        )

        dashboard, best = await _both_lists(tmp_path, accounts, (119, 50))

        for rows, width in ((dashboard, 113), (best[1:], 115)):
            note = next(row for row in rows if row.split()[0] == "5")
            assert "token expired" in note and "…" in note, note
            assert all(len(row) <= width for row in rows), rows
            assert sum("7d(⟳" in row for row in rows) == 8, rows

    async def test_a_long_login_note_is_whole_on_the_dashboard(
        self, tmp_path, fake_engine
    ):
        """The note ends in the command that repairs the login."""
        _rows_settings(tmp_path)
        accounts = _ten_accounts()
        accounts[2] = dataclasses.replace(
            accounts[2], usage=make_entry(sentinel=USAGE_RELOGIN_REQUIRED)
        )

        dashboard, _best = await _both_lists(tmp_path, accounts, (119, 50))

        note = next(row for row in dashboard if row.split()[0] == "3")
        assert "re-login needed \u2014 refresh token dead; run: cswap login 3" in note
        assert all(cell_len(row) <= 113 for row in dashboard), dashboard
        assert sum("7d(⟳" in row for row in dashboard) == 8, dashboard

    @pytest.mark.parametrize(
        "strategy, note",
        [("dynamic", ""), ("best", "limit 90% reached")],
    )
    async def test_full_next_best_gives_each_row_one_note(
        self, tmp_path, fake_engine, strategy, note
    ):
        _rows_settings(tmp_path, strategy=strategy)
        (tmp_path / "autoswitch_state.json").write_text(
            json.dumps({"quarantine": {"5": {}}})
        )
        capped = dataclasses.replace(
            make_account(3, entry=_week(70, 1)),
            policy=AccountPolicy(weekly_cap=60.0),
        )
        ended = dataclasses.replace(
            make_account(6, entry=_week(20, 1)),
            login_expires_at=time.time() - 60,
        )
        own_line = dataclasses.replace(
            make_account(8, entry=_week(30, 1)),
            policy=AccountPolicy(threshold=75.0),
        )
        accounts = [
            make_account(1, active=True, entry=_week(99.5, 1)),
            make_account(2, entry=_week(99.5, 1)),
            capped,
            make_account(4, entry=_week(100, 1)),
            make_account(5, entry=_week(20, 1)),
            ended,
            make_account(7, entry=_week(20, 1, consecutive_failures=2)),
            own_line,
            dataclasses.replace(
                make_account(9, disabled=True, entry=_week(90, 1)),
                policy=AccountPolicy(weekly_cap=80.0),
            ),
            dataclasses.replace(
                make_account(10, entry=_week(20, 1)),
                policy=AccountPolicy(weekly_cap=82.5),
            ),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        notes = {
            int(row.split()[0]): " ".join(
                re.split(r"Fable\(⟳\w+\): *\d+%", row)[1].split()
            )
            for row in best[1:] if "@" in row
        }
        assert notes == {
            2: note,
            3: "cap: 60% reached",
            4: "7d limit reached",
            5: "quarantined",
            6: "login ended re-login needed",
            7: "usage out of date",
            8: "limit 75%",
            9: "cap: 80% reached · auto-swap off",
            10: "cap: 82.5%",
        }

    @pytest.mark.parametrize("width", [80, 120, 170])
    async def test_a_refused_row_keeps_the_figures_and_marks_in_columns(
        self, tmp_path, fake_engine, width
    ):
        _rows_settings(tmp_path)

        def refused(week: float) -> UsageEntry:
            entry = _week(week, 5)
            entry.last_good["rejected"] = {"resets_at": _iso_in(3600)}
            return entry

        accounts = [
            make_account(1, active=True, entry=_week(50, 1)),
            make_account(2, email="operations.team@example.org", entry=_week(20, 1)),
            make_account(3, email="kim@example.net.au", entry=refused(40)),
            make_account(4, email="a.long.account.name@example.com", entry=refused(100)),
            dataclasses.replace(make_account(5, entry=_week(30, 1)), disabled=True),
        ]

        dashboard, best = await _both_lists(tmp_path, accounts, (width, 50))

        for listed, mark in ((dashboard, "(disabled)"), (best, "auto-swap off")):
            rows = {row.split()[0]: row for row in listed if "7d(⟳" in row}
            assert sorted(rows) == ["2", "3", "4", "5"], listed
            assert all(cell_len(row) <= width for row in rows.values()), listed
            for figure in ("7d(⟳", "Fable(⟳"):
                assert len({row.index(figure) for row in rows.values()}) == 1, listed
            assert rows["3"].index("refused") == rows["5"].index(mark), listed
            # A full window says why by itself.
            assert not any(word in rows["4"] for word in ("refused", "rejected")), listed

    @pytest.mark.parametrize(
        "strategy, active, heading",
        [
            ("best", 95, "Next best (most headroom)"),
            ("best", 20, "Next best (most headroom)"),
            ("weekly-first", 95, "Next best (soonest 7d reset)"),
            ("consume-first", 20, "Next best (soonest 7d reset)"),
            ("priority-consume-first", 95, "Next best (priority)"),
            ("dynamic", 100, "Next best (soonest 7d reset)"),
        ],
    )
    async def test_the_full_heading_names_what_the_rows_are_sorted_by(
        self, tmp_path, fake_engine, strategy, active, heading
    ):
        _rows_settings(tmp_path, strategy=strategy)
        accounts = [
            make_account(1, active=True, entry=_week(active, 1, 5 * 86400)),
            make_account(2, entry=_week(10, 1, 4 * 86400)),
            make_account(3, entry=_week(40, 1, 86400)),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        assert best[0] == heading, best

    async def test_accounts_all_over_their_lines_are_headed_by_headroom(
        self, tmp_path, fake_engine
    ):
        _rows_settings(tmp_path, strategy="consume-first")
        accounts = [
            make_account(1, active=True, entry=_week(98, 1, 5 * 86400)),
            make_account(2, entry=_week(92, 1, 4 * 86400)),
            make_account(3, entry=_week(95, 1, 86400)),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        assert best[0] == "Next best (most headroom)", best
        assert [row.split()[0] for row in best[1:]] == ["2", "3"], best

    @pytest.mark.parametrize("line", [95, 99])
    @pytest.mark.parametrize(
        "active",
        [_week(67, 1), _week(100, 1, 7 * 86400)],  # spent: its week resets last
        ids=["active-with-room", "active-spent"],
    )
    async def test_accounts_that_cannot_serve_stand_by_who_is_back_first(
        self, tmp_path, fake_engine, line, active
    ):
        _rows_settings(tmp_path, threshold=line)
        # Days until each week resets. 1, 8 and 9 are held by their own caps,
        # the others are spent.
        days = {1: 6, 2: 4, 3: 3, 4: 2.5, 5: 2, 7: 1.5, 8: 1, 9: 5}
        accounts = [make_account(6, active=True, entry=active)]
        for number, ahead in days.items():
            held = number in (1, 8, 9)
            acc = make_account(
                number, entry=_week(91 if held else 100, 1, ahead * 86400)
            )
            if held:
                acc = dataclasses.replace(acc, policy=AccountPolicy(weekly_cap=90.0))
            accounts.append(acc)

        dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        order = ["8", "7", "5", "4", "3", "2", "9", "1"]
        assert [row.split()[0] for row in best if "@" in row] == order, best
        assert [row.split()[0] for row in dashboard] == order, dashboard
        assert best[0] == "Next best (soonest 7d reset)", best

    @pytest.mark.parametrize(
        ("strategy", "active"),
        [
            ("dynamic", 64),
            # Spent: the engine names "4" to wait on.
            ("priority-consume-first", 100),
        ],
    )
    async def test_room_over_its_line_stands_ahead_of_every_spent_account(
        self, tmp_path, fake_engine, strategy, active
    ):
        _rows_settings(tmp_path, strategy=strategy, threshold=95)
        undated = _week(100)
        del undated.last_good["seven_day"]["resets_at"]
        accounts = [
            make_account(1, active=True, entry=_week(active, 1)),
            make_account(2, entry=undated),
            make_account(3, entry=make_entry(sentinel=USAGE_RELOGIN_REQUIRED)),
            make_account(4, entry=_week(100, after_s=2 * 86400)),
            # Has room, and its week resets after the one of "4".
            make_account(5, entry=_week(97, after_s=3 * 86400)),
        ]

        dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        order = ["5", "4", "2", "3"]
        assert [row.split()[0] for row in best if "@" in row] == order, best
        assert [row.split()[0] for row in dashboard] == order, dashboard
        assert best[0] == "Next best (most headroom)", best

    @pytest.mark.parametrize(
        ("strategy", "active"),
        [
            ("dynamic", 64),
            # Spent too: the engine names "2" alone to wait on, and the name
            # holds for the row behind it as well.
            ("priority-consume-first", 100),
            ("best", 64),
            ("weekly-first", 64),
        ],
    )
    async def test_accounts_back_by_their_5h_window_are_headed_soonest_back(
        self, tmp_path, fake_engine, strategy, active
    ):
        _rows_settings(tmp_path, strategy=strategy)

        def entry(pct: float, back_s: float, week_days: float) -> UsageEntry:
            made = _week(10, after_s=week_days * 86400)
            made.last_good["five_hour"] = {"pct": pct, "resets_at": _iso_in(back_s)}
            return made

        accounts = [
            make_account(1, active=True, entry=entry(active, 7200, 5)),
            make_account(2, entry=entry(100, 3600, 4)),
            make_account(3, entry=entry(100, 10800, 2)),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        assert [row.split()[0] for row in best if "@" in row] == ["2", "3"], best
        assert best[0] == "Next best (soonest back)", best

    @pytest.mark.parametrize(
        ("back_s", "heading"),
        [
            ((3600, 10800), "Next best (soonest back)"),
            ((None, None), "Next best"),
        ],
    )
    async def test_unknown_resets_alone_name_no_order(
        self, tmp_path, fake_engine, back_s, heading
    ):
        _rows_settings(tmp_path)

        def entry(back: float | None) -> UsageEntry:
            """Spent by its 5h window, with no 7d reset known."""
            made = _week(10)
            del made.last_good["seven_day"]["resets_at"]
            made.last_good["five_hour"] = {"pct": 100}
            if back is not None:
                made.last_good["five_hour"]["resets_at"] = _iso_in(back)
            return made

        accounts = [
            make_account(1, active=True, entry=_week(64, 1)),
            make_account(2, entry=entry(back_s[0])),
            make_account(3, entry=entry(back_s[1])),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        assert [row.split()[0] for row in best if "@" in row] == ["2", "3"], best
        assert best[0] == heading, best

    @pytest.mark.parametrize(
        ("strategy", "heading"),
        [
            ("best", "Next best (most headroom)"),
            # Nothing trusted to read a reset off.
            ("dynamic", "Next best"),
        ],
    )
    async def test_a_throttled_pick_is_not_headed_as_spent(
        self, tmp_path, fake_engine, strategy, heading
    ):
        _rows_settings(tmp_path, strategy=strategy)
        # Its last reading has room, and its week resets after the one of "3".
        throttled = dataclasses.replace(
            _week(40, 1, 6 * 86400, consecutive_failures=2),
            last_error="http-429",
            fetched_at=time.time() - STALE_OK_S - 60, age_s=STALE_OK_S + 60,
        )
        accounts = [
            make_account(1, active=True, entry=_week(100, 1)),
            make_account(2, entry=throttled),
            make_account(3, entry=_week(100, 1, 86400)),
        ]

        _dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

        assert [row.split()[0] for row in best if "@" in row] == ["2", "3"], best
        assert best[0] == heading, best


@pytest.mark.parametrize("out, cap, error, note", [
    (None, None, None, "refused"),
    ("disabled", None, None, "auto-swap off"),
    (None, None, NO_PLAN_ERROR, "no active plan"),
    (None, 30.0, None, ""),  # the cap's own note says it
])
def test_a_refusal_is_noted_behind_why_an_account_is_out(out, cap, error, note):
    entry = _week(40, 5, last_error=error)
    entry.last_good["rejected"] = {"resets_at": _iso_in(3600)}
    acc = dataclasses.replace(
        make_account(2, entry=entry), policy=AccountPolicy(weekly_cap=cap)
    )

    text, apart = _candidate_note(
        acc, AutoSwitchSettings(), (), out, False, time.time(), Palette.DARK
    )

    assert (text.plain, apart) == (note, True)


@pytest.mark.asyncio
async def test_an_ended_refusal_is_worded_in_no_full_list(tmp_path, fake_engine):
    _rows_settings(tmp_path, strategy="best")

    def ended(week: float, **fields) -> UsageEntry:
        entry = _week(week, 5, **fields)
        entry.last_good["rejected"] = {"resets_at": _iso_in(-60)}
        return entry

    accounts = [
        make_account(1, active=True, entry=_week(50, 1)),
        make_account(2, entry=ended(20)),
        make_account(3, entry=ended(30, consecutive_failures=2)),  # reads fail since
        make_account(4, entry=_week(40, 1)),
    ]

    dashboard, best = await _both_lists(tmp_path, accounts, (160, 50))

    rows = {row.split()[0]: row for row in best[1:] if "@" in row}
    assert not [row for row in [*dashboard, *best] if "refused" in row], best
    assert best[0] == "Next best (most headroom)", best
    assert list(rows) == ["2", "3", "4"], best
    assert rows["3"].endswith("usage out of date"), best
    # Not set apart: the heading is read off it, and it may be a landing.
    plain = _full_candidates(
        [accounts[1]], [], {}, AutoSwitchSettings(), (), time.time(), 160, Palette.DARK
    )[1]
    assert plain == ["2"]


def _words(row: str) -> str:
    """A row's words one space apart, every countdown as ``T``."""
    return re.sub(r"⟳\w+", "⟳T", " ".join(row.split()))


@pytest.mark.asyncio
async def test_full_rows_draw_every_kind_of_window(tmp_path, fake_engine):
    (tmp_path / "settings.json").write_text(json.dumps(
        {"autoswitch": {"strategy": "best"}, "ui": {"rows": "full"}}
    ))
    ended = make_entry(10.0, 20.0, scoped=[("Fable", 100.0), ("Opus", 40.0)])
    ended.last_good["five_hour"]["resets_at"] = _iso_in(-60)
    probed = make_entry(None, 30.0)
    probed.last_good["rejected"] = {"resets_at": _iso_in(7260)}
    accounts = [
        make_account(1, active=True),
        dataclasses.replace(
            make_account(2, entry=ended, alias="work"), org_name="Acme",
            policy=AccountPolicy(threshold=75.0),
        ),
        make_account(3, entry=probed),
    ]
    app = make_app(FakeSwitcher(accounts, tmp_path))
    app.org_tag = "on"
    async with app.run_test(size=(200, 50)) as pilot:
        await settle(pilot)
        rows = {row.split()[0]: _words(row) for row in _panel_rows(app)}
        await pilot.press("g")
        await settle(pilot)
        best = {
            row.split()[0]: _words(row) for row in _best_lines(app) if "@" in row
        }

    assert rows["2"] == (
        "2 work (user2@example.com) [Acme] 5h ? 7d(⟳T): 20% "
        "Fable(⟳T):100% (!) Opus(⟳T): 40% th 75%"
    )
    assert rows["3"].endswith("7d(⟳T): 30% refused"), rows["3"]
    # No model is watched: "Next best" shows one only at its limit.
    assert best["2"] == (
        "2 user2@example.com 5h ? · 7d(⟳T):20% · Fable(⟳T):100% limit 75%"
    )
    assert best["3"].endswith("7d(⟳T):30% refused"), best["3"]


@pytest.mark.parametrize(
    "label, reset, pct, chip",
    [
        ("7d", "resets 3d 4h", None, "7d(⟳3d04h):"),
        ("7d", "resets 3d", None, "7d(⟳3d00h):"),
        ("5h", "resets 14h 4m", None, "5h(⟳0d14h):"),
        ("5h", "resets 2h", None, "5h(⟳2h00m):"),
        ("5h", "resets 45s", None, "5h(⟳0h00m):"),
        ("5h", "resets now", None, "5h(⟳now):"),
        ("7d", None, 0.0, "7d(⟳?):"),
        ("5h", None, 0.0, "5h(⟳5h00m):"),
        ("5h", None, 12.0, "5h(⟳?):"),
    ],
)
def test_chip_label(label, reset, pct, chip):
    assert tui_data.chip_label(label, reset, pct) == chip


def _ordered_fleet(tmp_path, five_hour=(60.0, 10.0, 30.0)) -> FakeSwitcher:
    """``best`` with an active over its line, so "2", "3" and "4" rank by their
    5h use; "5" cannot be switched to."""
    (tmp_path / "settings.json").write_text(
        json.dumps({"schemaVersion": 1, "autoswitch": {"strategy": "best"}})
    )
    peers = [
        make_account(number, entry=make_entry(pct, 10.0))
        for number, pct in zip((2, 3, 4), five_hour)
    ]
    return FakeSwitcher(
        [
            make_account(1, active=True, entry=make_entry(95.0, 20.0)),
            make_account(
                5, switchable=False,
                entry=make_entry(sentinel=USAGE_NO_CREDENTIALS),
            ),
            *peers,
        ],
        tmp_path,
    )


def _emails(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"user(\d+)@", text)]


@pytest.mark.asyncio
class TestOneAccountOrder:
    """Every screen that lists the accounts lists them in one order."""

    @staticmethod
    def _cards(screen) -> list[str]:
        from claude_swap.tui.widgets import AccountItem

        return [item.number for item in screen.query(AccountItem)]

    @staticmethod
    async def _refreshed(pilot, fake, number: int, pct: float) -> None:
        fake._accounts = [
            dataclasses.replace(acc, usage=make_entry(pct, 10.0))
            if acc.number == str(number)
            else acc
            for acc in fake._accounts
        ]
        pilot.app.request_refresh()
        await settle(pilot)
        await settle(pilot)

    @pytest.mark.parametrize("rows", ["short", "full"])
    async def test_every_listing_screen(self, tmp_path, fake_engine, rows):
        from claude_swap.tui.widgets import AccountsPanel

        fake = _ordered_fleet(tmp_path)
        (tmp_path / "settings.json").write_text(json.dumps({
            "autoswitch": {"strategy": "best"}, "ui": {"rows": rows},
        }))
        app = make_app(fake)
        async with app.run_test(size=(160, 50)) as pilot:
            await settle(pilot)
            panel = app.screen.query_one(AccountsPanel).render().plain
            assert _emails(panel) == [1, 3, 4, 2, 5], panel
            await pilot.press("s")
            await settle(pilot)
            assert self._cards(app.screen) == ["1", "3", "4", "2", "5"]
            await pilot.press("escape")
            await pilot.press("w")
            await settle(pilot)
            assert self._cards(app.screen) == ["1", "3", "4", "2", "5"]
            await pilot.press("escape")
            await pilot.press("g")
            await settle(pilot)
            best = "\n".join(_best_lines(app))
            assert _emails(best) == [3, 4, 2], best

    async def test_a_session_threshold_stays_on_the_auto_view(
        self, tmp_path, fake_engine
    ):
        from claude_swap.tui.widgets import AccountsPanel

        app = make_app(_ordered_fleet(tmp_path))
        async with app.run_test(size=(100, 50)) as pilot:
            await settle(pilot)
            await pilot.press("g")
            await settle(pilot)
            await pilot.press("t", "left", "left")
            await pilot.press("escape", "escape")
            await settle(pilot)
            assert app.threshold_pct == 90.0 == app.auto_settings.threshold
            panel = app.screen.query_one(AccountsPanel).render().plain
            assert _emails(panel) == [1, 3, 4, 2, 5], panel

    async def test_the_state_file_is_read_once_per_snapshot(
        self, tmp_path, monkeypatch
    ):
        from claude_swap.tui.widgets import AccountsPanel

        reads: list = []
        real = tui_data.read_engine_state
        monkeypatch.setattr(
            tui_data, "read_engine_state",
            lambda path: reads.append(path) or real(path),
        )
        app = make_app(_ordered_fleet(tmp_path))
        app.POLL_INTERVAL_S = 3600.0  # one snapshot, however long the test takes
        async with app.run_test(size=(80, 40)) as pilot:
            await settle(pilot)
            before = len(reads)
            assert before
            panel = app.screen.query_one(AccountsPanel)
            panel.render()
            panel.render()
            assert len(reads) == before

    async def test_the_cursor_stays_on_the_account_and_enter_switches_to_it(
        self, tmp_path
    ):
        from textual.widgets import ListView

        fake = _ordered_fleet(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(80, 50)) as pilot:
            await settle(pilot)
            await pilot.press("s")
            await settle(pilot)
            await pilot.press("down")  # from the active card onto "3"
            listview = app.screen.query_one(ListView)
            assert listview.highlighted_child.number == "3"
            await self._refreshed(pilot, fake, 2, 1.0)
            assert self._cards(app.screen) == ["1", "2", "3", "4", "5"]
            assert listview.highlighted_child.number == "3"
            await pilot.press("enter")
            await settle(pilot)
            assert fake.calls == [("switch_to", "3")]

    async def test_a_reorder_between_the_key_and_the_switch_changes_nothing(
        self, tmp_path
    ):
        from textual.widgets import ListView

        fake = _ordered_fleet(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(80, 50)) as pilot:
            await settle(pilot)
            await pilot.press("s")
            await settle(pilot)
            await pilot.press("down")
            # Enter is taken, and its message is still queued when the order
            # changes under it.
            app.screen.query_one(ListView).action_select_cursor()
            fake._accounts = [
                dataclasses.replace(acc, usage=make_entry(1.0, 10.0))
                if acc.number == "2" else acc
                for acc in fake._accounts
            ]
            app.snapshot = fake.accounts_snapshot()
            await settle(pilot)
            assert fake.calls == [("switch_to", "3")]

    async def test_a_scrolled_watch_list_stays_where_it_is(self, tmp_path):
        from textual.widgets import ListView

        fake = _ordered_fleet(tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(80, 14)) as pilot:
            await settle(pilot)
            await pilot.press("w")
            await settle(pilot)
            listview = app.screen.query_one(ListView)
            listview.scroll_to(y=6, animate=False)
            await pilot.pause()
            await self._refreshed(pilot, fake, 2, 1.0)
            assert self._cards(app.screen) == ["1", "2", "3", "4", "5"]
            assert listview.scroll_y == 6

    async def test_the_account_menus_keep_slot_order(self, tmp_path):
        from textual.widgets import ListView

        from claude_swap.tui.widgets import MenuItem

        app = make_app(_ordered_fleet(tmp_path))
        async with app.run_test(size=(80, 50)) as pilot:
            await settle(pilot)
            screen = app.screen
            for menu_id, prefix in (
                ("remove-menu", "remove:"), ("disable-menu", "disable:"),
                ("cap-menu", "cap:"),
            ):
                await screen._dispatch(menu_id)
                assert [
                    item.action_id.removeprefix(prefix)
                    for item in screen.query_one("#menu", ListView).query(MenuItem)
                    if item.action_id.startswith(prefix)
                ] == ["1", "5", "2", "3", "4"]
                await screen._dispatch("back")


# -- the short and full forms of the one-line account rows (``ui.rows``) -------


def _window(pct: float, minutes: int) -> dict:  # 30s to spare when drawn
    return {"pct": pct, "resets_at": _iso_in(minutes * 60 + 30)}


def _entry(**last_good) -> UsageEntry:
    return UsageEntry(last_good=last_good, fetched_at=time.time() - 5, age_s=5.0)


def _row_accounts(scoped: bool = True) -> list[AccountSnapshot]:
    """Nine made-up accounts, the first active; ``scoped``: per-model windows."""
    def used(pct5, left5, pct7, left7, fable) -> UsageEntry:  # percent, minutes
        models = [{"name": "Fable", **_window(fable, left7)}] if scoped else []
        return _entry(five_hour=_window(pct5, left5), seven_day=_window(pct7, left7), scoped=models)

    rows = {
        "kim@example.com.au": used(12, 200, 41, 3180, 8),
        "dev@example.com": used(4, 250, 20, 7320, 0),
        "firstname.lastname@mail.example.com": used(33, 105, 96, 2520, 2),
        "operations@example.com": used(0, 295, 88, 4380, 100),
        "research.group@example.org": used(61, 40, 9, 9000, 13),
        "billing@example.com": used(100, 124, 57, 50, 21),
        "spending-only@example.com": _entry(spend={"used": 19, "limit": 20, "pct": 95}),
        "api-key-account@example.com": UsageEntry(sentinel=USAGE_API_KEY),
        "long.name.of.a.team@example.net": UsageEntry(),
    }
    accounts = [make_account(n, active=n == 1, email=email, entry=usage)
                for n, (email, usage) in enumerate(rows.items(), 1)]
    accounts[4] = dataclasses.replace(accounts[4], login_expires_at=time.time() + (132 * 60 + 10) * 60)  # 5d 12h
    return accounts


def _mark_accounts() -> list[AccountSnapshot]:
    """Accounts that between them carry every mark and note of a full row."""
    def used(five, seven, **scoped) -> UsageEntry:
        models = [{"name": name, **_window(pct, 3180)} for name, pct in scoped.items()]
        return _entry(five_hour=_window(five, 200), seven_day=_window(seven, 3180), scoped=models)

    ended = _window(100, -60)
    rows = [
        ("kim@example.com", used(1, 1)),
        ("dev@example.com", used(12, 41, Sonnet=8, Fable=7)),
        ("dev@example.com", _entry(**used(4, 20, Fable=100).last_good, rejected=_window(100, 200))),
        ("billing@example.com", UsageEntry(sentinel=USAGE_RELOGIN_REQUIRED)),
        ("research@example.org", dataclasses.replace(used(33, 50), last_error=NO_PLAN_ERROR)),
        ("token@example.com", _entry(rejected=_window(100, 200))),
        ("idle@example.com", _entry(five_hour=ended, seven_day=_window(9, 3180),
                                    scoped=[{"name": "Sonnet", **ended}, {"name": "Fable", **ended}])),
        ("token@example.org", _entry(five_hour=_window(3, 200), seven_day=_window(40, 3180),
                                     scoped=[{"name": "Fable", **ended}], rejected=_window(100, 200))),
        ("token@example.net", _entry(seven_day=_window(100, 3180), rejected=_window(100, 200))),
    ]
    accounts = [make_account(n, active=n == 1, email=email, entry=usage)
                for n, (email, usage) in enumerate(rows, 1)]
    accounts[1] = dataclasses.replace(
        accounts[1], alias="work", org_name="Acme", policy=AccountPolicy(threshold=75.0),
        subscription_plan={"plan": {"organizationType": "claude_team"}, "fetchedAt": time.time()},
    )
    accounts[2] = dataclasses.replace(accounts[2], cloud_pinned=True, disabled=True)
    accounts[7] = dataclasses.replace(accounts[7], policy=AccountPolicy(threshold=75.0))  # a mark beside "refused"
    return accounts


def _rows_app(tmp_path, rows: str = "short", scoped: bool = True, accounts=None, **autoswitch):
    (tmp_path / "settings.json").write_text(json.dumps({"ui": {"rows": rows}, "autoswitch": autoswitch}))
    return make_app(FakeSwitcher(accounts or _row_accounts(scoped), tmp_path))


def _listed(app) -> tuple[list[str], int, int]:
    """The shown screen's list: ``(rows, its box's screen lines, its width)``."""
    if box := app.screen.query("#candidates"):
        rows = box.first().render().plain.split("\n")[1:]
    else:
        box = app.screen.query("#accounts-panel")
        rows = box.first().render().plain.split("\n\n", 1)[1].split("\n")
    return rows, box.first().size.height, box.first().size.width


async def _both_listed(app, width: int) -> list[tuple[list[str], int, int]]:
    async with app.run_test(size=(width, 60)) as pilot:
        await settle(pilot)
        dashboard = _listed(app)
        await pilot.press("g")
        await settle(pilot)
        return [dashboard, _listed(app)]


@pytest.mark.asyncio
class TestRowForms:
    @pytest.mark.parametrize("width", [80, 120])
    async def test_the_short_rows_are_the_default(self, tmp_path, fake_engine, width):
        dashboard, next_best = await _both_listed(make_app(FakeSwitcher(_row_accounts(), tmp_path)), width)
        assert dashboard[0] == ([
            " 2  dev@example.com               5h   4% · 7d  20%",
            " 5  research.group@example.org    5h  61% · 7d   9% · re-login in 5d 12h",
            " 4  operations@example.com        5h   0% · 7d  88% (ahead) · Fable (!)",
            " 3  firstname.lastname@mail.example.com   5h 33% · 7d 96% (ahead)",
            " 6  billing@example.com           5h 100% (resets 2h 4m) · 7d  57%",
            " 8  api-key-account@example.com   API key (no quota)",
            " 7  spending-only@example.com     $$ 95%",
            " 9  long.name.of.a.team@example.net   usage unknown",
        ] if width == 80 else [
            " 2  dev@example.com                       5h   4% · 7d  20%",
            " 5  research.group@example.org            5h  61% · 7d   9% · re-login in 5d 12h",
            " 4  operations@example.com                5h   0% · 7d  88% (ahead) · Fable (!)",
            " 3  firstname.lastname@mail.example.com   5h  33% · 7d  96% (ahead)",
            " 6  billing@example.com                   5h 100% (resets 2h 4m) · 7d  57%",
            " 8  api-key-account@example.com           API key (no quota)",
            " 7  spending-only@example.com             $$ 95%",
            " 9  long.name.of.a.team@example.net       usage unknown",
        ])
        assert next_best[0] == [
            "  active account below its line: staying",
            "   2  dev@example.com                      7d  20% used",
            "   5  research.group@example.org           5h  61% used  re-login in 5d 12h",
            "   4  operations@example.com               7d  88% used",
            "   3  firstname.lastname@mail.example.com  7d  96% used",
            "   6  billing@example.com                  5h 100% used",
            "   8  api-key-account@example.com          API key (no quota)",
            "   7  spending-only@example.com            $$  95%",
            "   9  long.name.of.a.team@example.net      usage unknown",
        ]

    @pytest.mark.parametrize("scoped", [True, False])
    async def test_full_rows_do_not_wrap_at_80(self, tmp_path, fake_engine, scoped):
        short = await _both_listed(_rows_app(tmp_path, "short", scoped), 80)
        full = await _both_listed(_rows_app(tmp_path, "full", scoped), 80)
        for (rows, height, box), (short_rows, short_height, _) in zip(full, short):
            assert all(cell_len(row) <= box for row in rows), rows
            assert height == short_height
            # With a full third window neither list has room: both draw the short rows.
            assert rows == short_rows if scoped else "7d(⟳" in "".join(rows)

    async def test_full_rows_at_120(self, tmp_path, fake_engine):
        app = _rows_app(tmp_path, "full", model="Fable", weeklyThreshold=97)
        dashboard, next_best = await _both_listed(app, 120)
        assert dashboard[0] == [
            " 2  dev@example.com             5h(⟳4h10m):  4%  7d(⟳5d02h): 20%  Fable(⟳5d02h):  0%",
            " 5  research.group@example.org  5h(⟳0h40m): 61%  7d(⟳6d06h):  9%  Fable(⟳6d06h): 13%              · re-login in 5d",
            " 3  firstname.lastname@mail.e…  5h(⟳1h45m): 33%  7d(⟳1d18h): 96%  Fable(⟳1d18h):  2%      (ahead)",
            " 6  billing@example.com         5h(⟳2h04m):100%  7d(⟳0h50m): 57%  Fable(⟳0h50m): 21%",
            " 4  operations@example.com      5h(⟳4h55m):  0%  7d(⟳3d01h): 88%  Fable(⟳3d01h):100% (!)  (ahead)",
            " 8  api-key-account@example.c…  API key (no quota)",
            " 7  spending-only@example.com   $$ 95% · $19.00 / $20.00",
            " 9  long.name.of.a.team@examp…  usage unknown",
        ]
        assert next_best[0] == [
            "  active account below its line: staying",
            "   2  dev@example.com       5h(⟳4h10m):  4% · 7d(⟳5d02h):20% · Fable(⟳5d02h):  0%  limit 97%",
            "   5  research.group@exam…  5h(⟳0h40m): 61% · 7d(⟳6d06h): 9% · Fable(⟳6d06h): 13%  limit 90%          re-login in 5d",
            "   3  firstname.lastname@…  5h(⟳1h45m): 33% · 7d(⟳1d18h):96% · Fable(⟳1d18h):  2%  limit 97%",
            "   6  billing@example.com   5h(⟳2h04m):100% · 7d(⟳0h50m):57% · Fable(⟳0h50m): 21%  5h limit reached",
            "   4  operations@example.…  5h(⟳4h55m):  0% · 7d(⟳3d01h):88% · Fable(⟳3d01h):100%  limit 97% reached",
            "   8  api-key-account@exa…  API key (no quota)",
            "   7  spending-only@examp…  $$ 95% · $19.00 / $20.00",
            "   9  long.name.of.a.team…  usage unknown",
        ]

    async def test_full_rows_carry_every_mark_and_note(self, tmp_path, fake_engine):
        accounts = _mark_accounts()
        accounts[7] = dataclasses.replace(
            accounts[7], policy=AccountPolicy(threshold=75.0, weekly_cap=90.0)
        )
        app = _rows_app(tmp_path, "full", accounts=accounts, model="sonnet")
        dashboard, next_best = await _both_listed(app, 170)
        assert dashboard[0] == [
            " 7  idle@example.com                    5h    ?          7d(⟳2d05h):  9%  Sonnet    ?          Fable    ?",
            " 2  work (dev@example.com)  [Acme]      5h(⟳3h20m): 12%  7d(⟳2d05h): 41%  Sonnet(⟳2d05h):  8%  Fable(⟳2d05h):  7%      th 75% · Team",
            " 5  research@example.org                no plan",
            " 6  token@example.com                   usage unknown                                                                  refused",
            " 8  token@example.org                   5h(⟳3h20m):  3%  7d(⟳2d05h): 40%                       Fable    ?              cap 90% refused th 75%",
            " 9  token@example.net                                    7d(⟳2d05h):100%",
            " 4  billing@example.com                 re-login needed \u2014 refresh token dead; run: cswap login 4",
            " 3  dev@example.com         [personal]  5h(⟳3h20m):  4%  7d(⟳2d05h): 20%                       Fable(⟳2d05h):100% (!)  ○ cloud (disabled)",
        ]
        assert next_best[0] == [
            "  active account below its line: staying",
            "   7  idle@example.com      5h ?           · 7d(⟳2d05h):  9% · Sonnet ?",
            "   2  dev@example.com       5h(⟳3h20m):12% · 7d(⟳2d05h): 41% · Sonnet(⟳2d05h):8%                       limit 75%",
            "   5  research@example.org                                                                             no active plan",
            "   6  token@example.com     usage unknown                                                              refused",
            "   8  token@example.org     5h(⟳3h20m): 3% · 7d(⟳2d05h): 40%                                           cap: 90% · refused",
            "   9  token@example.net                      7d(⟳2d05h):100%                                           7d limit reached",
            "   4  billing@example.com   re-login needed \u2014 refresh token dead; run: cswap login 4",
            "   3  dev@example.com       5h(⟳3h20m): 4% · 7d(⟳2d05h): 20%                     · Fable(⟳2d05h):100%  auto-swap off · ○ cloud",
        ]
        # The login command is whole above, and no other row moves for it.
        app = _rows_app(tmp_path, "full", accounts=[a for a in accounts if a.number != "4"], model="sonnet")
        for listed, without in zip((dashboard, next_best), await _both_listed(app, 170)):
            assert without[0] == [row for row in listed[0] if not row.lstrip().startswith("4 ")]
        planned = dataclasses.replace(accounts[4].usage, last_error=None)  # its figures show
        few = [accounts[0], accounts[3], dataclasses.replace(accounts[4], usage=planned)]  # the 5h and 7d columns alone
        rows = (await _both_listed(_rows_app(tmp_path, "full", accounts=few), 120))[0][0]
        assert "7d(⟳" in rows[0] and rows[1].endswith("refresh token dead; run: cswap login 4"), rows
        cloud = _full_marks(accounts[2], False, Palette.DARK).spans
        assert {span.style for span in cloud} == {f"bold {Palette.DARK.sev_warn}", Palette.DARK.muted}
        ended, now = [accounts[3]], time.time()  # its note: muted in "Next best", as its short row
        drawn = (full_minis(ended, now, 170, palette=Palette.DARK, tag_shown=bool),
                 _full_candidates(ended, [], {}, AutoSwitchSettings(), (), now, 170, Palette.DARK)[0])
        styles = [{s.style for s in row.spans if "re-login" in row.plain[s.start:s.end]} for (row,) in drawn]
        assert styles == [{Palette.DARK.sev_warn}, {Palette.DARK.muted}]
        refused = [accounts[7]]  # the mark beside "th 75%": muted in both lists
        drawn = [*full_minis(refused, now, 170, palette=Palette.DARK, tag_shown=bool),
                 *_full_candidates(refused, [], {}, AutoSwitchSettings(), (), now, 170, Palette.DARK)[0]]
        styles = [{s.style for s in row.spans if "refused" in row.plain[s.start:s.end]} for row in drawn]
        assert styles == [{Palette.DARK.muted}] * 2

    async def test_the_key_is_named_once_where_the_rows_are(self, tmp_path, fake_engine):
        def named() -> int:  # the key, in the footer
            return sum(k.description == "Details" for k in app.screen.query("FooterKey"))
        async def press(*keys) -> None:
            for key in keys:
                await pilot.press(key)
                await settle(pilot)

        app = _rows_app(tmp_path)
        async with app.run_test(size=(120, 60)) as pilot:
            await settle(pilot)
            assert named() == 1
            for opens in ("s", "w"):  # Switch, Watch: no rows, so no key
                await press(opens)
                assert named() == 0
                await press("ctrl+s", "escape")
                assert named() == 1 and app.rows_form == "short"
            await press("ctrl+s")
            assert "Account rows: full, where they fit" in [n.message for n in app._notifications]
            await press("g")
            assert named() == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("marked", [False, True])
async def test_next_best_is_paused_only_without_the_mark(tmp_path, fake_engine, marked):
    (tmp_path / "settings.json").write_text(json.dumps(
        {"autoswitch": {"strategy": "best"}, "ui": {"rows": "short"}}
    ))
    accounts = [
        make_account(1, active=True, disabled=True, entry=_week(20)),
        make_account(2, entry=_week(40)),
        make_account(3, entry=_week(10)),
    ]
    accounts[0] = dataclasses.replace(accounts[0], disabled_in_use=marked)
    app = make_app(FakeSwitcher(accounts, tmp_path))
    async with app.run_test(size=(120, 50)) as pilot:
        await settle(pilot)
        await pilot.press("g")
        await settle(pilot)
        best = _best_lines(app)

    assert any("paused" in line for line in best) is not marked, best
    assert [line.split()[0] for line in best if "@" in line] == ["3", "2"], best
