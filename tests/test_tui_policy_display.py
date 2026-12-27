"""TUI policy display.

The per-account policy set through ``cswap threshold`` has
to be visible where the operator already looks, on both account render paths:

* ``account_card_text`` — the expanded card for the selected account.
* ``mini_account_text`` — the one-line minimized row for every other account.

Both render paths show the threshold override on the account row, and an
account carrying no policy renders byte-identically to before, on both paths —
asserted against goldens captured from the pre-change engine. The auto screen's
"Next best" list ranks each account against its own line, as the engine does.

This module is display-only. Editing a policy from inside the TUI is out of
scope for this PR; these tests must not grow an input path.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from unittest.mock import MagicMock, patch

import pytest

from claude_swap.models import AccountPolicy, AccountsSnapshot, UsageEntry
from claude_swap.settings import AutoSwitchSettings, load_settings
from claude_swap.tui import data as tui_data
from claude_swap.tui.autoview import AutoScreen
from claude_swap.tui.theme import CSWAP_DARK
from claude_swap.tui.widgets import account_card_text, mini_account_text
from claude_swap.usage_store import UsageEntry

from tests.test_tui import (
    FakeSwitcher,
    _autoview_order,
    _iso_in,
    _next_best_order,
    _next_best_text,
    fake_engine,  # noqa: F401 - the auto screen's engine fixture, used by name
    make_account,
    make_app,
    make_entry,
    quick_pilot,  # noqa: F401 - Textual's idle check polled at 1 ms, used by name
    settle,
)

# Goldens captured from the unmodified engine (the mini row's window chips and
# their ``:`` separator are the fork's; see ``mini``) at
# 4f6c6ac6f303bd910d51bf5bf2fb36d553f4f37f60a50e438291d4feb5cadfbe, rendered
# through the same ``make_account`` fixture used below.  Only the header row and
# the whole mini row are pinned as literals: the card's bar rows carry a wall
# clock date and would rot daily.  Their invariance is asserted structurally
# instead (see ``test_the_card_bar_rows_are_untouched``).  The two mini rows
# are not that engine's output: their chips read ``5h:25%`` where it prints
# ``5h 25%`` (see ``golden_form``).  The re-login note
# (tests/test_login_expiry.py) only joins a row while its login is due, so
# these fixtures, which carry no expiry, render without it.
GOLDEN_CARD_HEADER = " 2  dev (user2@example.com)  [personal]   ● active"
# The two mini goldens are the fixed-column compact row (PR #425), not the old one-line body.
GOLDEN_MINI = " 2  dev (user2@example.com)  [personal]  5h: 25%  7d: 10%"
GOLDEN_CARD_HEADER_DISABLED = " 3  user3@example.com  [personal]   (disabled)"
GOLDEN_MINI_DISABLED = " 3  user3@example.com  [personal]  5h: 25%  7d: 10%  (disabled)"

NOW = 1000.0

# ``NO_RESET`` reports no reset (``⟳?``): #325's mini-row tests render through it, so its chip carries no wall-clock
# countdown. Here ``mini`` strips the countdown anyway, so the goldens above are the same either way.
NO_RESET = UsageEntry(
    last_good={"five_hour": {"pct": 25.0}, "seven_day": {"pct": 10.0}},
    fetched_at=NOW - 5.0,
    age_s=5.0,
)

def with_policy(acc, **kwargs):
    """Attach an ``AccountPolicy(**kwargs)`` to a snapshot from
    ``tests.test_tui``: ``make_account(policy=...)`` for an account already
    built."""
    return dataclasses.replace(acc, policy=AccountPolicy(**kwargs))


def card(acc) -> str:
    return account_card_text(acc, 80, now=NOW).plain


def mini(acc) -> str:
    # The fork's mini row draws each window as a chip with its reset countdown,
    # measured against ``NOW`` and so against the wall clock: drop the countdown
    # so the goldens stay a statement about the policy token alone.
    return re.sub(r"\(⟳[^)]*\)", "", mini_account_text(acc, NOW).plain)


def golden_form(plain: str) -> str:
    """Drop the chips' reset countdown, `5h(⟳1h59m):25%` -> `5h:25%`: the
    mini row carries one, and ``make_entry`` derives it from the wall
    clock, so a literal golden would rot daily."""
    return re.sub(r"\(⟳[^)]*\)", "", plain)


class TestThresholdBadge:
    """A per-account override is legible on both paths."""

    def test_the_card_shows_the_override(self):
        acc = with_policy(make_account(2, active=True, alias="dev"), threshold=75.0)
        assert "75%" in card(acc).splitlines()[0]

    def test_the_mini_row_shows_the_override(self):
        acc = with_policy(make_account(2, active=True, alias="dev"), threshold=75.0)
        assert "75%" in mini(acc)

    @pytest.mark.parametrize(
        ("value", "shown"),
        [(50.0, "50%"), (75.0, "75%"), (82.5, "82.5%"), (99.9, "99.9%")],
    )
    def test_a_fractional_override_keeps_its_fraction_and_a_whole_one_stays_whole(
        self, value, shown
    ):
        # 75.0 must not read as "75.0%" and 82.5 must not round to "82%": the
        # store accepts one decimal place (ACCOUNT_THRESHOLD_MIN..MAX) and the
        # row has to show back exactly what was set.
        acc = with_policy(make_account(2, active=True, alias="dev"), threshold=value)
        assert shown in card(acc).splitlines()[0]
        assert shown in mini(acc)

    def test_an_account_on_the_global_default_shows_no_override(self):
        acc = with_policy(make_account(2, active=True, alias="dev"))
        assert acc.policy.threshold is None
        assert "%" not in card(acc).splitlines()[0]
        assert "th " not in mini(acc)

    def test_both_badges_render_together(self):
        acc = with_policy(
            make_account(2, active=True, alias="dev"), threshold=60.0
        )
        header = card(acc).splitlines()[0]
        assert "60%" in header
        row = mini(acc)
        assert "60%" in row


class TestWeeklyCapBadge:
    """`cap N%` names the cap; `CAPPED` appears once a weekly window reaches it."""

    @pytest.mark.parametrize(
        ("cap", "pct7", "shown"),
        [
            (90.0, 85.0, "cap 90%"),
            (90.0, 92.0, "cap 90% CAPPED"),
            (100.0, 99.0, "cap 100%"),
        ],
    )
    def test_the_badge_follows_the_window(self, cap, pct7, shown):
        acc = with_policy(
            make_account(2, active=True, alias="dev", entry=make_entry(pct7=pct7)),
            weekly_cap=cap,
        )
        for text in (card(acc).splitlines()[0], mini(acc)):
            assert shown in text
            assert ("CAPPED" in text) is shown.endswith("CAPPED")

    def test_a_busy_five_hour_window_never_marks_it(self):
        acc = with_policy(
            make_account(2, alias="dev", entry=make_entry(pct5=99.0, pct7=10.0)),
            weekly_cap=50.0,
        )
        assert "CAPPED" not in mini(acc)


class TestUnpolicedAccountsRenderExactlyAsBefore:
    """The negative half, and the reason this file has goldens.

    Every account in an untouched store carries ``AccountPolicy()``.  If the
    badge code path leaks so much as a stray space onto those rows, the whole
    fleet's display changes for a feature nobody opted into.
    """

    def test_the_card_header_is_byte_identical_to_the_golden(self):
        assert card(make_account(2, active=True, alias="dev")).splitlines()[0] == (
            GOLDEN_CARD_HEADER
        )

    def test_the_mini_row_is_byte_identical_to_the_golden(self):
        assert golden_form(mini(make_account(2, active=True, alias="dev"))) == GOLDEN_MINI

    def test_a_disabled_account_is_byte_identical_to_the_golden(self):
        acc = make_account(3, disabled=True, entry=NO_RESET)
        assert card(acc).splitlines()[0] == GOLDEN_CARD_HEADER_DISABLED
        assert golden_form(mini(acc)) == GOLDEN_MINI_DISABLED

    def test_an_explicit_empty_policy_renders_the_same_as_no_policy(self):
        # ``AccountPolicy()`` is the field default, but a store that wrote an
        # empty policy object back must not be distinguishable on screen.
        plain = make_account(2, active=True, alias="dev")
        assert card(with_policy(plain)) == card(plain)
        assert mini(with_policy(plain)) == mini(plain)

    def test_the_card_bar_rows_are_untouched(self):
        # The bar rows carry a wall-clock reset date, so they are pinned
        # structurally rather than as a literal: same row count, same window
        # labels, and no policy token anywhere below the header.
        acc = make_account(2, active=True, alias="dev")
        lines = card(acc).splitlines()
        assert len(lines) == 3
        assert lines[1].startswith("    5h ")
        assert lines[2].startswith("    7d ")
        for token in ("th ",):
            assert token not in "\n".join(lines[1:])


@pytest.mark.asyncio
class TestNextBestRanksEachAccountOnItsOwnLine:
    """The auto screen's "Next best" list ranks with the engine's own key:
    room under each account's own line, measured on the global threshold.

    Global 90, no weekly line. Account 2 is at 5h 50% under a 60% line of its
    own: 10 + 90 * 10 / 60 = 25 points. Account 3 is at 5h 55% under the
    global line: 45 points. Raw headroom (50 vs 45) would put account 2 first.
    """

    async def _open(self, pilot):
        from claude_swap.tui.autoview import AutoScreen

        await settle(pilot)
        # Awaiting the push is the `g` binding's own effect without the idle
        # waits of a key press; the binding itself is TestAutoScreen's to prove.
        await pilot.app.push_screen(AutoScreen())

    def _fleet(self, tmp_path):
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"threshold": 90, "strategy": "best"},
        }))
        return FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(95.0, 20.0)),
                with_policy(
                    make_account(2, entry=make_entry(50.0, 10.0)), threshold=60.0
                ),
                make_account(3, entry=make_entry(55.0, 10.0)),
            ],
            tmp_path,
        )

    @staticmethod
    def _row(plain: str, email: str) -> str:
        return next(line for line in plain.splitlines() if email in line)

    async def test_room_under_the_accounts_own_line_orders_the_list(
        self, tmp_path, fake_engine
    ):
        app = make_app(self._fleet(tmp_path))
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )
            row2 = golden_form(self._row(plain, "user2@example.com"))
            assert "5h:50%" in row2 and row2.endswith("limit 60%"), row2
            assert "limit" not in self._row(plain, "user3@example.com")

    @pytest.mark.usefixtures("quick_pilot")
    async def test_a_capped_candidate_is_marked_and_ranked_last(
        self, tmp_path, fake_engine
    ):
        """Account 2 has the most room (48 points against 45) but is past its
        weekly cap: the engine never lands there, so the panel names the cap
        and lists it last."""
        fleet = self._fleet(tmp_path)
        fleet._accounts[1] = with_policy(
            make_account(2, entry=make_entry(10.0, 52.0)), weekly_cap=50.0
        )
        app = make_app(fleet)
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            from textual.widgets import Static

            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index("user2@example.com")
            assert "limit 50% reached" in self._row(plain, "user2@example.com")

    async def test_a_session_adjust_moves_only_the_global_line(
        self, tmp_path, fake_engine
    ):
        # At 93 account 2 scores 7 + 93 * 10 / 60 = 22.5 and account 3 45:
        # the order holds, and account 2 is still judged against its own 60%.
        app = make_app(self._fleet(tmp_path))
        async with app.run_test(size=(100, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            await pilot.press("t", "right", "right", "right")
            await pilot.pause()
            assert app.screen._settings.threshold == 93.0
            plain = app.screen.query_one("#candidates", Static).render().plain
            assert plain.index("user3@example.com") < plain.index(
                "user2@example.com"
            )
            row2 = golden_form(self._row(plain, "user2@example.com"))
            assert "5h:50%" in row2 and row2.endswith("limit 60%"), row2

    @pytest.mark.usefixtures("quick_pilot")
    async def test_a_candidate_over_its_own_line_on_a_model_window_is_not_listed(
        self, tmp_path, fake_engine
    ):
        """Candidates 2 and 3 sit under the dynamic bar (97) but over their own
        80 line on Fable. An own line is a landing veto on the model-gated
        reading too, a fleet-wide model blackout no exception: the panel lists
        neither (the 5h/7d room they hold is not a landing)."""
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {"model": "Fable", "strategy": "dynamic", "threshold": 90},
        }))
        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                with_policy(
                    make_account(
                        2, entry=make_entry(20.0, 5.0, scoped=[("Fable", 85.0)])
                    ),
                    threshold=80.0,
                ),
                with_policy(
                    make_account(
                        3, entry=make_entry(60.0, 5.0, scoped=[("Fable", 84.0)])
                    ),
                    threshold=80.0,
                ),
            ],
            tmp_path,
        )
        app = make_app(fake)
        # #323's row is 109 wide whole: a 100 or 110 column screen cuts the email this case looks for
        async with app.run_test(size=(115, 40)) as pilot:
            await self._open(pilot)
            await settle(pilot)
            from textual.widgets import Static

            ordered, *_ = tui_data.rank_switch_candidates(
                fake.accounts_snapshot(), app.screen._settings, time.time(), "1"
            )
            assert ordered == []
            plain = app.screen.query_one("#candidates", Static).render().plain
            assert "no candidate qualifies" in plain and plain.count("limit 80% reached") == 2, plain  # over its own line, not full

    async def test_the_threshold_note_ends_the_row_and_moves_no_column(self):
        """The per-account threshold is the row's LAST cell, so it never sits
        between two window columns: the 7d and Fable chips of a row with one
        start where a row without one starts them, and a row without one gains
        no trailing padding for it."""
        snap = AccountsSnapshot(
            active_number="1",
            accounts=(
                make_account(1, active=True, entry=make_entry(91.0, 20.0)),
                with_policy(
                    make_account(
                        2, entry=make_entry(60.0, 48.0, scoped=[("Fable", 0.0)])
                    ),
                    threshold=70.0,
                ),
                make_account(
                    3, entry=make_entry(60.0, 87.0, scoped=[("Fable", 0.0)])
                ),
            ),
            taken_at=0.0,
        )
        settings = AutoSwitchSettings(threshold=90, strategy="best", model="Fable")
        # The panel box of a 100 column screen.
        plain = _next_best_text(snap, "1", settings, width=96)
        with_note = self._row(plain, "user2@example.com")
        without = self._row(plain, "user3@example.com")
        assert with_note.endswith("  limit 70%"), with_note
        assert "(line" not in plain
        assert "limit" not in without
        assert without == without.rstrip(), repr(without)
        chips = with_note[: with_note.index("  limit")]
        for column in ("7d", "Fable"):
            assert chips.index(column) == without.index(column), plain
        assert chips.count("%") == without.count("%") == 3, plain


    async def test_the_model_gate_and_label_follow_each_accounts_own_line(
        self, tmp_path
    ):
        # Dynamic, model Fable, global 90, so an account with no line of its own is
        # judged on dynamic's bar, 97. Account 2 sits at Fable 98% under a 99%
        # line of its own: open, so the engine's model-gated pass ranks on Fable and
        # account 2 beats account 3 (Fable 98% over the bar, blocked). Judged on the
        # bar instead, both read model-blocked, the panel drops Fable and orders on
        # 5h (account 3's 95 points beat account 2's 50). Account 3 is left out for
        # having no headroom; its window is not full, so it is not called that.
        (tmp_path / "settings.json").write_text(json.dumps({
            "schemaVersion": 1,
            "autoswitch": {
                "threshold": 90, "model": "Fable", "strategy": "dynamic",
            },
        }))

        def undated(*pcts, **kw):  # no 7d reset known, so the walk names no successor
            entry = make_entry(*pcts, **kw)
            del entry.last_good["seven_day"]["resets_at"]
            return entry

        fake = FakeSwitcher(
            [
                make_account(1, active=True, entry=undated(91.0, 20.0)),
                with_policy(
                    make_account(
                        2, entry=undated(50.0, 5.0, scoped=[("Fable", 98.0)])
                    ),
                    threshold=99.0,
                ),
                make_account(
                    3, entry=undated(5.0, 5.0, scoped=[("Fable", 98.0)])
                ),
            ],
            tmp_path,
        )
        # Rendered straight off the screen: the ranking needs no engine and no
        # pilot (the sibling tests cover the mount wiring).
        v = AutoScreen.__new__(AutoScreen)
        v._settings = load_settings(tmp_path)
        v._engine = None
        app = MagicMock()
        app.current_theme = CSWAP_DARK
        box = MagicMock()
        box.size.width = 200  # no layout on a `__new__` screen: a box wide enough for the login
        with patch.object(AutoScreen, "app", property(lambda s: app)), patch.object(
            AutoScreen, "query_one", lambda s, *a: box
        ):
            snap = fake.accounts_snapshot()
            plain = str(v._candidates_text(snap, active_number=snap.active_number))
        assert plain.index("user2@example.com") < plain.index("user3@example.com")
        assert "no headroom" not in self._row(plain, "user2@example.com")
        assert self._row(plain, "user3@example.com").endswith("no headroom left"), plain


@pytest.mark.asyncio
class TestNextBestConsumeFirstKeyUsesTheAccountsOwnLine:
    """Under consume-first the panel's key reads each account against its own
    line, as the engine's ranking does. Account 2 sits at 5h 92% under a 95%
    line of its own with the sooner weekly reset; on the global 90 it read as
    over and fell behind account 3. The hysteresis is 2, so the 3 points it has
    left under its line are room enough: at the default 10 the engine's pass
    ranks it `tight`, behind account 3, and the panel follows."""

    async def test_an_account_under_its_own_line_keeps_the_soonest_reset(self):
        later = make_entry(50.0, 10.0)
        later.last_good["seven_day"]["resets_at"] = _iso_in(86400 * 5)
        snap = AccountsSnapshot(
            active_number="1",
            accounts=(
                make_account(1, active=True, entry=make_entry(99.0, 20.0)),
                with_policy(
                    make_account(2, entry=make_entry(92.0, 10.0)), threshold=95.0
                ),
                make_account(3, entry=later),
            ),
            taken_at=0.0,
        )
        settings = AutoSwitchSettings(
            threshold=90, strategy="consume-first", hysteresis_pct=2.0
        )
        assert _next_best_order(snap, "1", settings) == ["2", "3"]

class TestAFleetOverItsLinesNeverListsAPeerOverItsOwnLineOnEitherScreen:
    """Every account is over its line: "3" over its own 60% five-hour line, "2"
    over the weekly 97, the active over 90. The own line is a landing veto, so
    "3" is never ranked, however spent the rest is, and both screens agree on
    the order of the others."""

    @staticmethod
    def _entry(five_hour, five_hour_resets, seven_day, seven_day_resets):
        return UsageEntry(
            last_good={
                "five_hour": {"pct": five_hour, "resets_at": _iso_in(five_hour_resets)},
                "seven_day": {"pct": seven_day, "resets_at": _iso_in(seven_day_resets)},
            },
            fetched_at=time.time(),
            age_s=0.0,
        )

    def test_both_screens_drop_the_peer_over_its_own_line(self):
        snap = AccountsSnapshot(
            accounts=[
                make_account(1, active=True, entry=self._entry(95.0, 600, 20.0, 86400)),
                make_account(2, entry=self._entry(10.0, 7200, 98.0, 86400)),
                with_policy(
                    make_account(3, entry=self._entry(70.0, 7200, 90.0, 86400 * 3)),
                    threshold=60.0,
                ),
            ],
            active_number="1",
            taken_at=0.0,
        )
        settings = AutoSwitchSettings(
            strategy="best", threshold=90.0, weekly_threshold=97.0
        )
        ordered, *_ = tui_data.rank_switch_candidates(snap, settings, time.time(), "1")
        assert "3" not in ordered
        order = tui_data.ordered_accounts(snap, settings, time.time())
        assert order[1:] == _autoview_order(snap, "1", settings)
