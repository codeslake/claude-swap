"""The pin's TUI surface: the Cloud menu, its badge, and the dispatch.

SEPARATE FROM test_tui.py ON PURPOSE. Appending classes to the
tail of that file from two independent changes conflicts even where
the content never overlaps, only the
position. A file per feature drops that collision surface to zero, and neither
change has to know what the other appended.

The shared fixtures stay where they are; this imports them.
"""

from __future__ import annotations

import contextlib
import io
import json
import threading
import time
import types

import pytest
from cswap_pin import proxy
from textual.widgets import ListView, Static

# Textual and the package load here, at collection, so whichever case runs
# first on a worker does not pay for them inside its own timing.
import claude_swap.tui.app  # noqa: F401
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.json_output import USAGE_KEYCHAIN_UNAVAILABLE, USAGE_NO_CREDENTIALS
from tests.conftest import source_tree
from tests.test_tui import (
    FakeSwitcher,
    fake_engine,  # noqa: F401 (a fixture)
    make_account,
    make_app,
    settle,
    wait_for,
)


class _Panic(BaseException):
    """What a broken Rust binding raises: not an Exception."""


async def workers_done(pilot) -> None:
    """Await every worker, then one pause for the UI updates they queued.

    `settle` without its second pause: a case that starts a real worker waits
    on that worker, and one pause is what applies what it posted.
    """
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


def use_package(monkeypatch, package) -> None:
    """Make ``package`` the one cswap finds; None is an install without it."""
    from claude_swap import pin

    def _impl():
        if package is None:
            raise ClaudeSwitchError("The cloud pin requires 'cswap-pin'")
        return package

    monkeypatch.setattr(pin, "_impl", _impl)
    monkeypatch.setattr(pin, "_live_impl", lambda: package)


def menu_rows_shown(app) -> list[tuple[str, str]]:
    """``(label, action id)`` of every row of the menu on screen."""
    from claude_swap.tui.widgets import MenuItem

    return [
        (item.query_one(Static).render().plain, item.action_id)
        for item in app.screen.query(MenuItem)
    ]


def menu_title(app) -> str:
    return app.screen.query_one("#menu-title", Static).render().plain


async def open_switch(pilot) -> None:
    """Open the switch screen without moving the cursor and pressing Enter.

    `_dispatch` is what `on_list_view_selected` awaits for that Enter, so a
    case about the screen itself starts from the same state. `push_screen` is
    not awaited there, so the one pause is what mounts it.
    """
    await pilot.app.screen._dispatch("switch")
    await pilot.pause()


@pytest.mark.asyncio
class TestThePinTuiSurface:
    async def test_the_root_menu_cursor_survives_a_poll_and_a_rebuild(
        self, tmp_path, monkeypatch
    ):
        """A poll must not steal the cursor, and a rebuild follows the action.

        POLL. The root menu is rebuilt on every snapshot so the pin row can
        appear when the extra is installed mid-session. `_render_menu` ends with
        `menu.index = 0`, which is right for opening or popping a menu and
        wrong for refreshing the one the user is already reading: the cursor
        jumped home every POLL_INTERVAL_S (3s), so anyone slower than one poll
        could not finish choosing.

        REBUILD. When the rows DO change, follow the action, not the row
        number. Installing the extra inserts `pin-menu` above `remove-menu`, so
        a remembered integer lands on a different action than the one the user
        was pointing at. The identity to preserve is the action id.
        """
        use_package(monkeypatch, None)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            from claude_swap.tui.widgets import MenuItem

            menu = app.screen.query_one("#menu", ListView)
            menu.index = 2
            assert menu.index == 2

            await app.screen.refresh_root_menu()
            assert menu.index == 2, "a poll moved the cursor"

            items = list(menu.query(MenuItem))
            assert "pin-menu" not in [it.action_id for it in items]
            target = next(
                i for i, it in enumerate(items) if it.action_id == "remove-menu"
            )
            menu.index = target

            # The extra becomes available: a row is inserted ABOVE the cursor.
            use_package(monkeypatch, proxy)
            await app.screen.refresh_root_menu()
            items = list(menu.query(MenuItem))
            assert "pin-menu" in [it.action_id for it in items]
            assert items[menu.index].action_id == "remove-menu"

    async def test_a_failing_pin_does_not_kill_the_dashboard(
        self, tmp_path, monkeypatch
    ):
        """apply_pin failing must be an error message, not a dead TUI.

        The guard above the dispatch catches `pin._impl()` but stopped one
        line short of the call that does the work, so an exception propagated
        out of on_list_view_selected and took the app down. A real trigger
        needs no injection: a plain FILE where <backup>/pin-proxy should be a
        directory makes ensure_proxy's mkdir raise FileExistsError.
        """
        from claude_swap import pin

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        # The verdict is the package's `set_pin`, which turns a raise out of
        # `apply_pin` into `(False, message)`; the fault is injected at
        # `apply_pin`, where the package sees it, not at `set_pin` itself.
        fake._account_kind = lambda _n: "oauth"
        app = make_app(fake)
        fired = []

        def _full_disk(*_a, **_k):
            fired.append("apply_pin")
            raise OSError("disk full")

        monkeypatch.setattr(proxy, "apply_pin", _full_disk)
        # `_impl` refuses on Windows before it looks for the package; the
        # module itself imports there, so hand it over and keep this case
        # running on every platform.
        use_package(monkeypatch, proxy)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            # `pin:1`, not `pin:clear`: the clear never calls `apply_pin`. It runs
            # on a worker, which `workers_done` waits for.
            await app.screen._dispatch("pin:1")
            await workers_done(pilot)
            assert fired, "the injected fault never fired"
            assert app.is_running, "a failing pin killed the dashboard"

    async def test_only_the_actionless_row_is_inert(self, tmp_path, monkeypatch):
        """A row with no action does nothing; an unknown id is still loud.

        INFORMATIONAL. A menu row may carry no action (the package's note on an
        API-key account). `actions[action_id]()` raised KeyError out of
        on_list_view_selected and took the app down: the same class as a
        raising apply_pin, one menu level up.

        AND ONLY THAT ROW IS INERT. A guard of
        `elif action_id in actions` would silence every
        unknown id: rename a key in `_root_entries`, or
        typo a new one, and the menu row goes permanently
        dead with nothing in any log. An id that is
        SUPPOSED to resolve must still be loud when it does
        not.
        """
        use_package(monkeypatch, None)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            await app.screen._dispatch("")
            assert app.is_running, "an actionless row killed the dashboard"
            with pytest.raises(KeyError):
                await app.screen._dispatch("no-such-action-id")

    async def test_the_tui_clear_also_removes_the_wiring(self, tmp_path):
        """The TUI never got the CLI's both-configs clear.

        The package unwires through its own single-path resolver, so from a
        `cswap run` terminal it cleared the session config and left
        ~/.claude.json naming a dead port. The CLI in the identical state
        clears both.
        """
        from claude_swap import pin

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        called = []

        class _Impl:
            def clear_pin(self, *_a, **_k):
                return None

            def live_remote_control_sessions(self):
                return []

        real = (pin._impl, pin.clear_wiring, pin.pinned_email)
        pin._impl = lambda: _Impl()
        pin.clear_wiring = lambda *a, **k: called.append("clear_wiring") or {}
        pin.pinned_email = lambda _sw: None
        try:
            async with app.run_test(size=(100, 32)) as pilot:
                await app.workers.wait_for_complete()
                await app.screen._dispatch("pin:clear")
                # `workers_done` WAITS FOR THE WORKER; one pause only yields the
                # loop. `pin:clear` is dispatched through `_start_action`
                # (clear_wiring takes a 9s lock and would freeze the
                # dashboard inline), so this asserted a thread's side effect
                # without waiting for the thread. Green on linux, and on
                # Windows CI it failed with `assert 'clear_wiring' in []` —
                # the scheduler, not the product.
                await workers_done(pilot)
                assert "clear_wiring" in called, (
                    "the TUI cleared the pin but left the wiring behind"
                )
                assert app.is_running
        finally:
            pin._impl, pin.clear_wiring, pin.pinned_email = real

    async def test_a_failed_pin_op_is_raised_and_a_good_one_is_a_toast(self, tmp_path):
        """Asserted on `_run_pin_op`, the seam between pin.py's verdict and the
        TUI's reporting: it prints the message (which `run_action` captures and
        `_action_done` toasts) and RAISES on failure, which is what routes a
        failure to the modal instead of a toast the user can miss. Driving the
        worker instead would assert on Textual's scheduling rather than on the
        contract.

        SET. `apply_pin` returning False must not read as success.
        """
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            screen = app.screen
            buf = io.StringIO()
            # ClaudeSwitchError specifically: run_action catches only that
            # and EOFError, so a RuntimeError escaped to the worker handler
            # and became a toast: the modal this raise exists to open never
            # opened.
            with contextlib.redirect_stdout(buf), pytest.raises(
                ClaudeSwitchError, match="no proxy is running"
            ):
                screen._run_pin_op(lambda: (False, "no proxy is running"))
            # Carried by the RAISE, not by a print: run_action renders a
            # ClaudeSwitchError as "Error: {e}", so printing it here too put
            # the same sentence in the modal twice.
            assert buf.getvalue() == "", (
                f"the message was printed as well as raised: {buf.getvalue()!r}"
            )

            # And the success path stays a plain toast, no raise.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                screen._run_pin_op(lambda: (True, "Pinned the cloud account"))
            assert "Pinned" in buf.getvalue()
            assert app.is_running

    async def test_pin_actions_run_off_the_event_loop(self, tmp_path, monkeypatch):
        """clear_wiring takes a 9s lock; inline it froze the dashboard.

        Without the fix: 9.31s frozen, no toast, no keystrokes, while
        Claude Code held .claude.json.lock — routine during a credential
        refresh. Every sibling action in this file goes through
        app._start_action; these two did not, and nothing asserted it, so the
        next edit would reintroduce the freeze silently.
        """
        use_package(monkeypatch, proxy)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        started = []
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            app._start_action = lambda label, fn, **k: started.append(label)
            await app.screen._dispatch("pin:clear")
            assert started, "pin:clear ran on the event loop"
            started.clear()
            await app.screen._dispatch("pin:1")
            assert started, "pin:<n> ran on the event loop"


class TestThePinBadgeDoesNotOverstate:
    def test_an_api_key_account_reads_as_broken_to_pin(self):
        """The badge must not paint ○ cloud with no qualifier for an account
        the pin can never use — the record can be written (a stale submenu row,
        an older cswap) while nothing is ever pinned."""
        import types

        from claude_swap.json_output import USAGE_KEYCHAIN_UNAVAILABLE
        from claude_swap.tui.widgets import pin_is_broken

        # kind says api_key while the sentinel says something innocuous —
        # exactly the divergence that let this through.
        acc = types.SimpleNamespace(
            kind="api_key",
            usage=types.SimpleNamespace(sentinel=USAGE_KEYCHAIN_UNAVAILABLE),
        )
        assert pin_is_broken(acc), "an API-key account read as pinnable"

    def test_a_daemon_that_cannot_mint_is_not_a_healthy_pin(self, tmp_path):
        """SET is not APPLYING, and the badge was lit on SET alone.

        Measured: `○ cloud` in the TUI, `pinned#1` in the
        statusline, `pin-coherence: OK` — settings, proxy.json, the daemon pid
        and the port all agreeing — while the daemon could not read the pinned
        account's credential and every request went out UNPINNED. The daemon
        had written the reason to its own log and marked its record
        `unpinnable`; nothing in this package ever read that flag, so every
        indicator the owner looks at said healthy.

        The proxy's own comment says where that ends: it "makes `cswap pin`
        report success forever while Remote Control sessions keep landing on
        the wrong account."

        This is the runtime half of `pin_is_broken`. That one asks whether the
        ACCOUNT could ever produce a bearer; this asks whether the daemon
        serving right now actually is. An account can be perfectly healthy and
        the answer still be no — a daemon started outside the macOS GUI session
        cannot reach the keychain, and it keeps serving regardless.
        """
        import json
        import types

        from claude_swap import pin

        certdir = tmp_path / "pin-proxy"
        certdir.mkdir(parents=True)
        sw = types.SimpleNamespace(backup_dir=tmp_path)

        # THE DECISION IS WHAT THIS CASE OWNS, not package resolution. Written
        # against the installed extra it returned None wherever cswap-pin is
        # absent, and `is False` failed there — green with the extra installed,
        # red without it. Stub the resolver so the three-state answer is tested
        # whether or not the extra is present.
        def _fake_read(cd):
            try:
                return json.loads((cd / "proxy.json").read_text())
            except OSError:
                return None

        real_live = pin._live_impl
        pin._live_impl = lambda: types.SimpleNamespace(read_daemon_state=_fake_read)
        try:
            # A record that says: serving, current, and CANNOT mint.
            (certdir / "proxy.json").write_text(
                json.dumps({"port": 53749, "pid": 41798, "unpinnable": True})
            )
            assert pin.pin_is_applying(sw) is False, (
                "a daemon that marked itself unable to mint the pinned token "
                "read as a healthy pin — this is the state the badge lit green on"
            )

            # Control: the same record without the flag must NOT be flagged, or
            # the badge cries wolf on every healthy machine.
            (certdir / "proxy.json").write_text(
                json.dumps({"port": 53749, "pid": 41798})
            )
            assert pin.pin_is_applying(sw) is not False, (
                "a healthy daemon read as broken — a warning that fires on the "
                "normal case is one people stop reading"
            )

            # AND NO RECORD AT ALL must not read as broken either. This is the
            # common case, not an edge: every machine between a pin being set
            # and the daemon first writing its record, and every machine
            # without the extra. Mutating the `not state` branch to False
            # survived the two assertions above — they both supply a record, so
            # neither reached it.
            (certdir / "proxy.json").unlink()
            assert pin.pin_is_applying(sw) is not False, (
                "no daemon record read as BROKEN — that lights the alarm on "
                "every machine that has not started one yet"
            )
        finally:
            pin._live_impl = real_live

    def test_the_stubbed_reader_matches_the_real_package(self):
        """The stub above is only honest while the real seam still exists.

        A fake that has drifted from the thing it stands in for passes forever
        and proves nothing. So where the extra IS installed,
        assert the function this feature calls
        is really there. Where it is not, there is nothing to drift from and
        the check is correctly silent — not skipped for convenience.
        """
        from claude_swap import pin

        impl = pin._live_impl()
        if impl is None:
            return
        assert callable(getattr(impl, "read_daemon_state", None)), (
            "cswap_pin no longer exposes read_daemon_state — pin_is_applying "
            "calls it, and the badge would silently fall back to 'healthy'"
        )


    def test_a_healthy_oauth_account_is_not_flagged(self):
        import types

        from claude_swap.tui.widgets import pin_is_broken

        acc = types.SimpleNamespace(
            kind="oauth", usage=types.SimpleNamespace(sentinel=None)
        )
        assert not pin_is_broken(acc), "a healthy account was flagged — cries wolf"


@pytest.mark.asyncio
class TestTheSwitchScreenBadgeIsResolvedOncePerSnapshot:
    """The switch screen's cards carry the ○ cloud badge, and had NO test.

    `AccountCard.render` must not ask the pin itself. `render()` is
    per-widget and off the poll — it fires on every repaint, resize and reflow
    — so N accounts cost N package resolutions per FRAME (450us each with the
    extra absent, the majority case). Steady state that is 0.15% of a 3s tick;
    a held arrow key repaints at key-repeat rate and the same work becomes
    ~13% of a core.

    Moving the question to `_on_snapshot` is only safe if the badge still
    lands on the right card, and nothing asserted that it ever did. So this
    pins BOTH halves in one trip: the badge is correct, and repainting does
    not re-ask. Either alone passes for the wrong reason — a card that never
    badges anything also never asks.
    """

    async def test_the_badge_lands_on_the_pinned_card_and_survives_repaints(
        self, tmp_path, monkeypatch
    ):
        from claude_swap.tui import dashboard as _dash
        from claude_swap.tui.widgets import AccountCard, AccountItem

        accounts = [
            make_account(1, active=True, email="one@e.com"),
            make_account(2, email="two@e.com"),
        ]
        fake = FakeSwitcher(accounts, tmp_path)

        calls = []
        # THE COMPOSITE SEAM. The badge asks `pinned_identity`: an email
        # alone lights every slot sharing that address, so stubbing an
        # email seam here leaves this case measuring nothing.
        monkeypatch.setattr(
            _dash.pin, "pinned_identity",
            lambda _sw: calls.append(1) or ("two@e.com", ""),
        )

        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            await open_switch(pilot)

            cards = {
                item.email: item.query_one(AccountCard)
                for item in app.screen.query(AccountItem)
            }
            assert set(cards) == {"one@e.com", "two@e.com"}, sorted(cards)

            badged = {e: "○ cloud" in c.render().plain for e, c in cards.items()}
            assert badged == {"one@e.com": False, "two@e.com": True}, (
                f"the badge is on the wrong card(s): {badged} — the pinned "
                f"account is two@e.com"
            )

            # NOW THE REGRESSION GUARD. Repaint every card without a new
            # snapshot: a pin asked once per render makes this
            # count grow with frames rather than with snapshots.
            before = len(calls)
            for card in cards.values():
                for _ in range(5):
                    card.render()
            assert len(calls) == before, (
                f"rendering asked the pin {len(calls) - before} more time(s); "
                f"render() is per-widget and off the poll, so this scales with "
                f"frames — a held arrow key, a resize, a reflow"
            )

    async def test_the_dashboard_panel_does_not_re_ask_the_pin_per_frame(
        self, tmp_path, monkeypatch
    ):
        """THE SIBLING WIDGET, under the
        same rule as the card. It is one
        widget rather than N, but the
        argument in `AccountCard`'s
        docstring is about WHEN `render()`
        fires: resize and reflow, not the
        3s poll. The panel watches
        `snapshot`, so
        `_resolve_and_refresh` asks once
        per snapshot and `render()` reads
        the stored answer.
        """
        from claude_swap.tui import dashboard as _dash
        from claude_swap.tui.widgets import AccountsPanel

        calls = []
        monkeypatch.setattr(
            _dash.pin, "pinned_identity",
            lambda _sw: calls.append(1) or ("one@e.com", ""),
        )
        monkeypatch.setattr(
            "claude_swap.tui.widgets.pin.pinned_identity",
            lambda _sw: calls.append(1) or ("one@e.com", ""),
        )

        fake = FakeSwitcher([make_account(1, active=True, email="one@e.com")], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            panel = app.screen.query_one(AccountsPanel)
            assert "○ cloud" in panel.render().plain, (
                "the panel does not badge the pinned account at all, so a "
                "call count of zero below would prove nothing"
            )
            before = len(calls)
            for _ in range(5):
                panel.render()
            assert len(calls) == before, (
                f"the panel asked the pin {len(calls) - before} more time(s) "
                f"across 5 repaints; render() fires on resize and reflow, not "
                f"only on the 3s poll"
            )

@pytest.mark.asyncio
class TestTheStrandedWiringIsRemovableFromTheTui:
    """`--clear` is what a user reaches for precisely when they have
    UNINSTALLED the extra, and the CLI is deliberately able to do it without
    the package. The TUI was not: the row was gated on is_available() and the
    dispatcher resolved _impl() before every pin: action, so a TUI-first user
    who uninstalled the extra had a wired config and no visible way out.
    """

    @pytest.mark.parametrize("wired, recorded", [(True, False), (False, True)])
    async def test_the_submenu_offers_the_clear_whichever_half_survived(
        self, tmp_path, monkeypatch, wired, recorded
    ):
        """A partial clear drops the record and keeps the wiring ("re-run once
        it frees up"); every unwire but a clear drops the wiring and keeps the
        record. Either one needs the row that removes it."""
        from claude_swap import paths

        use_package(monkeypatch, proxy)
        # Real files, so it holds whether cswap or the package reads them.
        cfg = tmp_path / ".claude.json"
        cfg.write_text(json.dumps({
            "env": {"HTTPS_PROXY": "http://127.0.0.1:0"},
            "_cswapPinWiredKeys": ["HTTPS_PROXY"],
        } if wired else {}))
        monkeypatch.setattr(paths, "get_global_config_path", lambda: cfg)
        monkeypatch.setattr(paths, "get_default_global_config_path", lambda: cfg)
        if recorded:
            (tmp_path / "settings.json").write_text(
                json.dumps({"remoteControl": {"pinnedEmail": "a@b.c"}}))
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await app.screen._dispatch("pin-menu")
            assert ("Clear cloud pin", "pin:clear") in menu_rows_shown(app)

    async def test_clear_reaches_pin_py_without_the_package(self, tmp_path):
        """The dispatcher resolved _impl() for EVERY pin: action, so the one
        operation still available was the one it refused."""
        from claude_swap import pin

        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        started, cleared = [], []
        real = (pin._impl, pin.clear_pin)
        pin._impl = lambda: (_ for _ in ()).throw(
            ClaudeSwitchError("The cloud pin requires 'cswap-pin'")
        )
        pin.clear_pin = lambda sw: cleared.append(sw) or (True, "Unpinned")
        try:
            async with app.run_test(size=(100, 32)) as pilot:
                await settle(pilot)
                app._start_action = lambda label, fn: (
                    started.append(label), fn()
                )[0]
                await app.screen._dispatch("pin:clear")
            assert cleared, (
                "clear never reached pin.clear_pin — the TUI refused the only "
                "pin operation that works without the package"
            )
            assert started == ["clear cloud pin"]
        finally:
            pin._impl, pin.clear_pin = real

    async def test_a_snapshot_actually_rebuilds_the_root_menu(
        self, tmp_path, monkeypatch
    ):
        """The SUBSCRIPTION, not just the method it calls.

        `refresh_root_menu` has a direct-call test, so its logic is covered,
        but that does not assert that anything FIRES it. An assertion that
        greps `on_mount`'s source for the name is satisfied by a comment:
        deleting `self.watch(self.app, "snapshot", ...)` and leaving the name
        in a comment passes it, while the pin row can no
        longer appear on a mid-session install. That is the exact behaviour the
        test names.

        So drive a snapshot through the app and assert the rebuild happened.
        """
        use_package(monkeypatch, None)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await workers_done(pilot)
            calls = []
            original = app.screen.refresh_root_menu

            async def _counted():
                calls.append(1)
                await original()

            app.screen.refresh_root_menu = _counted
            # A poll publishes a new snapshot; that is the app's own mechanism,
            # not a helper invented here.
            app.snapshot = types.SimpleNamespace(
                accounts=[make_account(1, active=True)], active_number="1",
                taken_at=time.time(),
            )
            await workers_done(pilot)
            assert calls, (
                "a snapshot did not rebuild the root menu — the pin row cannot "
                "appear on a mid-session install"
            )


@pytest.mark.asyncio
class TestAnOrphanedRecordDoesNotHideItsOwnRemoval:
    """A pin RECORD with no wiring must still show the surface that clears it.

    Only `clear_pin` ever removes `settings.json -> remoteControl`. `heal`,
    `wire_launch_env` and `--ensure` all remove the WIRING and leave the
    record — by design, because the wiring is what strands a launch and the
    record is not. So "record present, wiring gone" is not a corner case, it
    is where every one of those paths lands.
    """

    def _orphaned_record(self, monkeypatch):
        """Record present, wiring absent, package gone — what `heal` leaves."""
        from claude_swap import pin

        use_package(monkeypatch, None)
        monkeypatch.setattr(pin, "_wiring_present", lambda _sw: False)
        monkeypatch.setattr(pin, "_pinned_email_now", lambda _sw: ("c@e.com", ""))

    async def test_the_broken_package_submenu_still_offers_the_clear(
        self, tmp_path, monkeypatch
    ):
        """The row exists but dead-ends: same gate, one screen down.

        A package that stops answering between the root menu and the submenu
        leaves `clear_pin`, which needs no package, as the thing to offer.
        """
        from claude_swap.tui.widgets import MenuItem

        self._orphaned_record(monkeypatch)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            await app.screen._dispatch("pin-menu")  # awaits the submenu render
            actions = [i.action_id for i in app.screen.query(MenuItem)]
            assert "pin:clear" in actions, (
                f"the broken-package submenu dead-ends on the error string "
                f"with a removable record still on disk: {actions}"
            )

    async def test_the_pin_menu_title_says_why_slot_order_stays(self, tmp_path, monkeypatch):
        """The submenu lists accounts in slot order on purpose: you pick

        the one to pin BY its slot number, so ranking the list would move
        rows between opens. A list that keeps its order only for a
        reason states that reason in the title, not just the label.
        """
        use_package(monkeypatch, proxy)
        fake = FakeSwitcher([make_account(1, active=True)], tmp_path)
        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            await app.screen._dispatch("pin-menu")  # awaits the submenu render
            title = app.screen.query_one("#menu-title", Static).render().plain
            assert "slot order" in title
            assert "numbers stay put" in title  # states the reason, not just the label

class TestTheCloudBadgeNeedsTheOrganizationToo:
    """The badge answers "which account owns the claude.ai side", and an email
    does not identify an account here.

    Two managed slots may share one address across organizations -- the premise
    `pinned_identity` was written for. Matching on the email alone badges BOTH
    rows, and every health reading printed beside the badge (`pin_is_broken`,
    `pin_is_applying`) is then taken against whichever row matched first. A
    healthy pin renders as broken on the sibling, or a dead one renders clean.
    """

    def test_a_same_email_sibling_is_not_the_pinned_account(self):
        from claude_swap import pin

        pinned = ("shared@example.com", "org-PIN")
        assert pin.account_is_pinned(pinned, "shared@example.com", "org-PIN") is True
        assert pin.account_is_pinned(pinned, "shared@example.com", "org-OTHER") is False, (
            "an email-only comparison badges the sibling slot too, and the pin "
            "health beside it is then read from the wrong account"
        )

    def test_a_different_address_is_never_the_pinned_account(self):
        """The control: without it a predicate that returned True whenever an
        identity exists would pass the case above."""
        from claude_swap import pin

        assert pin.account_is_pinned(
            ("a@example.com", "org-1"), "b@example.com", "org-1") is False

    def test_no_pin_badges_nothing(self):
        from claude_swap import pin

        assert pin.account_is_pinned(None, "a@example.com", "org-1") is False

    def test_a_missing_org_is_compared_as_empty_not_dropped(self):
        """A roster row imported before the org fields existed carries "". It
        must still match a pin whose org is also "" -- and must NOT match one
        that has an org, which is what dropping the field would do."""
        from claude_swap import pin

        assert pin.account_is_pinned(("a@example.com", ""), "a@example.com", "") is True
        assert pin.account_is_pinned(("a@example.com", "org-1"), "a@example.com", "") is False


class TestTwoSlotsAtOneAddressLightOneBadge:
    """The behavioural half, and it is the durable one.

    The structural tripwire beside this class matches source SHAPES, and a
    matcher can be laundered: rename `AccountsPanel._pinned_identity` to
    something that does not spell a reader, then alias the address, and an
    email-only badge walks past it with the whole suite green.

    This renders instead. Two accounts at ONE address in DIFFERENT
    organizations is the entire subject of `account_is_pinned`; an email-only
    test lights both cards, and no source rewrite hides that from a reader
    counting badges. The repaint case above uses two DIFFERENT addresses, so
    it cannot see this.
    """

    @pytest.mark.asyncio
    async def test_only_the_pinned_organization_gets_the_badge(
        self, tmp_path, monkeypatch
    ):
        """Both render sites, one pilot. `AccountItem` is fed `cloud_pinned` by
        `dashboard.py`; `AccountsPanel.render` decides for itself, and a
        laundered email-only badge in the panel (the reader attribute renamed,
        the address aliased) passed the whole suite with the structural
        tripwire green, so the panel is asserted on its own."""
        from claude_swap.tui import dashboard as _dash
        from claude_swap.tui import widgets as _w
        from claude_swap.tui.widgets import AccountCard, AccountItem

        accounts = [
            make_account(1, active=True, email="shared@e.com", org_uuid="org-A"),
            make_account(2, email="shared@e.com", org_uuid="org-B"),
        ]
        fake = FakeSwitcher(accounts, tmp_path)
        monkeypatch.setattr(
            _dash.pin, "pinned_identity", lambda _sw: ("shared@e.com", "org-B"))

        app = make_app(fake)
        async with app.run_test(size=(100, 32)) as pilot:
            await app.workers.wait_for_complete()
            panel = app.screen.query_one(_w.AccountsPanel)
            panel._resolve_and_refresh()
            text = panel.render().plain
            assert text.count("○ cloud") == 1, (
                "two slots share one address across organizations and the panel "
                f"drew {text.count('○ cloud')} badges, an email-only answer "
                "lights both"
            )

            await open_switch(pilot)

            cards = [(item.number, item.query_one(AccountCard))
                     for item in app.screen.query(AccountItem)]
            assert len(cards) == 2, f"premise: expected two cards, got {cards}"
            badged = sorted(n for n, c in cards
                            if "○ cloud" in c.render().plain)
            assert badged == ["2"], (
                f"two slots share one address across organizations and the "
                f"badge landed on {badged}, an email-only answer lights both"
            )



class TestEveryBadgeSiteAsksTheSameQuestion:
    """The structural half. Three widgets each answered it by hand, and the
    third was found only after the first two were fixed -- so assert that none
    of them compares an address to a pin on its own again.
    """

    # The pin readers. A pin value is whatever one of these returns, plus
    # anything a module binds it to.
    _PIN_READERS = ("pinned_identity", "pinned_email", "_pinned_email_now")

    @classmethod
    def _pin_valued(cls, tree):
        """Names in this module that hold a pin value, aliases included.

        Seeded from the readers' own names -- `pin.pinned_identity(...)`,
        `self._pinned_identity` -- then propagated across plain assignments so
        `p = pinned_identity` does not launder it. Two passes: the widgets
        module already binds through an attribute and then re-binds locally.
        """
        import ast

        def is_pin(node):
            t = ast.unparse(node)
            return any(r in t for r in cls._PIN_READERS)

        names: set[str] = set()
        for _ in range(2):
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                src_is_pin = is_pin(node.value) or (
                    isinstance(node.value, ast.Name) and node.value.id in names)
                if not src_is_pin:
                    continue
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.add(tgt.id)
        return names, is_pin

    def test_no_tui_site_reads_a_pin_apart_from_the_predicate(self):
        """A badge site must ask `account_is_pinned`, never take the pin apart.

        Two shapes make a site answer on the address alone, and both are
        invisible to a rule about what a comparison's operands are CALLED:

        - `pinned_identity[0]` drops the org, so two slots sharing one address
          both render pinned. Subscripting a pin value is the whole offence;
          there is no correct reason for a TUI module to index one.
        - `mine = acc.email` one line above the comparison removes the `.email`
          attribute the address half was recognised by.

        So the invariant is what the code DOES to a pin value, not what it
        spells: in a TUI module a pin value may be tested for truth, stored,
        and rendered, but never indexed and never compared to anything but a
        constant. `is not None` stays legal; `== acc.email` does not.

        No exemption is needed for
        `account_is_pinned`: the sanctioned form is a
        call whose ARGUMENT is the address, with no
        comparison in it, so correct code never
        reaches this rule.
        """
        import ast
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent / "src" / "claude_swap" / "tui"
        modules = sorted(root.rglob("*.py"))
        offenders = []
        for path in modules:
            tree = source_tree(path)
            pin_names, is_pin = self._pin_valued(tree)

            def pin_valued(node):
                return is_pin(node) or (
                    isinstance(node, ast.Name) and node.id in pin_names)

            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript) and pin_valued(node.value):
                    offenders.append(
                        f"{path.name}:{node.lineno}  indexes a pin value: "
                        f"{ast.unparse(node)}")
                    continue
                if not isinstance(node, ast.Compare):
                    continue
                sides = [node.left, *node.comparators]
                if len(sides) != 2:
                    continue
                # BY WHAT THE SIDE SAYS, not by its node type. Keying on
                # `ast.Name` let `acc.email == pinned_identity[0]` through --
                # a Subscript -- which is exactly the shape a regression takes
                # once the composite is in scope.
                rendered = [ast.unparse(x) for x in sides]
                has_email = any(
                    isinstance(x, ast.Attribute) and x.attr == "email" for x in sides)
                pin_side = [i for i, x in enumerate(sides) if pin_valued(x)]
                # A pin compared to a literal is a presence test, not a match.
                against_constant = any(
                    isinstance(sides[1 - i], ast.Constant) for i in pin_side)
                if has_email or (pin_side and not against_constant):
                    offenders.append(
                        f"{path.name}:{node.lineno}  {rendered[0]} == {rendered[1]}")
        # THE CONTROL: an empty walk would pass vacuously.
        assert len(modules) > 2, "the walk found no TUI modules"
        assert any(self._pin_valued(source_tree(m))[0] for m in modules), (
            "no TUI module binds a pin value — the alias tracker matched "
            "nothing, so its half of this guard proves nothing"
        )
        assert offenders == [], (
            "a TUI site takes a pin apart instead of calling "
            "`pin.account_is_pinned`, so two slots sharing one address both "
            f"render as pinned: {offenders}"
        )


@pytest.mark.asyncio
class TestCswapDrawsWhatThePackageNames:
    """cswap knows no pin option by name: rows, ids, titles, keys and texts are
    the package's, so these stand-ins use ones cswap has never heard of."""

    def _package(self, monkeypatch, menu_action):
        use_package(monkeypatch, types.SimpleNamespace(
            menu_root=lambda _sw: ("Gadgets\u2026 off", "gadgets"),
            menu_rows=lambda _sw, accounts: [
                *((f"gadget for {a.number}", f"pin:frob-{a.number}") for a in accounts),
                ("just a note", ""),
            ],
            menu_action=menu_action,
        ))

    def _app(self, tmp_path):
        return make_app(FakeSwitcher([make_account(1, active=True)], tmp_path))

    async def test_the_menu_is_the_packages_and_its_op_runs_on_the_worker(
        self, tmp_path, monkeypatch
    ):
        asked, ran, notes = [], [], []

        def menu_action(_sw, action_id, accounts):
            asked.append((action_id, [a.number for a in accounts]))

            def op():
                ran.append(threading.get_ident())
                return True, "frobbed"

            return "frob it", op

        self._package(monkeypatch, menu_action)
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            assert ("Gadgets\u2026 off", "pin-menu") in menu_rows_shown(app)
            await app.screen._dispatch("pin-menu")
            assert menu_title(app) == "menu \u203a gadgets"
            assert menu_rows_shown(app) == [
                ("gadget for 1", "pin:frob-1"),
                ("just a note", ""),
                ("\u2190 back", "back"),
            ]
            monkeypatch.setattr(app, "notify", lambda msg, **_k: notes.append(msg))
            await app.screen._dispatch("pin:frob-1")
            await workers_done(pilot)
            assert asked == [("pin:frob-1", ["1"])]
            assert ran and ran[0] != threading.get_ident()
            assert any("frobbed" in n for n in notes), notes
            assert menu_title(app) == "menu", "the submenu was not left"

    async def test_a_pin_op_runs_inside_the_pins_frame_and_a_clear_does_not(
        self, tmp_path, monkeypatch
    ):
        from claude_swap import pin

        inside: list = []

        @contextlib.contextmanager
        def around(_switcher):
            inside.append("in")
            yield
            inside.append("out")

        monkeypatch.setattr(pin, "around_a_pin", around)
        monkeypatch.setattr(pin, "clear_pin", lambda _sw: (True, "cleared"))
        self._package(monkeypatch, lambda *_a: (
            "frob it", lambda: (inside.append("op"), (True, "frobbed"))[1]))
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            for action in ("pin:clear", "pin:frob-1"):
                await app.screen._dispatch("pin-menu")
                await app.screen._dispatch(action)
                await workers_done(pilot)
        assert inside == ["in", "op", "out"]

    async def test_a_failing_op_opens_the_modal(self, tmp_path, monkeypatch):
        from claude_swap.tui.modals import OutputModal

        self._package(
            monkeypatch, lambda *_a: ("frob it", lambda: (False, "no gadget")))
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await app.screen._dispatch("pin-menu")
            await app.screen._dispatch("pin:frob-1")
            await workers_done(pilot)
            assert isinstance(app.screen, OutputModal)

    @pytest.mark.parametrize("answer, shown", [
        ("that gadget is gone", "that gadget is gone"),
        (RuntimeError("broke at http://u:secret@h"), "broke at http://***@h"),
        (_Panic("panicked at http://u:secret@h"), "panicked at http://***@h"),
    ])
    async def test_a_notice_or_a_raise_is_a_toast_and_starts_nothing(
        self, tmp_path, monkeypatch, answer, shown
    ):
        def menu_action(*_a):
            if isinstance(answer, BaseException):
                raise answer
            return answer

        self._package(monkeypatch, menu_action)
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            notes, started = [], []
            monkeypatch.setattr(app, "notify", lambda msg, **_k: notes.append(msg))
            monkeypatch.setattr(app, "_start_action", lambda *a, **_k: started.append(a))
            await app.screen._dispatch("pin-menu")
            await app.screen._dispatch("pin:frob-1")
            assert (notes, started) == ([shown], [])
            assert menu_title(app) == "menu"

    async def test_the_auto_view_binds_draws_and_flips_the_packages_switches(
        self, tmp_path, monkeypatch, fake_engine
    ):
        from textual.widgets import RichLog
        from textual.widgets._footer import FooterKey

        from claude_swap.tui.autoview import AutoScreen

        on = {"gizmo": False}
        asked = []

        def flip_gizmo():
            on["gizmo"] = not on["gizmo"]
            return f"gizmo turned {'on' if on['gizmo'] else 'off'}"

        def broken():
            raise RuntimeError("Could not save zap: http://u:secret@h")

        def view_switches(_sw, strategy):
            asked.append(strategy)
            return [
                ("g", "Gizmo", "end",
                 f"gizmo {'on' if on['gizmo'] else 'off'}", flip_gizmo),
                ("z", "Zap", "strategy", "zap idle", broken),
                # cswap binds `t` itself
                ("t", "Taken", "end", "taken", broken),
            ]

        use_package(monkeypatch, types.SimpleNamespace(view_switches=view_switches))
        app = self._app(tmp_path)
        async with app.run_test(size=(200, 40)) as pilot:
            await settle(pilot)
            await app.push_screen(AutoScreen())
            await settle(pilot)
            screen = app.screen
            assert set(asked) == {"consume-first"}
            await wait_for(
                pilot,
                lambda: [k.description for k in screen.query(FooterKey)],
                [
                    "Go live / dry-run", "Threshold", "Strategy", "Zap",
                    "Gizmo", "Back", "Theme",
                ],
            )
            summary = screen.query_one("#auto-summary", Static)
            assert (" \u00b7 consume-first \u00b7 zap idle \u00b7 poll every 60s"
                    " \u00b7 gizmo off \u00b7 taken") in summary.render().plain
            log = screen.query_one("#event-log", RichLog)
            await pilot.press("g")
            assert on == {"gizmo": True}
            assert "gizmo on" in summary.render().plain
            assert any("gizmo turned on" in line.text for line in log.lines)
            notes = []
            monkeypatch.setattr(
                screen, "notify", lambda msg, **kw: notes.append((msg, kw)))
            await pilot.press("z")
            assert notes == [("Could not save zap: http://***@h",
                              {"severity": "warning"})]
            await pilot.press("t")
            assert screen._adjusting, "the package took over a key cswap binds"

    async def test_the_auto_views_keys_follow_the_switches_each_redraw_shows(
        self, tmp_path, monkeypatch, fake_engine
    ):
        from textual.widgets._footer import FooterKey

        from claude_swap.settings import set_setting
        from claude_swap.tui.autoview import AutoScreen

        set_setting(tmp_path, "autoswitch.strategy", "dynamic")
        use_package(monkeypatch, None)
        app = self._app(tmp_path)
        async with app.run_test(size=(200, 40)) as pilot:
            await settle(pilot)
            await app.push_screen(AutoScreen())
            await settle(pilot)
            screen = app.screen
            summary = screen.query_one("#auto-summary", Static)

            def footer():
                return [k.description for k in screen.query(FooterKey)]

            async def redraw(status, keys):
                app.refresh_status = status
                await wait_for(pilot, footer, keys)

            own = ["Go live / dry-run", "Threshold", "Strategy", "Back", "Theme"]
            await redraw("one", own)

            use_package(monkeypatch, proxy)
            await redraw("two", [
                "Go live / dry-run", "Threshold", "Strategy", "Cache-aware",
                "Desktop follows", "Connectors follow pin", "Back", "Theme",
            ])
            assert "cache-aware off" in summary.render().plain

            bound = screen._bindings
            await pilot.press("c")
            assert "cache-aware on" in summary.render().plain
            app.refresh_status = "three"
            assert "three" in summary.render().plain
            assert screen._bindings is bound, "an unchanged offer was rebound"

            use_package(monkeypatch, None)
            await redraw("four", own)
            assert not {"c", "d", "o"} & set(screen.active_bindings)
            assert "cache-aware" not in summary.render().plain


def _no_package():
    return None


def _a_package_without_the_names():
    return types.SimpleNamespace()


def _a_raising_package(error=RuntimeError):
    def boom(*_a):
        raise error("broken")

    return types.SimpleNamespace(
        menu_root=boom, menu_rows=boom, menu_action=boom, view_switches=boom)


def _a_panicking_package():
    return _a_raising_package(_Panic)


UNUSABLE = pytest.mark.parametrize("package", [
    _no_package, _a_package_without_the_names, _a_raising_package,
    _a_panicking_package])

LEFTOVER = ("Remove the leftover pin wiring", "pin:clear")


@pytest.mark.asyncio
class TestWithoutThePackagesSurface:
    """No package, one too old to have the names, or one that raises or panics."""

    def _state(self, monkeypatch, package, *, wired=False, recorded=False):
        from claude_swap import pin

        use_package(monkeypatch, package())
        monkeypatch.setattr(pin, "_wiring_present", lambda _sw: wired)
        monkeypatch.setattr(
            pin, "_pinned_email_now",
            lambda _sw: ("c@e.com", "") if recorded else None)

    def _app(self, tmp_path):
        return make_app(FakeSwitcher([make_account(1, active=True)], tmp_path))

    @UNUSABLE
    async def test_a_clean_host_has_no_cloud_row(self, tmp_path, monkeypatch, package):
        self._state(monkeypatch, package)
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            ids = [aid for _label, aid in menu_rows_shown(app)]
            assert not [i for i in ids if i.startswith("pin")], ids

    @UNUSABLE
    @pytest.mark.parametrize("wired, recorded", [(True, False), (False, True)])
    async def test_what_is_left_has_one_row_that_clears_it(
        self, tmp_path, monkeypatch, package, wired, recorded
    ):
        from claude_swap import pin

        self._state(monkeypatch, package, wired=wired, recorded=recorded)
        cleared = []
        monkeypatch.setattr(
            pin, "clear_pin", lambda sw: cleared.append(sw) or (True, "Unpinned"))
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            rows = menu_rows_shown(app)
            assert [r for r in rows if r[1].startswith("pin")] == [LEFTOVER], rows
            await app.screen._dispatch("pin:clear")
            await workers_done(pilot)
            assert cleared == [app.switcher]
            assert menu_title(app) == "menu"

    async def test_a_receipt_over_a_proxy_of_the_users_own_has_no_row(
        self, tmp_path, temp_home, monkeypatch
    ):
        """The wiring was removed by hand and its receipt stayed: nothing of
        the pin's is left in the config to offer to clear."""
        from claude_swap import paths, pin

        use_package(monkeypatch, None)
        cfg = paths.get_global_config_path()
        cfg.write_text(json.dumps(
            {"env": {"HTTPS_PROXY": "http://mine.example.com:8080"}}))
        receipt = pin._ledger_path(cfg)
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"_cswapPinWiredKeys": ["HTTPS_PROXY"]}))
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            rows = menu_rows_shown(app)
            assert not [r for r in rows if r[1].startswith("pin")], rows

    async def test_a_package_that_panics_at_import_leaves_the_clear_row(
        self, tmp_path, monkeypatch
    ):
        from claude_swap import pin

        def _impl():
            raise _Panic("the binding panicked")

        monkeypatch.setattr(pin, "_impl", _impl)
        monkeypatch.setattr(pin, "_wiring_present", lambda _sw: True)
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            rows = menu_rows_shown(app)
            assert [r for r in rows if r[1].startswith("pin")] == [LEFTOVER], rows

    async def test_a_submenu_that_cannot_be_asked_still_offers_the_clear(
        self, tmp_path, monkeypatch
    ):
        package = types.SimpleNamespace(menu_root=lambda _sw: ("Cloud", "cloud"))
        self._state(monkeypatch, lambda: package, wired=True)
        app = self._app(tmp_path)
        async with app.run_test(size=(100, 32)) as pilot:
            await settle(pilot)
            await app.screen._dispatch("pin-menu")
            assert menu_title(app) == "menu \u203a cloud"
            assert menu_rows_shown(app) == [LEFTOVER, ("\u2190 back", "back")]

    @UNUSABLE
    async def test_the_auto_view_mounts_with_no_switch(
        self, tmp_path, monkeypatch, fake_engine, package
    ):
        from claude_swap.settings import set_setting
        from claude_swap.tui.autoview import AutoScreen

        set_setting(tmp_path, "autoswitch.strategy", "dynamic")
        self._state(monkeypatch, package)
        app = self._app(tmp_path)
        async with app.run_test(size=(200, 40)) as pilot:
            await settle(pilot)
            await app.push_screen(AutoScreen())
            await settle(pilot)
            screen = app.screen
            assert not {"c", "d", "o"} & set(screen.active_bindings)
            summary = screen.query_one("#auto-summary", Static).render().plain
            assert "dynamic" in summary
            for text in ("cache-aware", "desktop follows", "connectors follow pin"):
                assert text not in summary
