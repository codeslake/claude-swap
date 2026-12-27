"""Dashboard: static account overview on top, a nested action menu below.

The accounts panel is the monitor (active account full-size, others as
one-line minis); the arrow keys drive the *menu*, not the accounts. Anything
account-targeted opens a context of its own:

- ``s`` / menu "Switch account" → :class:`SwitchScreen` — every account
  full-size, Enter switches, pops back.
- ``w`` / menu "Watch accounts" / ``cswap watch`` → :class:`WatchScreen` —
  the same full cards but read-only: a live monitor. ``s`` arms selection
  (cursor appears on the active account), Enter switches and *stays
  watching*, Esc disarms.
- "Remove account" nests into a submenu listing the accounts.

No global command palette: actions live where their context is.
"""

from __future__ import annotations

import time
from functools import partial
from typing import TYPE_CHECKING, Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, ListView, Static

from claude_swap import pin, pin_host
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.models import AccountSnapshot, AccountsSnapshot
from claude_swap.tui import data
from claude_swap.tui.widgets import AccountItem, AccountsPanel, MenuItem

if TYPE_CHECKING:
    from claude_swap.tui.app import CswapApp

FLASH_S = 1.5  # how long a just-refreshed row stays highlighted

# (label, action_id), plus the account a remove line was drawn from
MenuEntries = list[tuple[str, str] | tuple[str, str, AccountSnapshot]]

_BACK = ("← back", "back")


class DashboardScreen(Screen):
    BINDINGS = [
        Binding("s", "open_switch", "Switch accounts"),
        Binding("w", "app.open_watch", "Watch"),
        Binding("escape,left", "menu_back", "Back", show=False),
        Binding("q", "app.quit", "Quit"),
        # Power shortcuts; the menu is the discoverable path.
        Binding("g", "app.open_auto", "Auto view", show=False),
        Binding("f", "app.refresh_full", "Refresh usage", show=False),
        Binding("j", "cursor_down", show=False),
        Binding("k", "cursor_up", show=False),
    ]

    app: "CswapApp"

    def __init__(self) -> None:
        super().__init__()
        # Stack of (title, entries); depth 1 = root menu.
        self._menu_stack: list[tuple[str, MenuEntries]] = []

    def compose(self) -> ComposeResult:
        yield AccountsPanel(id="accounts-panel")
        yield Static("", id="menu-title")
        yield ListView(id="menu")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#menu", ListView).focus()
        await self._push_menu("menu", self._root_entries())
        # Rebuild on the poll the app already runs, rather than adding a timer
        # of our own: the pin row has to appear when the extra is installed
        # mid-session, and the label names the pinned account, which changes
        # from the CLI too.
        self.watch(self.app, "snapshot", lambda _s: self.refresh_root_menu())

    # -- menu plumbing --------------------------------------------------------

    async def refresh_root_menu(self) -> None:
        """Rebuild the root menu in place, if that is where the user is.

        The pin row appears only when the extra is installed, and installing
        it is something a user does WHILE the TUI is open. Building the menu
        once at mount meant the row could not appear until a restart — and a
        feature that needs a restart to become visible reads as broken.

        Only when the root is on top: rebuilding under an open submenu would
        yank the rows out from under the cursor.

        THE ROOT MENU NEEDS THE SAME PROTECTION, and for a subtler reason.
        `_render_menu` ends with `menu.index = 0`, which is correct for what
        upstream calls it for — opening a menu, or popping back to one. This
        is the only caller that re-renders a menu the user is already reading,
        so the reset became a side effect of the poll: the cursor jumped home
        every POLL_INTERVAL_S (3s) and nobody slower than one cycle could
        finish choosing.

        Fixed here rather than in `_render_menu`, whose `index = 0` the
        open/pop paths want.

        Two parts, because the entries changing and not changing need
        different handling:

          - Unchanged (the overwhelmingly common case — whether the extra is
            installed changes ~never during a session): skip the rebuild
            entirely. No rebuild, no reset, and no work.
          - Changed: restore by ACTION ID, not by index. Installing the extra
            inserts a row above `remove-menu`, so a remembered integer points
            at a different action than the one the user had selected.
        """
        if len(self._menu_stack) != 1:
            return
        entries = self._root_entries()
        if entries == self._menu_stack[0][1]:
            return
        menu = self.query_one("#menu", ListView)
        items = list(menu.query(MenuItem))
        selected = (
            items[menu.index].action_id
            if menu.index is not None and 0 <= menu.index < len(items)
            else None
        )
        self._menu_stack[0] = ("menu", entries)
        await self._render_menu()
        if selected is not None:
            for i, (_label, action_id) in enumerate(entries):
                if action_id == selected:
                    menu.index = i
                    break

    def _root_entries(self) -> MenuEntries:
        # No "Refresh" entry: every view auto-refreshes, so a menu item would
        # wrongly imply the user has to. `f` stays as a hidden escape hatch.
        cloud = pin.ask("menu_root", self.app.switcher)
        return [
            ("Switch account…", "switch"),
            ("Watch accounts", "watch"),
            ("Auto-switch view", "auto"),
            ("Add account…", "add-menu"),
            ("Disable / enable account…", "disable-menu"),
            ("Weekly cap…", "cap-menu"),
            # The package's row. Without it, only what a pin left behind.
            *([(cloud[0], "pin-menu")] if cloud else self._leftover_entries()),
            ("Remove account…", "remove-menu"),
            ("Theme…", "theme-menu"),
            ("Quit", "quit"),
        ]

    def _leftover_entries(self) -> MenuEntries:
        """The row that clears what a pin left behind, which needs no package."""
        # Either half: every unwire but a clear keeps the record, and a partial
        # clear can keep the wiring.
        if (
            pin_host.wiring_present(self.app.switcher)
            or pin._pinned_email_now(self.app.switcher) is not None
        ):
            return [("Remove the leftover pin wiring", "pin:clear")]
        return []

    def _pin_menu(self) -> tuple[str, MenuEntries]:
        """The Cloud submenu's title and rows, both the package's."""
        snap = self.app.snapshot
        rows = pin.ask(
            "menu_rows", self.app.switcher, snap.accounts if snap else ())
        if rows is None:
            rows = self._leftover_entries()
        cloud = pin.ask("menu_root", self.app.switcher)
        return cloud[1] if cloud else "cloud account", [*rows, _BACK]

    def _add_entries(self) -> MenuEntries:
        return [
            ("Sign in to another account…", "add-signin"),
            ("From current Claude Code login", "add-login"),
            ("From a setup-token / API key…", "add-token"),
            _BACK,
        ]

    def _remove_entries(self) -> MenuEntries:
        snap = self.app.snapshot
        entries: MenuEntries = [
            (
                f"{acc.number}  {f'{acc.alias} ({acc.email})' if acc.alias else acc.email}"
                + (f"  [{acc.display_tag}]" if self.app.tag_shown(acc) else ""),
                f"remove:{acc.number}",
                acc,
            )
            for acc in (snap.accounts if snap else ())
        ]
        entries.append(_BACK)
        return entries

    def _disable_entries(self) -> MenuEntries:
        """One row per account, labelled with its current state and the action
        selecting it will take (enable a disabled one, disable an active one)."""
        snap = self.app.snapshot
        entries: MenuEntries = []
        for acc in (snap.accounts if snap else ()):
            name = f"{acc.alias} ({acc.email})" if acc.alias else acc.email
            action = "→ enable" if acc.disabled else "→ disable"
            state = "  (disabled)" if acc.disabled else ""
            entries.append(
                (f"{acc.number}  {name}{state}   {action}", f"disable:{acc.number}")
            )
        entries.append(_BACK)
        return entries

    def _cap_entries(self) -> MenuEntries:
        """One row per account with the weekly cap auto-switch holds it to."""
        snap = self.app.snapshot
        entries: MenuEntries = []
        for acc in (snap.accounts if snap else ()):
            name = f"{acc.alias} ({acc.email})" if acc.alias else acc.email
            own = acc.policy.weekly_cap
            state = "none" if own is None else f"{own:g}%"
            entries.append((f"{acc.number}  {name}   {state}", f"cap:{acc.number}"))
        entries.append(_BACK)
        return entries

    @staticmethod
    def _cap_value_entries(number: str) -> MenuEntries:
        """100 is "use to exhaustion": never capped."""
        entries: MenuEntries = [("no cap (strategy's threshold)", f"set-cap:{number}:default")]
        entries += [
            (f"{pct}%", f"set-cap:{number}:{pct}") for pct in (80, 85, 90, 95, 98, 100)
        ]
        entries.append(_BACK)
        return entries

    def _theme_entries(self) -> MenuEntries:
        """dark / light / auto, with the active setting marked."""
        current = self.app._theme_name
        entries: MenuEntries = [
            (f"{'●' if name == current else ' '} {name}", f"theme:{name}")
            for name in ("dark", "light", "auto")
        ]
        entries.append(_BACK)
        return entries

    def _run_pin_op(self, op) -> None:
        """Adapt a ``(ok, message)`` operation to what _start_action expects.

        `run_action` captures stdout and `_action_done` toasts its first line
        or, on a failed ActionResult, opens the modal. So a failure PRINTS and
        raises — the raise is what routes it to the modal rather than to a
        toast the user may miss — and a success just prints.

        ClaudeSwitchError specifically: run_action catches only that and
        EOFError. A RuntimeError escaped to on_worker_state_changed and became
        a `notify(severity="error")` — MODALS [] — so the modal this
        raise exists to open never opened and the message wore a doubled
        prefix.
        """
        ok, msg = op()
        if not ok:
            # RAISE ONLY. run_action prints "Error: {e}" for a ClaudeSwitchError,
            # so printing first put the same sentence in the modal twice.
            raise ClaudeSwitchError(msg)
        print(msg)

    async def _push_menu(self, title: str, entries: MenuEntries) -> None:
        self._menu_stack.append((title, entries))
        await self._render_menu()

    async def _pop_menu(self) -> None:
        if len(self._menu_stack) > 1:
            self._menu_stack.pop()
            await self._render_menu()

    async def _render_menu(self) -> None:
        title, entries = self._menu_stack[-1]
        crumb = " › ".join(t for t, _ in self._menu_stack)
        self.query_one("#menu-title", Static).update(crumb)
        menu = self.query_one("#menu", ListView)
        await menu.clear()
        await menu.extend(
            MenuItem(label, action_id, *row, muted=(action_id == "back"))
            for label, action_id, *row in entries
        )
        menu.index = 0

    async def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, MenuItem):
            await self._dispatch(item.action_id, item.account)

    async def _dispatch(
        self, action_id: str, account: AccountSnapshot | None = None
    ) -> None:
        app = self.app
        actions: dict[str, Callable[[], None]] = {
            "switch": self.action_open_switch,
            "watch": app.action_open_watch,
            "auto": app.action_open_auto,
            "add-signin": app.action_add_signin,
            "add-login": app.action_add_current,
            "add-token": app.action_add_token,
            "quit": app.exit,
        }
        if action_id == "back":
            await self._pop_menu()
        elif action_id == "add-menu":
            await self._push_menu("add account", self._add_entries())
        elif action_id == "remove-menu":
            await self._push_menu(
                "remove account (slot order: numbers stay put)", self._remove_entries()
            )
        elif action_id.startswith("remove:"):
            app.confirm_remove(account)
        elif action_id == "theme-menu":
            await self._push_menu("theme", self._theme_entries())
        elif action_id.startswith("theme:"):
            name = action_id.split(":", 1)[1]
            app.apply_theme(name)
            app.notify(f"Theme: {name}")
            await self._pop_menu()
        elif action_id == "disable-menu":
            await self._push_menu(
                "disable / enable (slot order: numbers stay put)", self._disable_entries()
            )
        elif action_id.startswith("disable:"):
            number = action_id.split(":", 1)[1]
            app.do_toggle_disabled(number)
            await self._pop_menu()
        elif action_id == "cap-menu":
            await self._push_menu("weekly cap", self._cap_entries())
        elif action_id.startswith("cap:"):
            number = action_id.split(":", 1)[1]
            await self._push_menu(f"account {number}", self._cap_value_entries(number))
        elif action_id.startswith("set-cap:"):
            _, number, value = action_id.split(":")
            app.do_set_account_weekly_cap(number, None if value == "default" else float(value))
            await self._pop_menu()
            await self._pop_menu()
        elif action_id == "pin-menu":
            await self._push_menu(*self._pin_menu())
        elif action_id.startswith("pin:"):
            # CLEAR does not need the package, and must not: uninstalling the
            # extra is precisely when a leftover wiring has to come out. Every
            # other id is the package's to act on.
            #
            # THROUGH _start_action, like every sibling action in this file: a
            # clear waits on config locks that Claude Code holds during a
            # credential refresh, and inline it would freeze the dashboard.
            def listed(op):
                # While the record still says which: a login can carry the ids
                # of the pin that this replaces or clears.
                pin_host.accounts_pinned_here(app.switcher, clearing=True)
                return op()

            if action_id == "pin:clear":
                app._start_action(
                    "clear cloud pin",
                    partial(self._run_pin_op, partial(
                        listed, partial(pin.clear_pin, app.switcher))),
                )
            else:
                snap = app.snapshot
                try:
                    from cswap_pin import proxy

                    action = proxy.menu_action(
                        app.switcher, action_id, snap.accounts if snap else ())
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as exc:  # noqa: BLE001 (a panic is not an Exception)
                    # Scrubbed: the text comes from an optional package.
                    app.notify(pin._safe(exc))
                else:
                    if isinstance(action, str):
                        app.notify(action)
                    else:
                        title, op = action
                        app._start_action(
                            title, partial(self._run_pin_op, partial(listed, op)))
            # From the root menu (the leftover row) there is nothing to pop.
            await self._pop_menu()
        elif not action_id:
            # AN INFORMATIONAL ROW, and it says so by carrying no id at all
            # (the package's note on an account it cannot pin).
            # `actions[action_id]()` raised KeyError out of
            # on_list_view_selected and killed the dashboard — the same class
            # of failure as a raising apply_pin, one menu level up. Selecting
            # a row that says nothing should do nothing.
            #
            # NOT `elif action_id in actions`: that
            # silences every unknown id rather than the
            # one meant to be inert. Rename a key in
            # `_root_entries` and the row goes dead with
            # no exception, no notify and nothing in any
            # log. The KeyError below is what surfaces the
            # typo.
            pass
        else:
            actions[action_id]()

    # -- actions ----------------------------------------------------------------

    def action_open_switch(self) -> None:
        if not isinstance(self.app.screen, SwitchScreen):
            self.app.push_screen(SwitchScreen())

    async def action_menu_back(self) -> None:
        await self._pop_menu()

    def action_cursor_down(self) -> None:
        self.query_one("#menu", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#menu", ListView).action_cursor_up()


class AccountListScreen(Screen):
    """Shared machinery: a live ListView of full account cards, in the
    shared ranked order (``data.ordered_accounts``), active first.

    Subclasses decide what the cursor does — :class:`SwitchScreen` is
    selection-first, :class:`WatchScreen` is a monitor that can arm
    selection on demand.
    """

    app: "CswapApp"

    def __init__(self) -> None:
        super().__init__()
        self._numbers: list[str] = []
        self._stamps: dict[str, float | None] = {}

    def compose(self) -> ComposeResult:
        yield Static("", id="list-title")
        yield ListView(id="accounts")
        yield Footer()

    def on_mount(self) -> None:
        self.watch(self.app, "snapshot", self._on_snapshot)

    async def _on_snapshot(self, snap: AccountsSnapshot | None) -> None:
        if snap is None:
            return
        listview = self.query_one("#accounts", ListView)
        by_number = {acc.number: acc for acc in snap.accounts}
        # ONCE PER SNAPSHOT, not once per card per repaint. `AccountCard.render`
        # does not ask the pin itself, because `render()` is per-widget and off the
        # poll — see that class for the measurement. This is the only place that
        # knows a new snapshot has arrived, so it is where the question belongs.
        pinned_identity = pin.pinned_identity(self.app.switcher)

        def _pinned(acc) -> bool:
            return pin_host.account_is_pinned(pinned_identity, acc.email, acc.org_uuid)

        # Read before the clock: a tick that lands after it reads as no burn.
        state = data.read_engine_state(self.app.switcher.backup_dir)
        numbers = data.ordered_accounts(
            snap, self.app.auto_settings, time.time(), state=state
        )
        ordered_accounts_ = [by_number[n] for n in numbers]
        if numbers != self._numbers:
            first_build = not self._numbers
            previous_number = (  # the ACCOUNT under the cursor, not its row
                self._numbers[listview.index]
                if listview.index is not None and listview.index < len(self._numbers)
                else None
            )
            await listview.clear()
            await listview.extend(
                AccountItem(acc, cloud_pinned=_pinned(acc)) for acc in ordered_accounts_
            )
            self._numbers = numbers
            listview.index = (
                self._index_after_build(snap, first_build, previous_number)
                if numbers
                else None
            )
        else:
            for item, acc in zip(listview.query(AccountItem), ordered_accounts_):
                item.set_account(acc, cloud_pinned=_pinned(acc))
        self._flash_updated(snap, listview)

    def _index_after_build(
        self, snap: AccountsSnapshot, first_build: bool, previous_number: str | None
    ) -> int | None:
        """Where the cursor lands after the list is (re)built."""
        if first_build:
            return self._active_index(snap)
        if previous_number is not None:
            idx = self._number_index(previous_number)
            if idx is not None:
                return idx
        return 0  # the account under the cursor is gone (e.g. removed)

    def _number_index(self, number: str | None) -> int | None:
        return next((i for i, n in enumerate(self._numbers) if n == number), None)

    def _active_index(self, snap: AccountsSnapshot) -> int:
        idx = self._number_index(snap.active_number)
        return idx if idx is not None else 0

    def _flash_updated(self, snap: AccountsSnapshot, listview: ListView) -> None:
        """Briefly highlight rows whose stored measurement just advanced."""
        new_stamps = {acc.number: acc.usage.fetched_at for acc in snap.accounts}
        if self._stamps:
            changed = {
                num
                for num, ts in new_stamps.items()
                if ts is not None and ts != self._stamps.get(num)
            }
            for item in listview.query(AccountItem):
                if item.number in changed and not item.has_class("flash"):
                    item.add_class("flash")
                    self.set_timer(FLASH_S, partial(item.remove_class, "flash"))
        self._stamps = new_stamps

    def action_cursor_down(self) -> None:
        self.query_one("#accounts", ListView).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#accounts", ListView).action_cursor_up()


class SwitchScreen(AccountListScreen):
    """All accounts, full-size and alive: arrows pick, Enter switches."""

    BINDINGS = [
        # priority: outranks the focused ListView's own (hidden) enter binding
        # so "Switch" is visible in the footer; the action delegates right back
        # to the list cursor, so behavior is identical.
        Binding("enter", "select_highlighted", "Switch", priority=True),
        Binding("b", "app.switch_best", "Best pick"),
        Binding("escape,q,s", "back", "Back"),
        Binding("j", "cursor_down", show=False),
        Binding("k", "cursor_up", show=False),
    ]

    def on_mount(self) -> None:
        self.query_one("#list-title", Static).update("switch to which account?")
        self.query_one("#accounts", ListView).focus()
        super().on_mount()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        item = event.item
        if isinstance(item, AccountItem):
            self.app.do_switch(item.number)
            self.app.pop_screen()

    def action_select_highlighted(self) -> None:
        listview = self.query_one("#accounts", ListView)
        if listview.display:
            listview.action_select_cursor()

    def action_back(self) -> None:
        self.app.pop_screen()


class WatchScreen(AccountListScreen):
    """Live monitor of every account, full detail, hands-off by default.

    ``s`` arms selection (cursor appears on the active account); Enter then
    switches and stays here — you keep watching on the new account. Esc
    disarms selection first, then leaves the screen.
    """

    _WATCH_TITLE = "watching all accounts"
    _SELECT_TITLE = "switch to which account? · enter confirm · esc cancel"

    BINDINGS = [
        Binding("s", "toggle_select", "Switch"),
        Binding("enter", "select_highlighted", "Confirm", priority=True),
        Binding("f", "app.refresh_full", "Refresh", show=False),
        Binding("escape,q", "back", "Back"),
        Binding("down,j", "nav_down", show=False),
        Binding("up,k", "nav_up", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._selecting = False

    def on_mount(self) -> None:
        self.watch(self.app, "refresh_status", self._on_refresh_status)
        self.query_one("#list-title", Static).update(self._title_text())
        super().on_mount()

    def _title_text(self) -> str:
        if self._selecting:
            return self._SELECT_TITLE
        status = self.app.refresh_status
        return f"{self._WATCH_TITLE} · {status}" if status else self._WATCH_TITLE

    def _on_refresh_status(self, status: str) -> None:
        if not self._selecting:
            self.query_one("#list-title", Static).update(self._title_text())

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if action == "select_highlighted" and not self._selecting:
            return False  # hidden and inert until selection is armed
        return True

    def _index_after_build(
        self, snap: AccountsSnapshot, first_build: bool, previous_number: str | None
    ) -> int | None:
        if not self._selecting:
            return None  # monitor mode: no cursor at all
        return super()._index_after_build(snap, first_build, previous_number)

    def _set_selecting(self, on: bool) -> None:
        self._selecting = on
        listview = self.query_one("#accounts", ListView)
        title = self.query_one("#list-title", Static)
        if on:
            snap = self.app.snapshot
            if snap is not None and snap.accounts:
                listview.index = self._active_index(snap)
            listview.focus()
            title.update(self._SELECT_TITLE)
        else:
            listview.index = None
            self.set_focus(None)
            title.update(self._title_text())
        self.refresh_bindings()

    def action_toggle_select(self) -> None:
        self._set_selecting(not self._selecting)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if not self._selecting:
            return  # e.g. a stray click while just watching
        item = event.item
        if isinstance(item, AccountItem):
            self.app.do_switch(item.number)
            self._set_selecting(False)  # stay here, keep watching

    def action_select_highlighted(self) -> None:
        if self._selecting:
            self.query_one("#accounts", ListView).action_select_cursor()

    def action_back(self) -> None:
        if self._selecting:
            self._set_selecting(False)
        else:
            self.app.pop_screen()

    def action_nav_down(self) -> None:
        listview = self.query_one("#accounts", ListView)
        if self._selecting:
            listview.action_cursor_down()
        else:
            listview.scroll_down(animate=False)

    def action_nav_up(self) -> None:
        listview = self.query_one("#accounts", ListView)
        if self._selecting:
            listview.action_cursor_up()
        else:
            listview.scroll_up(animate=False)
