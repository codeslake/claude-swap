"""What each login state is answered with, one row a state.

Slots 1, 3, 5 and 7 are managed and the pin is on slot 1, so a pinned config
names slot 1 whoever is signed in. ``login(n, g)`` is account n's login of
generation g: generation 1 is the one the slot's backup holds, and a later one
is what a renewal leaves. A changed value in a row is a changed behaviour.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from types import SimpleNamespace
from typing import Callable, NamedTuple

import pytest

from claude_swap import macos_keychain, oauth, pin, session, signin, subscription
from claude_swap import switcher as switcher_mod
from claude_swap import transfer
from claude_swap.autoswitch import AutoSwitchEngine
from claude_swap.credentials import CredentialStore
from claude_swap.models import Platform
from claude_swap.paths import get_credentials_path
from claude_swap.settings import AutoSwitchSettings
from claude_swap.switcher import ClaudeAccountSwitcher
from claude_swap.usage_store import FetchRecord

SLOTS = ("1", "3", "5", "7")
FAR = 99_999_999_000_000
PAST = 1_000_000


def identity(n) -> dict:
    return {
        "emailAddress": f"s{n}@example.com",
        "accountUuid": f"uuid-{n}",
        "organizationUuid": f"org-{n}",
        "organizationName": f"Org {n}",
    }


def email(n) -> str:
    return identity(n)["emailAddress"]


def login(n, g=1, *, expires=FAR, ids=None, stamp=None) -> str:
    """``stamp`` dates the sign-in as slot ``stamp``'s; ``ids`` are the account
    ids written into the login."""
    payload = {
        "accessToken": f"at-{n}-{g}",
        "refreshToken": f"rt-{n}-{g}",
        "expiresAt": expires + g,
    }
    if ids:
        payload |= {"accountUuid": f"uuid-{ids}", "organizationUuid": f"org-{ids}"}
    if stamp:
        payload["refreshTokenExpiresAt"] = 5_000_000_000_000 + 100_000 * int(stamp)
    return json.dumps({"claudeAiOauth": payload})


EMPTIED = json.dumps({"claudeAiOauth": {"accessToken": "", "refreshToken": ""}})
MCP = {"mcpOAuth": {"server": {"accessToken": "mcp-token"}}}
SETUP_TOKEN = {"claudeAiOauth": {"accessToken": "setup-token-5"}}


def short(credentials: str | None) -> str:
    """The refresh token, else the access token, else what the text shows."""
    if not credentials:
        return ""
    held = json.loads(credentials).get("claudeAiOauth")
    if held is None:
        return "mcp only"
    return held.get("refreshToken") or held.get("accessToken") or "emptied"


class Server:
    """Every request the code can send, counted. ``mode`` is "names" (the
    profile endpoint names the token's account), "silent", or "401"."""

    def __init__(self, monkeypatch, mode: str):
        self.mode = mode
        self.requests: list[str] = []
        for target, name, answer in (
            (oauth, "fetch_oauth_profile", self.profile),
            (oauth, "probe_oauth_profile_live", lambda *a, **k: None),
            (oauth, "try_fetch_usage_for_account", self.usage),
            (oauth, "try_refresh_oauth_credentials",
             lambda *a, **k: oauth.RefreshOutcome(None, "transient")),
            (oauth, "fetch_policy_limits", lambda *a, **k: None),
            (subscription, "fetch_plan", lambda *a, **k: subscription.PlanFetch()),
        ):
            monkeypatch.setattr(target, name, self._counted(name, answer))

    def _counted(self, name: str, answer: Callable) -> Callable:
        def request(*args, **kwargs):
            self.requests.append(name)
            return answer(*args, **kwargs)

        return request

    def profile(self, token, *args, **kwargs):
        if self.mode != "names":
            return None
        n = token.split("-")[1]
        return {
            "uuid": f"uuid-{n}",
            "email": email(n),
            "organizationUuid": f"org-{n}",
        }

    def usage(self, *args, **kwargs):
        return oauth.UsageOutcome(None, "http-401" if self.mode == "401" else None)


class Row(NamedTuple):
    state: str
    config: str             # "pin", or the slot the config names
    live: str | None        # the live store's text
    backups: dict           # slot -> text, where not login(slot)
    server: str
    recorded: str | None
    lock: str               # the locks the asking path takes itself
    ask: Callable           # (world) -> what the state's question answers
    answer: object
    identity: str | None    # _live_login_identity(ask_server=False)
    active: str | None      # current_account_number()
    shown: str              # the slots _live_login_is_shown says yes for
    mac: bool = False
    change: Callable | None = None   # (world, switcher): once, after the writes
    each: Callable | None = None     # (world, switcher): every new switcher


class World:
    def __init__(self, row: Row, monkeypatch, temp_home):
        self.row, self.monkeypatch, self.temp_home = row, monkeypatch, temp_home
        self.server = Server(monkeypatch, row.server)
        # The optional package is not asked: these are cswap's own answers.
        monkeypatch.setattr(pin, "_impl", self._no_package)

        s = self._bare()
        s._setup_directories()
        s._init_sequence_file()
        data = s._get_sequence_data()
        data["activeAccountNumber"] = row.recorded and int(row.recorded)
        for n in SLOTS:
            account = identity(n)
            data["accounts"][n] = {
                "email": account["emailAddress"],
                "uuid": account["accountUuid"],
                "organizationUuid": account["organizationUuid"],
                "organizationName": account["organizationName"],
            }
            data["sequence"].append(int(n))
        s._write_json(s.sequence_file, data)
        for n in SLOTS:
            s._write_account_credentials(n, email(n), row.backups.get(n, login(n)))
            s._write_account_config(
                n, email(n), json.dumps({"oauthAccount": identity(n)}))
        named = "1" if row.config == "pin" else row.config
        s._get_claude_config_path().write_text(
            json.dumps({"oauthAccount": identity(named)}), encoding="utf-8")
        folder = s.backup_dir / "pin-proxy"
        folder.mkdir()
        (folder / "pin-identity.json").write_text(json.dumps(identity("1")))
        record = {"pinnedEmail": email("1"), "pinnedOrganizationUuid": "org-1"}
        (s.backup_dir / "settings.json").write_text(
            json.dumps({"remoteControl": record}))
        if row.live is not None:
            s._write_credentials(row.live)
        if row.change:
            row.change(self, s)
        self.before = self.switcher()._read_credentials()

    @staticmethod
    def _no_package():
        raise ImportError("no pin package")

    def _bare(self) -> ClaudeAccountSwitcher:
        s = ClaudeAccountSwitcher()
        # The row's platform, whichever one the suite runs on.
        s.platform = Platform.MACOS if self.row.mac else Platform.LINUX
        return s

    def switcher(self) -> ClaudeAccountSwitcher:
        """A new process: nothing remembered but what the files hold."""
        s = self._bare()
        if self.row.each:
            self.row.each(self, s)
        return s

    def backup(self, n: str) -> str:
        s = self.switcher()
        held = s._get_sequence_data()["accounts"][n]["email"]
        return short(s._read_account_credentials(n, held))

    def aside(self) -> list[str]:
        s = self.switcher()
        return sorted(
            s._store._read_unclaimed_credential(entry)[0]
            for entry in s.list_unclaimed_credentials())

    def after(self, **answer) -> dict:
        """What a write left behind, beside its own ``answer``."""
        live = self.switcher()._read_credentials()
        return answer | {
            "live": "untouched" if live == self.before else live,
            "aside": self.aside(),
        }


def slot_of(named) -> str | None:
    return named and named[0].split("@")[0][1:]


def beside(world: World) -> tuple:
    """(identity, active, shown), each from a process of its own."""
    held = slot_of(world.switcher()._live_login_identity(ask_server=False))
    active = world.switcher().current_account_number()
    s = world.switcher()
    data, live = s._get_sequence_data(), s._read_credentials() or ""
    shown = "".join(n for n in SLOTS if s._live_login_is_shown(data, n, live))
    return held, active, shown


# -- the questions ------------------------------------------------------------


def outcome(result: dict) -> str:
    """A switch result as one value."""
    if not result["switched"]:
        return f"{result['reason']} on {(result['from'] or {}).get('number')}"
    return f"{(result['from'] or {}).get('number')} to {result['to']['number']}"


def switch_to(n):
    def ask(world):
        result = world.switcher().switch_to(n, json_output=True)
        return world.after(
            switch=outcome(result), **{f"slot_{n}": world.backup(n)})

    return ask


def and_recorded(ask):
    """``ask``'s answer, with the slot the list records after it."""
    def then(world):
        answer = ask(world)
        data = world.switcher()._get_sequence_data()
        return answer | {"recorded": data["activeAccountNumber"]}

    return then


def tick_then_switch(world):
    events: list = []
    engine = AutoSwitchEngine(world.switcher(), AutoSwitchSettings(), events.append)
    ticked = engine.tick().name
    polled = [e.active for e in events if type(e).__name__ == "PollEvent"]
    after_tick = world.after()["live"]
    result = world.switcher().switch(json_output=True)
    return world.after(
        tick=ticked,
        tick_active=polled[0]["number"] if polled and polled[0] else None,
        live_after_tick=after_tick,
        switch=outcome(result),
        slot_5=world.backup("5"),
    )


def gate(n):
    def ask(world):
        s = world.switcher()
        result = s.consume_backup_grant(n, email(n), login(n))
        return world.after(
            gate=result.error,
            spent=world.server.requests.count("try_refresh_oauth_credentials"),
        )

    return ask


def run_5(world):
    launched: list[str] = []
    s = world.switcher()
    with world.monkeypatch.context() as patched:
        patched.setattr(session.shutil, "which", lambda name: name)
        patched.setattr(
            session.SessionManager, "setup_session",
            lambda self, *a, **k: (s.backup_dir / "profile", "5", email("5")))

        def fake_exec(self, claude_bin, claude_args, env):
            launched.append(
                "a session" if "CLAUDE_CONFIG_DIR" in env else "plain claude")
            raise SystemExit(0)

        patched.setattr(session.SessionManager, "_exec", fake_exec)
        with pytest.raises(SystemExit):
            session.SessionManager(s).run("5", [])
    return world.after(run=launched[0])


def locked_commands(world):
    named = outcome(world.switcher().switch_to("5", json_output=True))
    run = run_5(world)["run"]
    result = world.switcher().switch(json_output=True)
    return world.after(switch_5=named, run_5=run, switch=outcome(result))


def list_active(world):
    return world.switcher().list_accounts(json_output=True)["activeAccountNumber"]


def seen_export_clear(world):
    s = world.switcher()
    s.list_accounts(json_output=True)
    seen = str(s.backup_dir) in switcher_mod._SEEN_LIVE
    path = world.temp_home / "export.json"
    transfer.export_accounts(world.switcher(), str(path))
    exported = {
        a["number"]: short(json.dumps(a["credentials"]))
        for a in json.loads(path.read_text())["accounts"]
    }
    s = world.switcher()
    pin.clear_pin(s)
    config = json.loads(s._get_claude_config_path().read_text())
    return world.after(
        seen_live=seen,
        exported_5=exported[5],
        named_after_clear=slot_of((config["oauthAccount"]["emailAddress"],)),
    )


def sign_in_as(n):
    def ask(world):
        result = signin.SignIn(
            email=email(n), organization_uuid=f"org-{n}",
            organization_name=f"Org {n}", account_uuid=f"uuid-{n}",
            credentials=login(n, 9),
            config=json.dumps({"oauthAccount": identity(n)}))
        world.monkeypatch.setattr(signin, "run", lambda *a, **k: result)
        # With a browser no code is pasted, so a test's closed input does not
        # matter.
        world.switcher().login_account(open_browser=True)
        return world.after(**{f"slot_{n}": world.backup(n)})

    return ask


def export_all(world):
    path = world.temp_home / "export.json"
    transfer.export_accounts(world.switcher(), str(path))
    return world.after(exported={
        str(a["number"]): short(json.dumps(a["credentials"]))
        for a in json.loads(path.read_text())["accounts"]
    }["5"])


def adopt_into_5(world):
    adopted = world.switcher()._adopt_stashed_login_for_slot("5", email("5"))
    return world.after(adopted=adopted, slot_5=world.backup("5"))


def restore_5(world):
    result = world.switcher()._settle_login_restore()
    return world.after(restore=result.name, slot_5=world.backup("5"))


def barred_5(world):
    s = world.switcher()
    stored = s._read_account_credentials("5", email("5"))
    return s._engine_quarantined("5", oauth.credential_fingerprint(stored))


def add(slot):
    def ask(world):
        world.switcher().add_account()
        data = world.switcher()._get_sequence_data()
        return world.after(
            slots="".join(sorted(data["accounts"])),
            stored=world.backup(slot),
            recorded=data["activeAccountNumber"],
        )

    return ask


def serve_the_file(world):
    return short(world.switcher()._read_credentials())


def remove_1(world):
    world.switcher().remove_account("1", assume_yes=True)
    listed = world.switcher().backup_dir / "pin-accounts.json"
    return world.after(listed=json.loads(listed.read_text()))


def daemons_mint(world):
    """The pin daemon mints from the backup only where its slot is not the live
    login: the record names another, or ``current_account_number`` does."""
    s = world.switcher()
    recorded = s._get_sequence_data()["activeAccountNumber"]
    live = recorded in (None, 1) and s.current_account_number() == "1"
    return gate("1")(world) | {"the_pin_is_live": live}


def identity_only(world):
    return world.switcher()._live_identity_matches(email("3"), "org-3")


def asked_for_identity(world):
    s = world.switcher()
    del world.server.requests[:]
    named = slot_of(s._live_login_identity())
    return {"identity": named, "requests": len(world.server.requests)}


# -- what some states set up beside the row -----------------------------------


def lock_the_keychain(world, s):
    def locked(*args, **kwargs):
        raise macos_keychain.KeychainError("locked")

    for name in ("get_password", "set_password", "delete_password"):
        world.monkeypatch.setattr(macos_keychain, name, locked)
    get_credentials_path().write_text(login("5", 2))


def slot_5_is_struck(world, s):
    s._usage_store.record(
        {"5": FetchRecord(
            error="invalid_grant",
            struck_fp=oauth.credential_fingerprint(
                s._read_account_credentials("5", email("5"))))},
        {"5": (email("5"), "org-5")},
    )


PARKED = login("5", 3, stamp="5", ids="3")   # slot 5's stamp, slot 3's ids


def stash_a_login_with_3s_ids(world, s):
    slot_5_is_struck(world, s)
    s._store._write_unclaimed_credential(PARKED, {
        "reason": "unowned-live-login",
        "configSlot": "5",
        "fingerprint": oauth.credential_fingerprint(PARKED),
    })


def saw_5_live_then_signed_in_as_3(world, s):
    stored = s._read_account_credentials("5", email("5"))
    s._write_credentials(login("5"))
    s._write_account_credentials("5", email("5"), login("5"))
    s._build_accounts_info()
    s._write_account_credentials("5", email("5"), stored)
    s._write_credentials(login("3"))
    an_hour_ago = time.time() - 3600
    os.utime(get_credentials_path(), (an_hour_ago, an_hour_ago))


def conflict_on_5(world, s):
    (s.backup_dir / "autoswitch_state.json").write_text(json.dumps({
        "quarantine": {"5": {
            "email": email("5"),
            "organizationUuid": "org-5",
            "reason": "identity-conflict",
            "refreshTokenFingerprint": "an-earlier-login",
        }},
    }))


def file_beside_a_blank_item(world, s):
    get_credentials_path().write_text(login("3", 2))


def a_lookup_ruled_3_out(world, s):
    """One usage pass where the server named slot 7 for this login, and the
    files put back as the row has them. The process remembers the verdict."""
    live = world.row.live
    stored = s._read_account_credentials("7", email("7"))
    with world.monkeypatch.context() as patched:
        patched.setattr(
            oauth, "fetch_oauth_profile",
            lambda token: {
                "uuid": "uuid-7", "email": email("7"),
                "organizationUuid": "org-7"})
        s._resync_rotated_backup("3", email("3"), "org-3", live)
    s._write_account_credentials("7", email("7"), stored)
    s._write_credentials(live)
    assert s._confirmed_foreign(
        "3", email("3"), oauth.credential_fingerprint(live))


def backup_7_unreadable(world, s):
    path = next(s.credentials_dir.glob("*-7-*.enc"))
    path.unlink()
    path.mkdir()


def slot_1_has_no_uuid(world, s):
    data = s._get_sequence_data()
    data["accounts"]["1"]["uuid"] = ""
    s._write_json(s.sequence_file, data)


def no_pin_folder(world, s):
    shutil.rmtree(s.backup_dir / "pin-proxy")


# -- the states ---------------------------------------------------------------

RENEWED = login("5", 2)                       # undated: nothing places it
RENEWED_DATED = login("5", 2, stamp="5")      # the stamp places it
OLDER_5 = {"5": login("5")}
EXPIRED = login("5", 2, expires=PAST + 1000)

DAILY = Row(
    "daily: renewed by Claude Code, dated, the server answering",
    "pin", login("5", 2, stamp="5"), {"5": login("5", stamp="5")},
    "names", "5", "none",
    list_active, 5,
    identity="5", active="5", shown="5",
)

ROWS = [
    DAILY,
    Row("01 switch to the slot in use",
        "pin", RENEWED, OLDER_5, "silent", "5", "none",
        switch_to("5"),
        {"switch": "already-active on 5", "slot_5": "rt-5-1",
         "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("02 tick, then switch, with an expired access token",
        "pin", EXPIRED, {"5": login("5", expires=PAST)}, "401", "5", "none",
        tick_then_switch,
        {"tick": "NO_ACTION", "tick_active": 5, "live_after_tick": "untouched",
         "switch": "5 to 7", "slot_5": "rt-5-1",
         "live": login("7"), "aside": [EXPIRED]},
        identity="5", active="5", shown=""),
    Row("03 the consume gate for the recorded slot",
        "pin", RENEWED, OLDER_5, "silent", "5", "roster",
        gate("5"),
        {"gate": "live-store-current", "spent": 0, "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("04 run the recorded slot",
        "pin", RENEWED, OLDER_5, "silent", "5", "none",
        run_5,
        {"run": "plain claude", "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("05 locked Keychain, the file covers it",
        "pin", None, OLDER_5, "silent", "5", "none",
        locked_commands,
        {"switch_5": "already-active on 5", "run_5": "plain claude",
         "switch": "no-valid-target on 5", "live": "untouched", "aside": []},
        identity="5", active="5", shown="",
        mac=True, change=lock_the_keychain),
    Row("06 a setup token beside MCP sign-ins",
        "pin", json.dumps(SETUP_TOKEN | MCP), {"5": json.dumps(SETUP_TOKEN)},
        "silent", "5", "none",
        list_active, 5,
        identity="5", active="5", shown="5"),
    Row("07 MCP sign-ins only",
        "pin", json.dumps(MCP), {}, "silent", "5", "none",
        list_active, 5,
        identity="5", active="5", shown=""),
    Row("08 both tokens empty: seen live, export, clear",
        "pin", EMPTIED, {}, "silent", "5", "none",
        seen_export_clear,
        {"seen_live": False, "exported_5": "rt-5-1", "named_after_clear": "1",
         "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("09 both tokens empty, sign in as the recorded slot",
        "pin", EMPTIED, {}, "silent", "5", "all",
        sign_in_as("5"),
        {"slot_5": "rt-5-9", "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("10 no login at all, export",
        "pin", None, {}, "silent", "5", "none",
        export_all,
        {"exported": "rt-5-1", "live": "untouched", "aside": []},
        identity="5", active="5", shown=""),
    Row("11 adopt a stashed login carrying another's ids",
        "pin", login("5", stamp="5"), {"5": login("5", stamp="5")},
        "silent", "5", "roster",
        adopt_into_5,
        {"adopted": False, "slot_5": "rt-5-1", "live": "untouched",
         "aside": [PARKED]},
        identity="5", active="5", shown="5",
        change=stash_a_login_with_3s_ids),
    Row("12 restore a backup carrying another's ids",
        "pin", None, {"5": login("5", ids="7")}, "names", "5", "roster",
        restore_5,
        {"restore": "NONE", "slot_5": "rt-5-1", "live": "untouched",
         "aside": []},
        identity="3", active="3", shown="3",
        change=saw_5_live_then_signed_in_as_3),
    Row("13 a conflict record over the slot's own login, no engine",
        "pin", login("5"), {"5": login("5", ids="5")}, "silent", "5", "none",
        barred_5, False,
        identity="5", active="5", shown="5",
        change=conflict_on_5),
    Row("14 add after a new sign-in as a managed account",
        "pin", login("3", 9), {}, "names", "5", "roster",
        add("3"),
        {"slots": "1357", "stored": "rt-3-9", "recorded": 3,
         "live": "untouched", "aside": []},
        identity="5", active="3", shown=""),
    Row("15 add after a new sign-in as a new account",
        "pin", login("9"), {}, "names", "5", "roster",
        add("8"),
        {"slots": "13578", "stored": "rt-9-1", "recorded": 8,
         "live": "untouched", "aside": []},
        identity="5", active=None, shown=""),
    Row("16 the config names the new sign-in",
        "3", login("3", 2), {}, "silent", "5", "none",
        list_active, 3,
        identity="3", active="3", shown="1357"),
    Row("17 a login in the file beside a blank undated item",
        "3", EMPTIED, {"5": login("5", expires=FAR + 1000)},
        "silent", "5", "in the read",
        serve_the_file, "rt-3-2",
        identity="3", active="3", shown="1357",
        mac=True, change=file_beside_a_blank_item),
    Row("18 the stamp fits a slot a lookup ruled out",
        "pin", login("3", 2, stamp="3"), {"3": login("3", stamp="3")},
        "silent", "5", "none",
        list_active, 5,
        identity="5", active="5", shown="",
        each=a_lookup_ruled_3_out),
    Row("19 renewed and dated, another backup unreadable",
        "pin", login("5", 2, stamp="5"), {"5": login("5", stamp="5")},
        "silent", "5", "none",
        list_active, 5,
        identity="5", active="5", shown="5",
        change=backup_7_unreadable),
    Row("20 remove a pinned row without a uuid",
        "pin", login("5"), {}, "silent", "5", "roster",
        remove_1,
        {"listed": [["uuid-1", "org-1"]], "live": "untouched", "aside": []},
        identity="5", active="5", shown="5",
        change=slot_1_has_no_uuid),
    Row("21 no pin folder",
        "pin", login("5"), {}, "silent", "5", "none",
        list_active, 5,
        identity="5", active="5", shown="5",
        change=no_pin_folder),
    Row("22 the daemon's mint with the pinned slot recorded",
        "pin", login("1", 2), {}, "silent", "1", "roster",
        daemons_mint,
        {"the_pin_is_live": True, "gate": "live-store-current", "spent": 0,
         "live": "untouched", "aside": []},
        identity="1", active="1", shown=""),
    Row("d1 no recorded slot, a backup holds the login",
        "pin", login("3"), {}, "silent", None, "none",
        list_active, 3,
        identity="3", active="3", shown="3"),
    Row("d2 older than another slot's backup, same stamp",
        "pin", login("3", 2, expires=PAST, stamp="3"),
        {"3": login("3", stamp="3")}, "silent", "5", "none",
        list_active, 3,
        identity="3", active="3", shown="3"),
    Row("d2 switch to the slot of that older login",
        "pin", login("3", 2, expires=PAST, stamp="3"),
        {"3": login("3", stamp="3")}, "silent", "5", "none",
        and_recorded(switch_to("3")),
        {"switch": "5 to 3", "slot_3": "rt-3-1", "recorded": 3,
         "live": login("3", stamp="3"),
         "aside": [login("3", 2, expires=PAST, stamp="3")]},
        identity="3", active="3", shown="3"),
    Row("d2 switch to a slot whose stored login is not later",
        "pin", login("3", 2, stamp="3"), {"3": login("3", stamp="3")},
        "silent", "5", "none",
        switch_to("3"),
        {"switch": "already-active on 3", "slot_3": "rt-3-1",
         "live": "untouched", "aside": []},
        identity="3", active="3", shown="3"),
    Row("d2 switch to the recorded slot over an older login",
        "pin", login("5", 2, expires=PAST, stamp="5"),
        {"5": login("5", stamp="5")}, "silent", "5", "none",
        switch_to("5"),
        {"switch": "already-active on 5", "slot_5": "rt-5-1",
         "live": "untouched", "aside": []},
        identity="5", active="5", shown="5"),
    Row("d5 renewed and dated beside an unreadable backup, not recorded",
        "pin", login("3", 2, stamp="3"), {"3": login("3", stamp="3")},
        "silent", "5", "all",
        sign_in_as("3"),
        {"slot_3": "rt-3-1", "live": "untouched", "aside": []},
        identity="3", active="3", shown="3",
        change=backup_7_unreadable),
    Row("d3 the config names a slot, the login is proven another's",
        "3", login("5"), {}, "silent", "5", "none",
        identity_only, False,
        identity="5", active="5", shown="1357"),
    Row("d4 another slot's backup holds the login",
        "pin", login("3"), {}, "names", "5", "none",
        asked_for_identity, {"identity": "3", "requests": 0},
        identity="3", active="3", shown="3"),
]


@pytest.mark.parametrize("row", ROWS, ids=[r.state for r in ROWS])
def test_the_answers_in_each_state(row, temp_home, monkeypatch):
    world = World(row, monkeypatch, temp_home)
    held, active, shown = beside(world)
    assert (
        {"answer": row.ask(world), "identity": held, "active": active,
         "shown": shown}
        == {"answer": row.answer, "identity": row.identity,
            "active": row.active, "shown": row.shown}
    )


# -- two slots that hold one login, or one sign-in stamp ----------------------


@pytest.mark.parametrize("live, backups", [
    (login("3"), {"5": login("3")}),
    (RENEWED_DATED, {"3": login("3", stamp="5"), "5": login("5", stamp="5")}),
], ids=["one login", "one stamp"])
def test_the_recorded_slot_is_named_of_two_that_hold_the_login(
    live, backups, temp_home, monkeypatch,
):
    world = World(
        DAILY._replace(live=live, backups=backups), monkeypatch, temp_home)
    assert asked_for_identity(world) == {"identity": "5", "requests": 0}


# -- what the daily states cost -----------------------------------------------


def status(world):
    world.switcher().status(json_output=True)


def tick(world):
    AutoSwitchEngine(
        world.switcher(), AutoSwitchSettings(), lambda event: None).tick()


def switch(world):
    world.switcher().switch(json_output=True)


HELD = DAILY._replace(live=login("5", stamp="5"))
UNSTORED = DAILY._replace(live=login("9", stamp="9"))


# ``backups`` is (fresh, display cache): on macOS a fresh one is a process.
@pytest.mark.parametrize("row, command, requests, reads, backups", [
    (DAILY, list_active,
     {"fetch_plan": 4, "try_fetch_usage_for_account": 4}, 2, (0, 12)),
    (DAILY, status, {"try_fetch_usage_for_account": 1}, 2, (1, 7)),
    (DAILY, tick,
     {"fetch_oauth_profile": 1, "try_fetch_usage_for_account": 4}, 13, (16, 74)),
    (DAILY, switch,
     {"fetch_oauth_profile": 1, "fetch_policy_limits": 1,
      "probe_oauth_profile_live": 1}, 9, (20, 3)),
    (HELD, list_active,
     {"fetch_plan": 4, "try_fetch_usage_for_account": 4}, 2, (0, 6)),
    (HELD, status, {"try_fetch_usage_for_account": 1}, 2, (1, 1)),
    (HELD, tick, {"try_fetch_usage_for_account": 4}, 12, (2, 62)),
    (HELD, switch,
     {"fetch_policy_limits": 1, "probe_oauth_profile_live": 1}, 9, (11, 3)),
    (UNSTORED, list_active,
     {"fetch_oauth_profile": 1, "fetch_plan": 4,
      "try_fetch_usage_for_account": 4}, 2, (0, 21)),
    (UNSTORED, status, {"fetch_oauth_profile": 1}, 2, (1, 16)),
    (UNSTORED, tick, {"fetch_oauth_profile": 1}, 3, (1, 33)),
    (UNSTORED, switch, {"fetch_oauth_profile": 1}, 3, (2, 16)),
], ids=[
    f"{state}-{command}"
    for state in ("renewed", "held", "unstored")
    for command in ("list", "status", "tick", "switch")
])
def test_what_a_command_costs_in_the_daily_state(
    row, command, requests, reads, backups, temp_home, monkeypatch,
):
    world = World(row, monkeypatch, temp_home)
    counted: list[int] = []
    asked: list[bool] = []
    real = CredentialStore._read_active_credentials
    real_backup = CredentialStore._read_account_credentials_direct

    def read(store):
        counted.append(1)
        return real(store)

    def read_backup(store, *args, cached=False, **kwargs):
        asked.append(cached)
        return real_backup(store, *args, cached=cached, **kwargs)

    monkeypatch.setattr(CredentialStore, "_read_active_credentials", read)
    monkeypatch.setattr(
        CredentialStore, "_read_account_credentials_direct", read_backup)
    del world.server.requests[:]
    command(world)
    sent = world.server.requests
    assert (
        {name: sent.count(name) for name in sorted(set(sent))}, len(counted),
        (asked.count(False), asked.count(True)),
    ) == (requests, reads, backups)
