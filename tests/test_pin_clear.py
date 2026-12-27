"""What ``cswap pin --clear`` leaves: each config's own login's name, or the old
one with words that say so, and no pin. Then what follows such a clear, and
what a first pin records and puts back."""

from __future__ import annotations

import json
import os
import socket
import sys
import types

import pytest
from cswap_pin import proxy

from claude_swap import claude_locks, cli, macos_keychain, oauth, pin, pin_host, signin
from claude_swap import transfer
from claude_swap.credentials import ActiveCredentials
from claude_swap.autoswitch import AutoSwitchEngine
from claude_swap.exceptions import ConfigError
from claude_swap.models import Platform
from claude_swap.paths import get_credentials_path
from claude_swap.session import SessionManager
from claude_swap.settings import load_settings
from claude_swap.switcher import ClaudeAccountSwitcher
from tests.test_tui_pin import use_package

MARK = "_cswapPinWiredKeys"
USERS_PROXY = {"HTTPS_PROXY": "http://proxy.example.com:3128"}
PROXY_KEYS = ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]


def who(num: str) -> dict:
    return {
        "emailAddress": f"user{num}@example.com",
        "organizationUuid": f"org-{num}",
        "accountUuid": f"uuid-{num}",
    }


def says(num: str) -> dict:
    return {"uuid": f"uuid-{num}", "email": f"user{num}@example.com",
            "organizationUuid": f"org-{num}"}


def creds(token: str, **extra) -> str:
    return json.dumps({"claudeAiOauth": {
        "accessToken": f"sk-{token}", "refreshToken": f"rt-{token}", **extra}})


def read(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def name_in(path) -> str:
    return read(path)["oauthAccount"]["emailAddress"].split("@")[0]


def record(switcher, name="settings.json"):
    return switcher.backup_dir / name


@pytest.fixture
def switcher(temp_home, monkeypatch) -> ClaudeAccountSwitcher:
    """Slots 1, 2, 3; slot 1 is live, slot 2 is pinned, no package."""
    # Not through sys.modules: an imported `cswap_pin.proxy` is found there
    # whatever its parent reads.
    use_package(monkeypatch, None)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setattr(claude_locks, "DEFAULT_TIMEOUT_S", 0.1)
    switcher = ClaudeAccountSwitcher()
    switcher._setup_directories()
    (switcher.backup_dir / "pin-proxy").mkdir()  # as any pin leaves it
    accounts = {}
    for num in ("1", "2", "3"):
        email = who(num)["emailAddress"]
        accounts[num] = {
            "email": email, "uuid": who(num)["accountUuid"],
            "organizationUuid": who(num)["organizationUuid"]}
        switcher._write_account_credentials(num, email, creds(num))
        switcher._write_account_config(
            num, email, json.dumps({"oauthAccount": who(num)}))
    switcher._write_credentials(creds("1"))
    switcher._write_json(switcher.sequence_file, {
        "activeAccountNumber": 1, "sequence": [1, 2, 3], "accounts": accounts})
    record(switcher).write_text(json.dumps({"remoteControl": {
        "pinnedEmail": who("2")["emailAddress"],
        "pinnedOrganizationUuid": "org-2"}}))
    return switcher


def dead_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wire(switcher, path) -> None:
    """What the package writes into a config, and its receipt."""
    port = dead_port()
    wired = dict.fromkeys(PROXY_KEYS, f"http://127.0.0.1:{port}") | {
        "NODE_EXTRA_CA_CERTS": str(switcher.backup_dir / "pin-proxy" / "ca.pem"),
        "CSWAP_PIN_PORT": str(port)}
    path.parent.mkdir(parents=True, exist_ok=True)
    switcher._write_json(
        path, {"oauthAccount": who("2"), "env": wired | {"KEEP": "1"}})
    receipt = pin._receipt(switcher, path)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    switcher._write_json(
        receipt, {MARK: list(wired), f"{MARK}Saved": USERS_PROXY})


def sign_in(switcher, token: str, **extra) -> None:
    switcher._write_credentials(creds(token, **extra))


def server(monkeypatch, answers: dict) -> list:
    """The profile endpoint answers ``answers`` by access token. The tokens
    asked about, none of them under a config or switcher lock."""
    asked: list = []

    def fetch(token):
        for path in pin._configs():
            assert not (path.parent / (path.name + ".lock")).exists()
        asked.append(token)
        return answers.get(token)

    monkeypatch.setattr(oauth, "fetch_oauth_profile", fetch)
    return asked


def real_package(monkeypatch):
    use_package(monkeypatch, proxy)
    monkeypatch.setattr(
        proxy, "ensure_proxy", lambda *a, **k: pytest.fail("daemon"))
    return proxy


def package_there(monkeypatch, state: str) -> None:
    if state == "there":
        real_package(monkeypatch)
    elif state == "raising":
        def boom(*a, **k):
            raise RuntimeError("broken")

        use_package(monkeypatch, types.SimpleNamespace(clear_pin=boom))


def clear(switcher, capsys, **kwargs) -> tuple[int, str]:
    rc = pin.run(switcher, None, clear=True, **kwargs)
    out = capsys.readouterr()
    return rc, " ".join((out.out + out.err).split())


def assert_unwired(path) -> None:
    assert read(path)["env"] == {**USERS_PROXY, "KEEP": "1"}


def two_profiles(switcher, temp_home, monkeypatch) -> tuple:
    """This terminal reads a second profile; both configs are wired."""
    default = switcher._get_claude_config_path()
    profile = temp_home / "profile"
    profile.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(profile))
    paths = profile / ".claude.json", default
    for path in paths:
        wire(switcher, path)
    return paths


def sign_in_default(switcher, monkeypatch, token: str) -> None:
    with monkeypatch.context() as m:
        m.delenv("CLAUDE_CONFIG_DIR", raising=False)
        sign_in(switcher, token)


@pytest.mark.parametrize("package", ["there", "absent", "raising"])
@pytest.mark.parametrize("config", ["terminal", "default"])
@pytest.mark.parametrize("state", ["here", "server", "unknown"])
def test_each_config_takes_only_a_proven_name(
        switcher, temp_home, monkeypatch, capsys, state, config, package):
    """The config under test holds slot 3's login: in its backup, as a later
    one only the server knows, or one nobody can name. The other holds slot
    1's. The recorded slot is 1 and the config's label is the pin's."""
    paths = two_profiles(switcher, temp_home, monkeypatch)
    token = "3" if state == "here" else "3x"
    mine = config == "terminal"
    sign_in(switcher, token if mine else "1")
    sign_in_default(switcher, monkeypatch, "1" if mine else token)
    asked = server(monkeypatch, {"sk-3x": says("3")} if state == "server" else {})
    package_there(monkeypatch, package)

    rc, out = clear(switcher, capsys)

    tested, other = paths if mine else paths[::-1]
    assert name_in(tested) == ("user2" if state == "unknown" else "user3")
    assert name_in(other) == "user1"
    for path in paths:
        assert_unwired(path)
    assert pin._raw_pin_record(switcher) is None
    assert rc == 0
    assert asked == ([] if state == "here" else ["sk-3x"])
    if state == "unknown":
        assert str(tested) in out and str(other) not in out
        assert "still names" in out and "/login" in out
    else:
        assert out == "Unpinned the cloud account"


def test_signed_in_as_the_pinned_account_keeps_its_name(switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "2")
    asked = server(monkeypatch, {})
    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")
    assert name_in(path) == "user2" and asked == []


@pytest.mark.parametrize("case", [
    "removed", "cleared everywhere", "no server", "locked keychain"])
def test_the_clear_goes_on(switcher, monkeypatch, capsys, case):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3x")
    server(monkeypatch, {})
    if case == "removed":
        sign_in(switcher, "2")
        monkeypatch.setattr("builtins.input", lambda *_: "y")
        switcher.remove_account("2")
    elif case == "cleared everywhere":
        record(switcher).unlink()
        assert clear(switcher, capsys, everywhere=True)[0] == 0
    elif case == "locked keychain":
        from claude_swap.credentials import ActiveCredentials

        monkeypatch.setattr(
            switcher, "_read_active_credentials",
            lambda: ActiveCredentials("", True))
    if case != "removed":
        assert clear(switcher, capsys)[0] == 0
    assert_unwired(path)
    assert pin._raw_pin_record(switcher) is None


def test_a_config_without_a_receipt_is_named_with_its_keys(switcher, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    pin._receipt(switcher, path).unlink()
    rc, out = clear(switcher, capsys)
    assert rc == 1
    assert str(path) in out and "CSWAP_PIN_PORT" in out and "HTTPS_PROXY" in out
    assert "delete" in out
    assert pin._raw_pin_record(switcher) is None


def test_the_port_line_deleted_by_hand_still_leads_to_the_pin(switcher, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    raw = read(path)
    del raw["env"]["CSWAP_PIN_PORT"]
    switcher._write_json(path, raw)
    rc, out = clear(switcher, capsys)
    assert rc == 1
    for key in [*PROXY_KEYS, "NODE_EXTRA_CA_CERTS"]:
        assert key in out
    assert "KEEP" not in out and "CSWAP_PIN_PORT" not in out
    assert out.startswith("Removed the pin record, but")
    # No record is left for a second clear to remove.
    rc, out = clear(switcher, capsys)
    assert rc == 1 and out.startswith("No cloud account pinned, but")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a folder its owner cannot write")
def test_a_receipt_that_stays_is_named_beside_a_config_left_to_hand(
        switcher, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    raw = read(path)
    del raw["env"]["CSWAP_PIN_PORT"]
    switcher._write_json(path, raw)
    receipt = pin._receipt(switcher, path)
    receipt.parent.chmod(0o500)  # the receipt cannot be emptied
    try:
        rc, out = clear(switcher, capsys)
    finally:
        receipt.parent.chmod(0o700)
    assert rc == 1
    assert f"remove {receipt} by hand" in out
    assert "delete those entries" in out
    # Nothing came out of that config.
    assert "Removed the cloud pin wiring" not in out


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a folder its owner cannot write")
def test_a_receipt_that_stays_keeps_the_package_off_the_users_proxy(
        switcher, monkeypatch, capsys):
    """The user took the pin's entries out by hand and set a proxy of their
    own. The package's undo would go by the receipt and take that too."""
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    env = {"HTTPS_PROXY": "http://mine.example.com:3128", "KEEP": "1"}
    switcher._write_json(path, read(path) | {"env": env})
    real_package(monkeypatch)
    server(monkeypatch, {})
    receipt = pin._receipt(switcher, path)
    receipt.parent.chmod(0o500)  # the receipt cannot be emptied
    try:
        answer = clear(switcher, capsys)
    finally:
        receipt.parent.chmod(0o700)

    assert read(path)["env"] == env
    # The package's own log line may follow the answer in what is printed.
    rc, out = answer
    assert rc == 0 and out.startswith("Unpinned the cloud account"), out
    assert pin._raw_pin_record(switcher) is None


def test_another_local_proxy_is_not_the_pins(switcher, capsys):
    path = switcher._get_claude_config_path()
    switcher._write_json(path, {"oauthAccount": who("1"), "env": {
        "HTTPS_PROXY": "http://127.0.0.1:8888"}})
    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")


@pytest.mark.parametrize("package", ["there", "absent"])
def test_a_locked_config_is_finished_by_a_second_clear(
        switcher, monkeypatch, capsys, package):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3")
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.parent.mkdir(exist_ok=True)
    memo.write_text(json.dumps(who("2")))
    server(monkeypatch, {})
    package_there(monkeypatch, package)
    lock = path.parent / (path.name + ".lock")
    lock.mkdir()

    rc, out = clear(switcher, capsys)

    assert rc == 1
    assert str(path) in out and "cswap pin --clear" in out
    assert "CSWAP_PIN_PORT" in out
    assert pin._raw_pin_record(switcher) is None
    # Left there, the package's heal would write the record again.
    assert not memo.exists()

    lock.rmdir()
    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")
    assert_unwired(path)
    assert name_in(path) == "user3"


def test_a_second_clear_corrects_a_name_that_had_no_proof(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3x")
    server(monkeypatch, {})
    assert clear(switcher, capsys)[0] == 0
    assert name_in(path) == "user2"
    server(monkeypatch, {"sk-3x": says("3")})
    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")
    assert name_in(path) == "user3"
    assert clear(switcher, capsys) == (0, "No cloud account pinned")


def test_a_later_clear_leaves_the_pinned_accounts_own_login(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    assert clear(switcher, capsys)[0] == 0
    sign_in(switcher, "2")
    switcher._write_json(path, {"oauthAccount": who("2")})
    asked = server(monkeypatch, {})
    assert clear(switcher, capsys) == (0, "No cloud account pinned")
    assert name_in(path) == "user2" and asked == []


@pytest.mark.parametrize("package", ["there", "absent"])
def test_one_token_is_asked_about_once(
        switcher, temp_home, monkeypatch, capsys, package):
    paths = two_profiles(switcher, temp_home, monkeypatch)
    sign_in(switcher, "3x")
    sign_in_default(switcher, monkeypatch, "3x")
    asked = server(monkeypatch, {})
    package_there(monkeypatch, package)
    clear(switcher, capsys)
    assert asked == ["sk-3x"]
    assert [name_in(p) for p in paths] == ["user2", "user2"]


@pytest.mark.parametrize("moved", ["login", "name"])
def test_a_server_answer_is_dropped_when_something_moved(
        switcher, monkeypatch, capsys, moved):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3x")

    def fetch(token):
        if token != "sk-3x":
            return None
        if moved == "login":
            sign_in(switcher, "4")
        else:
            switcher._write_json(path, read(path) | {"oauthAccount": who("1")})
        return says("3")

    monkeypatch.setattr(oauth, "fetch_oauth_profile", fetch)
    clear(switcher, capsys)
    assert name_in(path) == ("user2" if moved == "login" else "user1")


def test_a_login_that_cannot_be_read_again_counts_as_moved(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3x")
    server(monkeypatch, {"sk-3x": says("3")})
    read_login, calls = pin._profile_login, []

    def once(*args):
        calls.append(args)
        if len(calls) > 1:
            raise OSError("unreadable")
        return read_login(*args)

    monkeypatch.setattr(pin, "_profile_login", once)
    rc, out = clear(switcher, capsys)
    assert_unwired(path)
    assert name_in(path) == "user2"
    assert rc == 1 and "run `cswap pin --clear` again" in out


def test_a_config_wired_again_after_the_undo_is_left_to_a_second_clear(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    use_package(monkeypatch, types.SimpleNamespace(
        clear_pin=lambda *a, **k: (wire(switcher, path), True)[1]))

    rc, out = clear(switcher, capsys)

    assert rc == 1
    assert "run `cswap pin --clear` again" in out and "delete" not in out


def test_a_login_in_another_secure_store_proves_nothing(
        switcher, temp_home, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    other = temp_home / "other-store"
    other.mkdir()
    (other / ".credentials.json").write_text(creds("3"))
    monkeypatch.setenv("CLAUDE_SECURESTORAGE_CONFIG_DIR", str(other))
    asked = server(monkeypatch, {"sk-3": says("3")})
    assert clear(switcher, capsys)[0] == 0
    assert name_in(path) == "user2" and asked == []


@pytest.mark.parametrize("answers", [False, True])
def test_the_package_is_told_only_a_proven_login(switcher, monkeypatch, answers):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3x")
    server(monkeypatch, {"sk-3x": says("3")} if answers else {})
    assert pin._live_login_for_config(switcher) == (who("3") if answers else None)


def test_a_clear_on_a_second_profile_leaves_the_environment_alone(
        switcher, temp_home, monkeypatch, capsys):
    """Every other thread reads CLAUDE_CONFIG_DIR to find its own login."""
    terminal, default = two_profiles(switcher, temp_home, monkeypatch)
    sign_in(switcher, "1")
    sign_in_default(switcher, monkeypatch, "3")
    server(monkeypatch, {})
    seen: list = []
    read_backup = switcher._read_account_credentials

    def reader(*args, **kwargs):
        seen.append(os.environ.get("CLAUDE_CONFIG_DIR"))
        return read_backup(*args, **kwargs)

    monkeypatch.setattr(switcher, "_read_account_credentials", reader)
    assert clear(switcher, capsys)[0] == 0
    assert (name_in(terminal), name_in(default)) == ("user1", "user3")
    assert set(seen) == {str(terminal.parent)}


@pytest.mark.parametrize("item, slot", [
    # A login that ends sooner than the file's: the file holds the newer one.
    (creds("1", refreshTokenExpiresAt=1_000_000), "3"),
    # A blanked item beside another account's file: nothing is proven.
    (json.dumps({"claudeAiOauth": {
        "accessToken": "", "refreshToken": "",
        "accountUuid": "uuid-1", "organizationUuid": "org-1"}}), None),
], ids=["newer file", "blanked item"])
def test_the_default_profiles_login_beside_a_keychain_item(
        switcher, temp_home, monkeypatch, block_real_keychain, item, slot):
    default = switcher._get_claude_config_path()
    (temp_home / ".claude" / ".credentials.json").write_text(
        creds("3", refreshTokenExpiresAt=4_000_000_000_000))
    service = "Claude Code-credentials"
    account = macos_keychain.keychain_account_name()
    block_real_keychain.set_password(service, account, item)
    block_real_keychain.mtimes[(service, account)] = 0
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(temp_home / "profile"))
    monkeypatch.setattr(Platform, "detect", classmethod(lambda _c: Platform.MACOS))
    switcher.platform = Platform.MACOS

    assert pin._proven_name(switcher, default) == (who(slot) if slot else None)


@pytest.mark.parametrize("edit", ["changed proxy", "stale receipt"])
def test_what_the_user_set_stays_with_the_real_package(
        switcher, monkeypatch, capsys, edit):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    real_package(monkeypatch)
    raw = read(path)
    mine = "http://mine.example.com:8080"
    if edit == "changed proxy":
        raw["env"]["HTTPS_PROXY"] = mine
    else:
        raw["env"] = {"HTTPS_PROXY": mine}
    switcher._write_json(path, raw)
    assert clear(switcher, capsys)[0] == 0
    assert read(path)["env"]["HTTPS_PROXY"] == mine


@pytest.mark.parametrize("package", ["there", "absent"])
def test_a_local_record_behind_a_linked_file_is_cleared(
        switcher, temp_home, monkeypatch, capsys, package):
    shared = temp_home / "shared.json"
    shared.write_text("{}")
    record(switcher).rename(record(switcher, "settings.local.json"))
    record(switcher).symlink_to(shared)
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    package_there(monkeypatch, package)
    assert clear(switcher, capsys)[0] == 0
    assert pin._raw_pin_record(switcher) is None
    assert shared.read_text() == "{}"


@pytest.mark.parametrize("everywhere", [False, True])
def test_a_kill_after_the_undo_converges_on_a_second_clear(
        switcher, monkeypatch, capsys, everywhere):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "3")
    server(monkeypatch, {})
    proxy = real_package(monkeypatch)
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.parent.mkdir(exist_ok=True)
    memo.write_text(json.dumps(who("2")))

    with monkeypatch.context() as m:
        def killed(*a, **k):
            raise KeyboardInterrupt
        m.setattr(proxy, "clear_pin", killed)
        with pytest.raises(KeyboardInterrupt):
            pin.clear_pin(switcher, everywhere=everywhere)
    assert name_in(path) == "user3" and pin._raw_pin_record(switcher)

    assert clear(switcher, capsys, everywhere=everywhere) == (
        0, "Unpinned the cloud account")
    assert pin._raw_pin_record(switcher) is None
    assert not memo.exists()
    assert not (switcher.backup_dir / pin.PIN_CLEARED_FILENAME).exists()
    assert name_in(path) == "user3"


# -- the commands after a clear that kept the old name ------------------------

OWNER = {"rot1": "1", "3x": "3", "2x": "2"}


def grant(login: str) -> str:
    return json.loads(login)["claudeAiOauth"]["refreshToken"]


def stored(switcher) -> dict:
    return {n: grant(switcher._read_account_credentials(n, f"user{n}@example.com"))
            for n in "123"}


def left_with_the_pins_name(switcher, monkeypatch, capsys, login, **extra):
    """What a clear by an earlier build left where nothing proved the login:
    no record and no wiring, and a config that still says user2."""
    path = switcher._get_claude_config_path()
    sign_in(switcher, login, **extra)
    server(monkeypatch, {})
    switcher._write_json(path, {"oauthAccount": who("2")})
    pin_host.accounts_pinned_here(switcher, clearing=True)
    record(switcher).unlink()


def assert_nothing_lost(switcher, login: str) -> None:
    """No slot holds another account's grant, and the live one is still held."""
    held = {n: rt.rstrip("+") for n, rt in stored(switcher).items()}
    for n, rt in held.items():
        assert rt == f"rt-{n}" or (n == OWNER[login] and rt == f"rt-{login}"), held
    stash = [grant(switcher._store._read_unclaimed_credential(e)[0])
             for e in switcher.list_unclaimed_credentials()]
    every = [*held.values(), grant(switcher._read_credentials()), *stash]
    assert f"rt-{login}" in [rt.rstrip("+") for rt in every]


@pytest.mark.parametrize("answers", [False, True])
@pytest.mark.parametrize("login", ["rot1", "3x", "2x"])
def test_an_add_over_a_kept_name_asks_the_server_or_writes_nothing(
        switcher, monkeypatch, capsys, login, answers):
    left_with_the_pins_name(switcher, monkeypatch, capsys, login)
    owner = OWNER[login]
    server(monkeypatch, {f"sk-{login}": says(owner)} if answers else {})
    if answers:
        switcher.add_account()
        assert stored(switcher)[owner] == f"rt-{login}"
    else:
        before = stored(switcher), switcher.sequence_file.read_bytes()
        with pytest.raises(ConfigError, match="once the server can be reached"):
            switcher.add_account()
        assert (stored(switcher), switcher.sequence_file.read_bytes()) == before
    assert_nothing_lost(switcher, login)


def test_a_clear_lists_a_pinned_account_whose_row_has_no_uuid(
        switcher, monkeypatch, capsys):
    """The config gives the uuid while the record stands. Unlisted, the name
    the clear leaves would pass for the live login's in a later add."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["uuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    left_with_the_pins_name(switcher, monkeypatch, capsys, "3x")
    before = stored(switcher)

    with pytest.raises(ConfigError, match="once the server can be reached"):
        switcher.add_account()

    assert stored(switcher) == before
    # With no record and no identity file, a second clear touches no name.
    server(monkeypatch, {"sk-3x": says("3")})
    assert clear(switcher, capsys) == (0, "No cloud account pinned")
    assert name_in(switcher._get_claude_config_path()) == "user2"


@pytest.mark.parametrize("argv", [["--clear"], ["3"]])
def test_the_pin_command_lists_the_pin_it_replaces_or_clears(
        switcher, monkeypatch, argv):
    """A row without a uuid is listed from the config's name, and only while
    the record still says whose it was."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["uuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    monkeypatch.setattr(cli, "ClaudeAccountSwitcher", lambda **_: switcher)

    def drop_the_record(by, args):
        record(switcher).unlink()
        return 0

    real = proxy.command_args
    use_package(monkeypatch, types.SimpleNamespace(
        command_args=real, command=drop_the_record))

    with pytest.raises(SystemExit) as done:
        cli._pin_command(argv)

    assert done.value.code == 0
    assert read(record(switcher, "pin-accounts.json")) == [["uuid-2", "org-2"]]


@pytest.mark.parametrize("address, organization, listed", [
    ("USER2@example.com", "org-2", True),
    ("user2@example.com", "org-3", False),
    ("user3@example.com", "org-2", False),
])
def test_a_clear_takes_a_missing_uuid_from_the_pins_remembered_copy_only(
        switcher, monkeypatch, capsys, address, organization, listed):
    """This terminal's config names another account. A copy left by another
    pin does not count."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["uuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("1")})
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.write_text(json.dumps(who("2") | {
        "emailAddress": address, "organizationUuid": organization}))
    real_package(monkeypatch)

    pin_host.accounts_pinned_here(switcher, clearing=True)

    saved = record(switcher, "pin-accounts.json")
    assert (read(saved) if saved.exists() else []) == (
        [["uuid-2", "org-2"]] if listed else [])


def test_an_add_over_a_kept_name_needs_no_server_for_that_accounts_own_login(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    assert clear(switcher, capsys)[0] == 0
    sign_in(switcher, "2")
    switcher._write_json(path, {"oauthAccount": who("2")})
    server(monkeypatch, {})
    switcher.add_account()
    assert stored(switcher) == {n: f"rt-{n}" for n in "123"}


def test_a_refused_add_under_a_pin_says_to_run_it_again(switcher, monkeypatch):
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    sign_in(switcher, "3x")
    server(monkeypatch, {})
    with pytest.raises(ConfigError) as refused:
        switcher.add_account()
    assert "once the server can be reached" in str(refused.value)
    assert "pin --clear" not in str(refused.value)


@pytest.mark.parametrize("then", ["switch 1", "switch 3", "usage pass", "tick"])
@pytest.mark.parametrize("login", ["rot1", "3x"])
def test_no_stored_login_is_lost_after_a_clear_that_kept_the_name(
        switcher, monkeypatch, capsys, login, then):
    expired = {"expiresAt": 1000}
    for n in "123":
        switcher._write_account_credentials(
            n, who(n)["emailAddress"], creds(n, **expired))
    left_with_the_pins_name(switcher, monkeypatch, capsys, login, **expired)
    refreshed: list = []

    def refresh(credentials, *a, **k):
        spent = grant(credentials)
        assert spent not in refreshed
        refreshed.append(spent)
        return oauth.RefreshOutcome(
            creds(spent[3:] + "+", expiresAt=4_000_000_000_000), None)

    monkeypatch.setattr(oauth, "try_refresh_oauth_credentials", refresh)
    monkeypatch.setattr(oauth, "request_usage_data", lambda *a, **k: {})
    if then == "usage pass":
        switcher.list_accounts()
    elif then == "tick":
        AutoSwitchEngine(
            switcher, load_settings(switcher.backup_dir), lambda _e: None).tick()
    else:
        switcher.switch_to(then.split()[1], json_output=True)
    assert_nothing_lost(switcher, login)


@pytest.mark.parametrize("stored_name", ["2", "3"])
def test_a_slots_stored_config_naming_another_account_is_not_its_name(
        switcher, monkeypatch, capsys, stored_name):
    """Slot 1 is live and proven; its backup config names the pin, or a third
    account."""
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_account_config(
        "1", who("1")["emailAddress"],
        json.dumps({"oauthAccount": who(stored_name)}))
    server(monkeypatch, {})
    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")
    assert name_in(path) == "user1"
    switcher.add_account()
    assert stored(switcher) == {n: f"rt-{n}" for n in "123"}


def test_an_add_is_not_told_its_login_is_the_pin_by_a_stored_config(
        switcher, monkeypatch):
    """The config names a once-pinned account and slot 1's stored config does
    too, while the login is slot 1's: that proves nothing about the label."""
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    switcher._write_account_config(
        "1", who("1")["emailAddress"], json.dumps({"oauthAccount": who("2")}))
    pin_host.accounts_pinned_here(switcher)
    record(switcher).unlink()
    server(monkeypatch, {})
    before = stored(switcher)
    with pytest.raises(ConfigError, match="once the server can be reached"):
        switcher.add_account()
    assert stored(switcher) == before


@pytest.mark.parametrize("lacks", [
    "row organization", "row uuid", "stored organization"])
def test_a_stored_config_counts_where_one_side_lacks_an_id(switcher, lacks):
    identity = who("1") | {"displayName": "One"}
    data = read(switcher.sequence_file)
    if lacks == "row organization":
        data["accounts"]["1"]["organizationUuid"] = ""
    elif lacks == "row uuid":
        data["accounts"]["1"]["uuid"] = ""
    else:
        del identity["organizationUuid"]
    switcher._write_json(switcher.sequence_file, data)
    email = who("1")["emailAddress"]
    switcher._write_account_config(
        "1", email, json.dumps({"oauthAccount": identity}))
    # The row's organization is carried where the stored config has none.
    expected = identity | (
        {"organizationUuid": "org-1"} if lacks == "stored organization" else {})
    assert pin.identity_for_config(switcher, email, "1") == expected


@pytest.mark.parametrize("foreign", ["address", "organization"])
def test_a_foreign_stored_config_without_a_row_uuid_names_nobody(
        switcher, foreign):
    identity = who("1") | (
        {"emailAddress": who("3")["emailAddress"]} if foreign == "address"
        else {"organizationUuid": "org-3"})
    data = read(switcher.sequence_file)
    data["accounts"]["1"]["uuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    email = who("1")["emailAddress"]
    switcher._write_account_config(
        "1", email, json.dumps({"oauthAccount": identity}))
    assert pin.identity_for_config(switcher, email, "1") is None


def one_person(switcher, stored: str = "whole",
               blank: str = "") -> tuple[dict, dict]:
    """Slots 1 and 2 are one person's accounts in two organizations, so they
    share an address and an account uuid. Slot 2 is pinned and slot 1 is live.
    The package remembers slot 2's identity, newer than any stored config.
    The slot ``blank`` records no organization, as a personal account does."""
    mine = who("1") | {"profileFetchedAt": 1000}
    pinned = mine | {"organizationUuid": "org-2"}
    email = mine["emailAddress"]
    data = read(switcher.sequence_file)
    data["accounts"]["2"] |= {"email": email, "uuid": mine["accountUuid"]}
    if blank:
        data["accounts"][blank]["organizationUuid"] = ""
        del (mine if blank == "1" else pinned)["organizationUuid"]
    if blank == "2":
        mine["organizationName"] = "Org One"
    switcher._write_json(switcher.sequence_file, data)
    switcher._write_account_credentials("2", email, creds("2"))
    switcher._write_account_config(
        "2", email, json.dumps({"oauthAccount": pinned}))
    if stored == "no organization":
        del mine["organizationUuid"]
    switcher._write_account_config(
        "1", email, json.dumps({"oauthAccount": mine}))
    record(switcher).write_text(json.dumps({"remoteControl": {
        "pinnedEmail": email,
        "pinnedOrganizationUuid": pinned.get("organizationUuid", "")}}))
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.parent.mkdir(exist_ok=True)
    memo.write_text(json.dumps(pinned | {"profileFetchedAt": 2000}))
    return mine, pinned


@pytest.mark.parametrize("stored", ["whole", "no organization"])
def test_the_pins_remembered_copy_is_not_the_other_organizations_name(
        switcher, monkeypatch, capsys, stored):
    _mine, pinned = one_person(switcher, stored)
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_json(path, read(path) | {"oauthAccount": pinned})
    real_package(monkeypatch)
    server(monkeypatch, {})

    rc, out = clear(switcher, capsys)

    # The package may log after the clear's own words.
    assert rc == 0 and out.startswith("Unpinned the cloud account")
    assert "still names" not in out
    assert read(path)["oauthAccount"]["organizationUuid"] == "org-1"


@pytest.mark.parametrize("blank", ["1", "2"])
def test_a_sibling_slot_without_an_organization_is_another_account(
        switcher, monkeypatch, capsys, blank):
    mine, pinned = one_person(switcher, blank=blank)
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_json(path, read(path) | {"oauthAccount": pinned})
    real_package(monkeypatch)
    server(monkeypatch, {})

    rc, out = clear(switcher, capsys)

    assert rc == 0 and out.startswith("Unpinned the cloud account")
    assert "still names" not in out
    assert read(path)["oauthAccount"] == mine


@pytest.mark.parametrize("blank", ["1", "2"])
def test_a_kept_name_of_the_sibling_without_an_organization_is_seen(
        switcher, monkeypatch, blank):
    mine, pinned = one_person(switcher, blank=blank)
    real_package(monkeypatch)
    server(monkeypatch, {})
    pin_host.accounts_pinned_here(switcher)
    record(switcher).unlink()
    assert pin_host.names_once_pinned(switcher, pinned)
    assert not pin_host.names_once_pinned(switcher, mine)


@pytest.mark.parametrize("memo", [True, False])
def test_removing_the_pinned_sibling_takes_its_name_off_the_config(
        switcher, monkeypatch, capsys, memo):
    """With its row gone, the list of accounts pinned here still tells the
    removed organization from a row that records none."""
    mine, pinned = one_person(switcher, blank="1")
    if not memo:
        (switcher.backup_dir / "pin-proxy" / "pin-identity.json").unlink()
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_json(path, read(path) | {"oauthAccount": pinned})
    real_package(monkeypatch)
    server(monkeypatch, {})

    switcher.remove_account("2", assume_yes=True)

    out = capsys.readouterr()
    said = " ".join((out.out + out.err).split())
    assert "Unpinned" in said and "still names" not in said
    assert read(path)["oauthAccount"] == mine
    assert pin_host.names_once_pinned(switcher, pinned)


@pytest.mark.parametrize("stopped", [False, True])
def test_removing_a_pinned_row_without_a_uuid_keeps_the_siblings_name(
        switcher, monkeypatch, stopped):
    """The config already names slot 1, so only the package's remembered copy
    still names the removed account. The removal saves it itself, in case the
    run is ``stopped`` before the clear."""
    mine, _pinned = one_person(switcher, blank="1")
    if stopped:
        monkeypatch.setattr(switcher, "_clear_pin_if_removed", lambda *_: None)
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["uuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_json(path, read(path) | {"oauthAccount": mine})
    real_package(monkeypatch)
    server(monkeypatch, {})

    switcher.remove_account("2", assume_yes=True)

    assert read(path)["oauthAccount"] == mine
    assert read(record(switcher, "pin-accounts.json")) == [["uuid-1", "org-2"]]


def test_the_servers_name_is_written_over_a_pinned_row_without_an_organization(
        switcher, monkeypatch, capsys):
    """The login is the same person's in an organization no row records."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["organizationUuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    record(switcher).write_text(json.dumps({"remoteControl": {
        "pinnedEmail": who("2")["emailAddress"]}}))
    bare = {k: v for k, v in who("2").items() if k != "organizationUuid"}
    switcher._write_account_config(
        "2", bare["emailAddress"], json.dumps({"oauthAccount": bare}))
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    switcher._write_json(path, read(path) | {"oauthAccount": bare})
    sign_in(switcher, "2x")
    server(monkeypatch, {"sk-2x": says("2") | {"organizationUuid": "org-1"}})

    assert clear(switcher, capsys) == (0, "Unpinned the cloud account")
    assert read(path)["oauthAccount"] == bare | {"organizationUuid": "org-1"}


def test_a_lone_row_without_an_organization_takes_copies_that_have_one(
        switcher, monkeypatch):
    """No other slot is named by the stored or the remembered organization."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["organizationUuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    record(switcher).write_text(json.dumps({"remoteControl": {
        "pinnedEmail": who("2")["emailAddress"]}}))
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.parent.mkdir(exist_ok=True)
    memo.write_text(json.dumps(who("2") | {"profileFetchedAt": 2000}))
    real_package(monkeypatch)

    assert pin_host.pinned_name(switcher) == \
        who("2") | {"profileFetchedAt": 2000}


def test_the_pins_remembered_copy_counts_under_the_servers_address(
        switcher, monkeypatch):
    """The copy's address is the server's, which need not be the row's."""
    _mine, pinned = one_person(switcher)
    renamed = pinned | {
        "emailAddress": "renamed@example.com", "profileFetchedAt": 2000}
    (switcher.backup_dir / "pin-proxy" / "pin-identity.json").write_text(
        json.dumps(renamed))
    real_package(monkeypatch)

    assert pin_host.pinned_name(switcher) == renamed


def test_the_servers_name_for_the_other_organization_is_not_the_pins(
        switcher, monkeypatch):
    mine, _pinned = one_person(switcher)
    real_package(monkeypatch)
    server(monkeypatch, {"sk-1x": {
        "uuid": "uuid-1", "email": mine["emailAddress"],
        "organizationUuid": "org-1"}})
    assert pin._server_name(switcher, "sk-1x") == mine


def test_the_pins_own_remembered_copy_still_wins(switcher, monkeypatch):
    _mine, pinned = one_person(switcher)
    real_package(monkeypatch)

    assert pin_host.pinned_name(switcher) == \
        pinned | {"profileFetchedAt": 2000}


# -- purge --------------------------------------------------------------------


def purge(switcher, monkeypatch, capsys) -> str:
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    switcher.purge()
    out = capsys.readouterr()
    return " ".join((out.out + out.err).split())


def test_purge_names_the_keys_of_a_config_without_a_receipt(
        switcher, monkeypatch, capsys):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    pin._receipt(switcher, path).unlink()

    with pytest.raises(ConfigError) as refused:
        purge(switcher, monkeypatch, capsys)

    said = str(refused.value)
    assert str(path) in said and "CSWAP_PIN_PORT" in said and "HTTPS_PROXY" in said
    assert "Cloud pin wiring in .claude.json" not in capsys.readouterr().out
    assert switcher.sequence_file.exists()


@pytest.mark.parametrize("cleared_before", [False, True])
def test_purge_says_how_to_correct_a_name_the_clear_kept(
        switcher, temp_home, monkeypatch, capsys, cleared_before):
    paths = two_profiles(switcher, temp_home, monkeypatch)
    sign_in(switcher, "3x")
    sign_in_default(switcher, monkeypatch, "4x")
    server(monkeypatch, {})
    if cleared_before:
        clear(switcher, capsys)
    out = purge(switcher, monkeypatch, capsys)
    for path in paths:
        assert (f"{path} still names the pinned account as logged in; signing "
                "in again in Claude Code (`/login`) corrects it") in out


@pytest.mark.parametrize("login", ["1", "2"])
def test_purge_says_nothing_of_a_name_that_is_right(
        switcher, monkeypatch, capsys, login):
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, login)

    out = purge(switcher, monkeypatch, capsys)

    assert_unwired(path)
    assert name_in(path) == f"user{login}"
    assert "still names" not in out


def test_purge_judges_a_name_on_proof_taken_before_the_clear(
        switcher, monkeypatch, capsys):
    """Only the remembered copy has the organization, and the clear drops it."""
    data = read(switcher.sequence_file)
    data["accounts"]["2"]["organizationUuid"] = ""
    switcher._write_json(switcher.sequence_file, data)
    record(switcher).write_text(json.dumps({"remoteControl": {
        "pinnedEmail": who("2")["emailAddress"]}}))
    bare = {k: v for k, v in who("2").items() if k != "organizationUuid"}
    switcher._write_account_config(
        "2", bare["emailAddress"], json.dumps({"oauthAccount": bare}))
    memo = switcher.backup_dir / "pin-proxy" / "pin-identity.json"
    memo.parent.mkdir(exist_ok=True)
    memo.write_text(json.dumps(who("2") | {"profileFetchedAt": 2000}))
    path = switcher._get_claude_config_path()
    wire(switcher, path)
    sign_in(switcher, "2")
    real_package(monkeypatch)
    server(monkeypatch, {})

    out = purge(switcher, monkeypatch, capsys)

    assert_unwired(path)
    assert name_in(path) == "user2"
    assert "still names" not in out


def test_purge_keeps_the_answer_the_server_gave_its_clear(
        switcher, monkeypatch, capsys):
    """A fresh login as the pinned account, which no backup holds yet."""
    wire(switcher, switcher._get_claude_config_path())
    sign_in(switcher, "2x")
    asked = server(monkeypatch, {"sk-2x": says("2")})
    out = purge(switcher, monkeypatch, capsys)
    assert "still names" not in out
    assert asked == ["sk-2x"]


def test_purge_says_nothing_of_a_pin_where_there_never_was_one(
        switcher, monkeypatch, capsys):
    record(switcher).unlink()
    switcher._write_json(switcher._get_claude_config_path(), {
        "oauthAccount": who("2"), "env": {"HTTPS_PROXY": "http://127.0.0.1:8888"}})
    out = purge(switcher, monkeypatch, capsys)
    assert "pinned" not in out and "pin wiring" not in out


# -- a first pin --------------------------------------------------------------


def first_pin(switcher, monkeypatch, *, proxy_start, account="3") -> int:
    """``cswap pin <account>`` with the real package and no daemon."""
    proxy = real_package(monkeypatch)
    monkeypatch.setattr(proxy, "ensure_proxy", proxy_start)
    with pytest.raises(SystemExit) as done:
        cli._pin_command([account])
    return done.value.code


def starts(*_a, **_k):
    return object()


def fails(*_a, **_k):
    return None


def raises(*_a, **_k):
    raise RuntimeError("no port")


def active(switcher) -> int:
    return read(switcher.sequence_file)["activeAccountNumber"]


def signed_in_by_hand(switcher, login: str, label: str, recorded=2) -> None:
    """Nothing pinned: the live login is ``login``, the config names ``label``
    and the list's record is slot ``recorded``'s."""
    record(switcher).unlink()
    sign_in(switcher, login)
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who(label)})
    switcher._write_json(switcher.sequence_file, read(switcher.sequence_file)
                         | {"activeAccountNumber": recorded})


@pytest.mark.parametrize("proxy_start", [starts, fails, raises])
def test_a_first_pin_records_the_login_and_a_failed_one_puts_the_name_back(
        switcher, monkeypatch, capsys, proxy_start):
    signed_in_by_hand(switcher, "1", "1")
    asked = server(monkeypatch, {})
    rc = first_pin(switcher, monkeypatch, proxy_start=proxy_start)
    path = switcher._get_claude_config_path()
    assert active(switcher) == 1
    assert rc == (0 if proxy_start is starts else 1)
    assert name_in(path) == ("user3" if proxy_start is starts else "user1")
    assert bool(pin._raw_pin_record(switcher)) is (proxy_start is starts)
    assert asked == []


def test_a_failed_pin_puts_back_a_name_that_no_login_proves(
        switcher, monkeypatch, capsys):
    """The package asks what to write, and gets what stood there."""
    signed_in_by_hand(switcher, "3x", "1")
    server(monkeypatch, {})
    assert first_pin(switcher, monkeypatch, proxy_start=fails, account="2") == 1
    assert name_in(switcher._get_claude_config_path()) == "user1"
    assert active(switcher) == 1


@pytest.mark.parametrize("login, named", [("3", "user3"), ("3x", "user2")])
def test_a_failed_pin_puts_no_old_pins_name_over_a_proven_login(
        switcher, monkeypatch, capsys, login, named):
    """The config still names a once-pinned account after a clear without
    proof, and the login is slot 3's, or one nobody can name."""
    pin_host.accounts_pinned_here(switcher)
    signed_in_by_hand(switcher, login, "2")
    asked = server(monkeypatch, {})
    assert first_pin(switcher, monkeypatch, proxy_start=fails, account="1") == 1
    assert name_in(switcher._get_claude_config_path()) == named
    assert asked == []


def test_a_pin_over_a_standing_pin_records_nothing(
        switcher, monkeypatch, capsys):
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    sign_in(switcher, "1")
    switcher._write_json(switcher.sequence_file, read(switcher.sequence_file)
                         | {"activeAccountNumber": 3})
    server(monkeypatch, {})
    assert first_pin(switcher, monkeypatch, proxy_start=fails) == 1
    assert active(switcher) == 3
    assert name_in(switcher._get_claude_config_path()) == "user2"


@pytest.mark.parametrize("case, recorded", [
    ("label", 1),
    ("label once pinned", 3),
    ("ids rule the label out", 3),
    ("another account's ids", 3),
    ("flagged read", 3),
    ("leftover wiring", 3),
])
def test_without_proof_the_label_counts_only_where_nothing_speaks_against_it(
        switcher, monkeypatch, block_real_keychain, case, recorded):
    def as_claude_code_writes(login):
        """With its ids, which cswap's own write strips, and on macOS in the
        Keychain item too, which is read first."""
        get_credentials_path().write_text(login)
        if Platform.detect() is Platform.MACOS:
            block_real_keychain.set_password(
                "Claude Code-credentials",
                macos_keychain.keychain_account_name(), login)

    signed_in_by_hand(switcher, "3x", "1", recorded=3)
    if case == "label once pinned":
        (switcher.backup_dir / "pin-accounts.json").write_text(
            json.dumps([["uuid-1", "org-1"]]))
    elif case == "ids rule the label out":
        as_claude_code_writes(
            creds("4x", accountUuid="uuid-9", organizationUuid="org-9"))
    elif case == "another account's ids":
        as_claude_code_writes(
            creds("3x", accountUuid="uuid-3", organizationUuid="org-3"))
        data = read(switcher.sequence_file)
        data["accounts"]["3"]["uuid"] = ""
        switcher._write_json(switcher.sequence_file, data)
    elif case == "flagged read":
        from claude_swap.credentials import ActiveCredentials

        monkeypatch.setattr(
            switcher, "_read_active_credentials",
            lambda: ActiveCredentials(creds("3x"), False, degraded=True))
    elif case == "leftover wiring":
        record(switcher).write_text("{}")
        wire(switcher, switcher._get_claude_config_path())
    asked = server(monkeypatch, {})
    with pin.around_a_pin(switcher):
        pass
    assert active(switcher) == recorded
    assert asked == []


def test_only_a_pin_keeps_the_name_and_records(switcher, monkeypatch, capsys):
    signed_in_by_hand(switcher, "1", "1")
    real_package(monkeypatch)
    monkeypatch.setattr(pin, "around_a_pin", lambda _s: pytest.fail("a view"))
    with pytest.raises(SystemExit):
        cli._pin_command([])
    assert active(switcher) == 2


def exported(switcher, tmp_path, account: str | None) -> dict:
    """``{slot: refresh token}`` of what ``cswap export`` writes."""
    out = tmp_path / "accounts.json"
    transfer.export_accounts(switcher, str(out), account)
    return {one["number"]: one["credentials"]["claudeAiOauth"]["refreshToken"]
            for one in read(out)["accounts"]}


@pytest.mark.parametrize("account", [None, "2"])
@pytest.mark.parametrize("answers", [False, True])
@pytest.mark.parametrize("login", ["rot1", "3x"])
def test_export_files_no_other_login_under_a_left_name(
        switcher, monkeypatch, capsys, tmp_path, login, answers, account):
    left_with_the_pins_name(switcher, monkeypatch, capsys, login)
    server(monkeypatch,
           {f"sk-{login}": says(OWNER[login])} if answers else {})

    assert exported(switcher, tmp_path, account)[2] == "rt-2"


@pytest.mark.parametrize("answers", [False, True])
def test_export_takes_the_left_names_own_login_on_the_servers_word(
        switcher, monkeypatch, capsys, tmp_path, answers):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "2x")
    server(monkeypatch, {"sk-2x": says("2")} if answers else {})

    wrote = exported(switcher, tmp_path, "2")

    assert wrote == {2: "rt-2x" if answers else "rt-2"}
    said = capsys.readouterr().err
    assert ("exported from its stored backup" in said) is not answers


@pytest.mark.parametrize("login", ["rot1", "3x", "2x"])
def test_run_asks_whose_login_a_left_name_covers(
        switcher, temp_home, monkeypatch, capsys, login):
    left_with_the_pins_name(switcher, monkeypatch, capsys, login)
    server(monkeypatch, {f"sk-{login}": says(OWNER[login])})
    launched: list = []

    def launch(_manager, _claude, _args, env):
        launched.append(env)
        raise SystemExit(0)

    monkeypatch.setattr(
        "claude_swap.session.shutil.which", lambda _name, **_kw: "claude")
    monkeypatch.setattr(SessionManager, "_exec", launch)
    monkeypatch.setattr(SessionManager, "setup_session", lambda *_a, **_kw: (
        temp_home / "session", "2", who("2")["emailAddress"]))

    with pytest.raises(SystemExit):
        SessionManager(switcher).run("2", [])

    # Plain claude on the default login only where that login is account 2's.
    assert ("CLAUDE_CONFIG_DIR" not in launched[0]) is (login == "2x")


def signs_in(switcher, monkeypatch, num: str, *args) -> None:
    """``cswap login``, where the sign-in returns ``num``'s new login."""
    account = who(num)
    result = signin.SignIn(
        email=account["emailAddress"], organization_name="",
        organization_uuid=account["organizationUuid"],
        account_uuid=account["accountUuid"], credentials=creds(f"{num}n"),
        config=json.dumps({"oauthAccount": account}))
    monkeypatch.setattr(signin, "run", lambda *_a, **_kw: result)
    switcher.login_account(*args, open_browser=True)


@pytest.mark.parametrize("by_number", [False, True])
@pytest.mark.parametrize("proof", ["server", "stored", None])
def test_a_sign_in_as_the_left_name_leaves_another_accounts_login_live(
        switcher, monkeypatch, capsys, proof, by_number):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "3x")
    if proof == "stored":  # account 3's stored login is the live one
        switcher._write_account_credentials(
            "3", who("3")["emailAddress"], switcher._read_credentials())
    server(monkeypatch, {"sk-3x": says("3")} if proof == "server" else {})

    signs_in(switcher, monkeypatch, "2", *["2"] * by_number)

    assert grant(switcher._read_credentials()) == "rt-3x"
    assert stored(switcher)["2"] == "rt-2n"
    said = capsys.readouterr().out
    assert "Updated credentials" in said
    assert "Claude Code now uses" not in said
    # Said only where nothing shows whose the login is.
    assert ("cswap switch 2 --force" in said) is (proof is None)


@pytest.mark.parametrize("by_number", [False, True])
def test_a_sign_in_as_the_account_in_use_under_a_left_name_knows_it_is(
        switcher, monkeypatch, capsys, by_number):
    """Account 3's stored login is live, under the name of account 2."""
    left_with_the_pins_name(switcher, monkeypatch, capsys, "3x")
    switcher._write_account_credentials(
        "3", who("3")["emailAddress"], switcher._read_credentials())

    signs_in(switcher, monkeypatch, "3", *["3"] * by_number)

    # As without a left name: kept, or replaced where its number was named.
    assert grant(switcher._read_credentials()) == (
        "rt-3n" if by_number else "rt-3x")
    assert stored(switcher)["3"] == ("rt-3n" if by_number else "rt-3x")


def test_a_sign_in_as_the_left_names_own_login_replaces_it_on_the_servers_word(
        switcher, monkeypatch, capsys):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "2x")
    server(monkeypatch, {"sk-2x": says("2")})

    signs_in(switcher, monkeypatch, "2", "2")

    assert grant(switcher._read_credentials()) == "rt-2n"


def test_a_sign_in_as_the_pinned_account_offers_no_switch(
        switcher, monkeypatch, capsys):
    """Under a pin the config's name is meant to differ from the login."""
    switcher._write_json(
        switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    sign_in(switcher, "rot1")
    server(monkeypatch, {})

    signs_in(switcher, monkeypatch, "2", "2")

    assert "--force" not in capsys.readouterr().out


# The second is what Claude Code leaves when a refresh is rejected.
NO_TOKEN = {"signed out": "", "emptied": json.dumps(
    {"claudeAiOauth": {"accessToken": "", "refreshToken": ""}})}


def leave_no_token(switcher, how: str) -> str:
    if NO_TOKEN[how]:
        switcher._write_credentials(NO_TOKEN[how])
    else:
        if switcher.platform is Platform.MACOS:  # the login is the item
            macos_keychain.delete_password(
                "Claude Code-credentials",
                macos_keychain.keychain_account_name())
        get_credentials_path().unlink(missing_ok=True)
    left = switcher._read_credentials()
    assert left == NO_TOKEN[how]
    return left


@pytest.mark.parametrize("by_number", [False, True])
@pytest.mark.parametrize("store", NO_TOKEN)
def test_a_sign_in_as_the_left_name_over_no_token_goes_live(
        switcher, monkeypatch, capsys, store, by_number):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "3x")
    leave_no_token(switcher, store)
    # Without its number, only a login marked dead is replaced.
    monkeypatch.setattr(switcher, "_slot_token_dead", lambda *_a: True)

    signs_in(switcher, monkeypatch, "2", *["2"] * by_number)

    assert grant(switcher._read_credentials()) == "rt-2n"
    assert "Claude Code now uses" in capsys.readouterr().out


@pytest.mark.parametrize("read_as", [
    ActiveCredentials(None, False),
    ActiveCredentials("", True, True),
    ActiveCredentials(NO_TOKEN["emptied"], False, True),
], ids=["read error", "keychain unavailable", "a fallback's"])
def test_a_store_not_read_for_certain_is_not_taken_to_hold_no_token(
        switcher, monkeypatch, capsys, read_as):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "3x")
    before = leave_no_token(switcher, "signed out")
    monkeypatch.setattr(switcher, "_read_active_credentials", lambda: read_as)

    signs_in(switcher, monkeypatch, "2", "2")

    assert switcher._read_credentials() == before
    assert stored(switcher)["2"] == "rt-2n"


def dated(num: str) -> dict:
    """A sign-in date of slot ``num``'s own, far apart from the others'."""
    return {"refreshTokenExpiresAt": 4_000_000_000_000 + int(num) * 86_400_000}


def date_the_backups(switcher, *nums: str) -> None:
    for num in nums:
        switcher._write_account_credentials(
            num, who(num)["emailAddress"], creds(num, **dated(num)))


def posted_from_another_profile(switcher, temp_home, monkeypatch) -> list:
    """The grants a usage pass posts, in a terminal that reads another
    profile and finds every access token expired."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(temp_home / "second"))
    posted: list = []

    def refresh(credentials, *_a, **_kw):
        posted.append(grant(credentials))
        return oauth.RefreshOutcome(None, "invalid_grant")

    def fetch(num, email, credentials, *_a, refresh_via=None, **_kw):
        if refresh_via:  # as for an expired login
            refresh_via(num, email, credentials)
        return oauth.UsageOutcome({})

    monkeypatch.setattr(oauth, "try_refresh_oauth_credentials", refresh)
    monkeypatch.setattr(oauth, "try_fetch_usage_for_account", fetch)
    switcher.usage_entries_by_account()
    return posted


@pytest.mark.parametrize("dates", [True, False])
def test_another_profile_spends_no_grant_the_default_login_holds_under_a_left_name(
        switcher, temp_home, monkeypatch, capsys, dates):
    """``cswap add`` files account 3's login into its slot, and the config keeps
    the name of account 2. Undated, only the slot that stores the very login
    says it is not another's."""
    if dates:
        date_the_backups(switcher, "1", "2")
    left_with_the_pins_name(
        switcher, monkeypatch, capsys, "3x", **(dated("3") if dates else {}))
    server(monkeypatch, {"sk-3x": says("3")})
    switcher.add_account()
    assert name_in(switcher._get_claude_config_path()) == "user2"

    posted = posted_from_another_profile(switcher, temp_home, monkeypatch)

    assert "rt-1" in posted and "rt-3x" not in posted


@pytest.fixture
def mac(monkeypatch) -> None:
    """macOS over the in-memory Keychain. Ahead of ``switcher``, which reads
    the platform once."""
    monkeypatch.setattr(
        Platform, "detect", classmethod(lambda _c: Platform.MACOS))


# The Keychain item and the login file of the default profile, and the grants
# then free to post. An item of None cannot be read.
DEFAULT_STORES = {
    "older login": (
        creds("old", refreshTokenExpiresAt=1_000_000),
        creds("2", **dated("2")), ["rt-1", "rt-3"]),
    "blanked": (
        NO_TOKEN["emptied"], creds("2", **dated("2")), ["rt-1", "rt-3"]),
    "blanked, its date kept": (
        json.dumps({"claudeAiOauth": {
            "accessToken": "", "refreshToken": "", **dated("1")}}),
        creds("2", **dated("2")), ["rt-1", "rt-3"]),
    "undated": (creds("1"), creds("2", **dated("2")), ["rt-3"]),
    "file undated": (creds("1", **dated("1")), creds("2"), ["rt-3"]),
    "file undated, in no slot": (
        creds("1", **dated("1")), creds("old"), []),
    "file half-written": (
        creds("1", **dated("1")), creds("2", **dated("2"))[:40], []),
    "unreadable": (None, creds("2", **dated("2")), []),
}


@pytest.mark.parametrize("stores", DEFAULT_STORES)
@pytest.mark.parametrize("name", ["left", "pinned"])
def test_another_profile_spends_no_grant_either_default_store_holds(
        mac, switcher, temp_home, monkeypatch, capsys, block_real_keychain,
        name, stores):
    """The config rightly names account 2, once or still pinned."""
    item, file, free = DEFAULT_STORES[stores]
    if name == "left":
        left_with_the_pins_name(switcher, monkeypatch, capsys, "2x")
    else:
        switcher._write_json(
            switcher._get_claude_config_path(), {"oauthAccount": who("2")})
    date_the_backups(switcher, "1", "2", "3")
    service = "Claude Code-credentials"
    account = macos_keychain.keychain_account_name()
    block_real_keychain.set_password(service, account, item or "")
    (temp_home / ".claude" / ".credentials.json").write_text(file)
    if item is None:
        def get_password(name, *args, **kwargs):
            if name == service:
                raise macos_keychain.KeychainError("locked")
            return block_real_keychain.get_password(name, *args, **kwargs)

        monkeypatch.setattr(macos_keychain, "get_password", get_password)

    posted = posted_from_another_profile(switcher, temp_home, monkeypatch)

    # A login that cannot be read or compared counts as every slot's.
    assert sorted(posted) == free


def test_another_profile_spends_no_grant_beside_a_half_written_login_file(
        switcher, temp_home, monkeypatch, capsys):
    left_with_the_pins_name(switcher, monkeypatch, capsys, "2x")
    date_the_backups(switcher, "1", "2", "3")
    (temp_home / ".claude" / ".credentials.json").write_text(creds("2x")[:40])

    assert posted_from_another_profile(switcher, temp_home, monkeypatch) == []


def beside_an_undated_login(switcher, temp_home, monkeypatch, capsys):
    """Another profile's terminal, an undated default login that no slot
    stores. Returns whether that login counts as slot 1's."""
    left_with_the_pins_name(switcher, monkeypatch, capsys, "old")
    date_the_backups(switcher, "1")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(temp_home / "second"))
    return lambda: switcher._is_default_login_from_another_profile(
        who("1")["emailAddress"], who("1")["organizationUuid"], "1")


def test_an_undated_login_is_the_slots_when_the_roster_cannot_be_read(
        switcher, temp_home, monkeypatch, capsys):
    judged = beside_an_undated_login(switcher, temp_home, monkeypatch, capsys)

    def unreadable():
        raise ConfigError("unreadable")

    monkeypatch.setattr(switcher, "_get_sequence_data", unreadable)

    assert judged()


def test_a_slots_own_backup_does_not_make_an_undated_login_anothers(
        switcher, temp_home, monkeypatch, capsys):
    """As where slot 1's backup is rewritten between the two reads of it."""
    judged = beside_an_undated_login(switcher, temp_home, monkeypatch, capsys)
    monkeypatch.setattr(
        switcher, "_backup_holds_login", lambda _a, num, _held: num == "1")

    assert judged()
