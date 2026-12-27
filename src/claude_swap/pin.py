"""Cloud pin: keep Remote Control and Artifacts on one account.

cswap swaps the on-disk credential, so *everything* follows the swap —
including two things that are not inference and that you usually want to stay
put:

- **Remote Control** — a session's owner is fixed at creation by whichever
  bearer created it. Swap accounts and the phone/web loses the session.
- **Artifacts** — owned by the publishing bearer. After a swap a republish
  403s and the artifact "disappears" from the account you are logged into.

Claude Code resolves all of these through one credential accessor and has no
per-operation token selector, so splitting auth per operation inside a single
session means intercepting the requests. That interception lives in a separate
package (``cswap-pin``, installed via the ``pin`` extra) rather than here.

This module is cswap's side of it, a connector: it finds the package, asks it,
and reads cswap's own pin record. What it does by itself is what must work when
the package cannot be asked: undo the wiring the package left in
``.claude.json``, and name the right account while a config is under a pin.

Import-safe without ``cswap-pin``: the dependency is imported lazily inside the
entry points, exactly as :mod:`claude_swap.menubar` does with ``rumps``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import sys
from contextvars import ContextVar
from types import ModuleType

from claude_swap.exceptions import ClaudeSwitchError

_logger = logging.getLogger("claude-swap")

# In the backup folder. The pin makes it, and only `cswap purge` removes it.
PIN_DIRNAME = "pin-proxy"
PIN_IDENTITY_FILENAME = "pin-identity.json"
# Beside settings.json: one host's opt-out of a record shared between machines.
PIN_CLEARED_FILENAME = "pin-cleared"

# The live login fits no slot that can be proven.
UNKNOWN = ("an unknown account", "", "")


def _certdir(switcher):
    """Where the pin keeps its own files. The ONLY spelling of this path.

    `test_the_certdir_literal_appears_exactly_once` enforces that, because a
    prose claim about a grep is a claim nothing checks: this docstring made
    one twice while other call sites still built the path themselves."""
    from pathlib import Path

    return Path(switcher.backup_dir) / PIN_DIRNAME


def has_run(switcher) -> bool:
    """Whether a pin was ever set on this machine. One ``stat``."""
    return os.path.isdir(_certdir(switcher))


def stands(switcher) -> bool:
    """Whether the config's account name may be the pin's. Never raises. Either
    source alone counts: a failed re-pin drops the identity file, another
    machine drops the record."""
    if not has_run(switcher):
        return False
    from claude_swap import settings

    try:
        root = switcher.backup_dir
        if (root / PIN_DIRNAME / PIN_IDENTITY_FILENAME).exists():
            return True
        if (root / PIN_CLEARED_FILENAME).exists():
            return False
        section = settings._read_raw(settings.settings_path(root))["remoteControl"]
        return bool(section["pinnedEmail"])
    except Exception:  # noqa: BLE001 - a hand-edited file must not break a command
        return False


# -- the wiring, and its undo -------------------------------------------------
# The pin writes its proxy into the `env` block of `.claude.json`, which Claude
# Code applies at boot, so a wiring naming a dead port strands every new
# session. The case to undo it in is the package being broken or gone: the undo
# and everything that decides whether it runs live here and ask it for nothing.
#
# A receipt says which env keys the pin wrote and what they displaced: a file
# of the config's own under the account store, or, from an older pin, two keys
# inside the config. Both are read. It outlives a wiring the user removed or
# changed by hand, so it counts only for what the env block still shows as the
# pin's.

_WIRE_MARK = "_cswapPinWiredKeys"
_PROXY_KEYS = ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")

# What the launch path waits for a config lock and for one connect: far below
# the human defaults. A lock it gives up on is tried by the next launch.
_LAUNCH_LOCK_BUDGET_S = 0.5
_LAUNCH_PROBE_S = 0.2

# A port is dead when this many connects in a row fail, this far apart: they
# outlast a momentary gap, and unwiring a live daemon unpins the machine.
_DEAD_PROBES = 3
_DEAD_PROBE_GAP_S = 1.0


def _each_config(level: int = logging.DEBUG):
    """Both global configs, in read order, de-duplicated.

    A getter can raise (``Path.home()`` with HOME unset and no passwd entry),
    and ``heal`` promises never to: a config that cannot be located has no
    opinion, and never abandons the other. Only `clear_wiring` raises ``level``
    to WARNING, since its answer claims only the paths it reached; the other
    walks run on every tick, where a warning would bury the log.
    """
    from claude_swap.paths import (
        get_default_global_config_path,
        get_global_config_path,
    )

    seen = set()
    for get in (get_global_config_path, get_default_global_config_path):
        try:
            path = get()
        except Exception as exc:  # noqa: BLE001 (unresolvable: no opinion)
            # `stacklevel=2` names the walk's consumer, not this generator.
            _logger.log(level, "%s could not be resolved: %s",
                        get.__name__, exc, stacklevel=2)
            continue
        if path in seen:
            continue
        seen.add(path)
        yield path


def _read_config(path) -> "dict | None":
    """One config's content, None when it cannot be read as a JSON object."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _ledger_path(config_path):
    """The receipt for ``config_path``, under the account store.

    One per config, named by the path's hash: a `cswap run` from a session
    terminal wires that session's copy, and a shared receipt would put one
    config's displaced values back into the other.
    """
    import hashlib

    from claude_swap.paths import get_backup_root

    key = hashlib.sha256(str(config_path).encode("utf-8")).hexdigest()[:16]
    return get_backup_root() / "pin-wiring" / f"{key}.json"


def _read_ledger(config_path) -> dict:
    """The receipt's content, ``{}`` when there is none to read."""
    try:
        path = _ledger_path(config_path)
    except Exception as exc:  # noqa: BLE001 (no backup root means no pin)
        _logger.debug("no pin receipt path for %s: %r", config_path, exc)
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}  # every machine never pinned: silent
    except Exception as exc:  # noqa: BLE001
        # Present and unreadable hides a LIVE wiring from heal, purge and
        # --ensure at once, so the operator hears about it.
        _logger.warning(
            "%s exists but could not be read (%s), so it is treated as no pin "
            "receipt. If a pin IS wired, heal/purge/--ensure will all report "
            "nothing to do while the env block still names its proxy.",
            path, exc)
        return {}
    return raw if isinstance(raw, dict) else {}


def _leads_to(value, port: str) -> bool:
    """Whether an env value is a proxy at ``port`` (a pattern) on this machine."""
    return bool(re.search(
        rf"(?:^|//|@)(?:127\.0\.0\.1|localhost|\[::1\]):(?:{port})(?!\d)",
        str(value), re.I))


def _pins_ca(env: dict) -> bool:
    """Whether the env block's CA file is one in the pin's folder."""
    from pathlib import Path

    return PIN_DIRNAME in Path(str(env.get("NODE_EXTRA_CA_CERTS", ""))).parts


def _theirs(env: dict, port: int) -> set:
    """The names whose value is the user's by now: a proxy that does not lead
    to ``port`` on this machine, and a CA file outside the pin's folder."""
    theirs = {k for k in _PROXY_KEYS if not _leads_to(env.get(k, ""), str(port))}
    if not _pins_ca(env):
        theirs.add("NODE_EXTRA_CA_CERTS")
    return theirs


def _wiring(path, raw: "dict | None" = None) -> "tuple[dict, dict, int | None] | None":
    """The pin wiring one config carries, or None.

    ``(keys, displaced, port)``: ``{env key: the value a clear puts back, or
    None}``, everything the wiring displaced, and the port it names. Keys and
    displaced values come from ONE place, the config's receipt or, when that
    names no keys, the marker inside the config. The port is the env block's
    own: a receipt outlives its wiring, so its port says nothing about the env.

    No ``CSWAP_PIN_PORT`` in the env block is no wiring. What `_theirs` names
    is in neither dict. A port that is no port number cannot judge a value, so
    then the whole receipt counts and a clear can still take the wiring out.
    """
    if raw is None:
        raw = _read_config(path)
        if raw is None:
            return None
    env = raw.get("env")
    if not isinstance(env, dict) or "CSWAP_PIN_PORT" not in env:
        return None
    for source in (_read_ledger(path), raw):
        mark = source.get(_WIRE_MARK)
        # A list naming no key is no wiring: it cannot say what is the pin's.
        mark = [k for k in mark if isinstance(k, str)] \
            if isinstance(mark, list) else []
        if mark:
            break
    else:
        return None
    saved = source.get(f"{_WIRE_MARK}Saved")
    saved = saved if isinstance(saved, dict) else {}
    # Range-checked here: a connect outside 1-65535 raises no OSError.
    try:
        port = int(env["CSWAP_PIN_PORT"])
    except (TypeError, ValueError, OverflowError):
        port = 0
    port = port if 0 < port <= 65535 else None
    if port:
        theirs = _theirs(env, port)
        mark = [k for k in mark if k not in theirs]
        saved = {k: v for k, v in saved.items() if k not in theirs}
    # A displaced block naming CSWAP_PIN_PORT is itself a pin wiring, not the
    # user's: none of it counts as put back.
    put_back = {} if "CSWAP_PIN_PORT" in saved else saved
    keys = {k: put_back.get(k) for k in mark}
    return keys, saved, port


def wired_env_keys(_switcher=None) -> dict:
    """``{config path: {env key: value a clear puts back, or None}}`` for every
    wired config. Read BEFORE anything unwires: afterwards no receipt says which
    keys were wired. The values can hold a proxy password, so they never go
    into a message or a log.
    """
    return {path: found[0] for path in _each_config() if (found := _wiring(path))}


def _wiring_present(_switcher) -> bool:
    """Does either config still carry a pin wiring?"""
    return bool(wired_env_keys(_switcher))


def env_keys_survive(before: dict) -> dict:
    """``{config path: the keys still in its env}`` for what `wired_env_keys`
    read, empty when nothing is left.

    Asks the env block, not the receipt: a receipt can be emptied over an env
    that stays, and the env is what strands a launch. A config that cannot be
    read counts as left.
    """
    left = {}
    for path, keys in before.items():
        raw = _read_config(path)
        if raw is None:
            left[path] = list(keys)
            continue
        env = raw.get("env")
        # A dict or nothing: `key in "a string"` is a substring test.
        env = env if isinstance(env, dict) else {}
        if still := [k for k, old in keys.items() if k in env and env[k] != old]:
            left[path] = still
    return left


def clear_wiring(switcher, timeout: float | None = None, *, only=None,
                 before: "dict | None" = None, unsplice=None) -> dict:
    """The undo: put each config back to what it was before the pin wired it.

    Returns ``{config path: keys still in its env}``, empty when nothing is
    left. It touches no proxy, no daemon and no credential: only keys the pin
    recorded, restoring what they displaced, so a proxy set beforehand comes
    back, and one set since stays (`_wiring`). A receipt whose config is not
    wired is emptied.

    ``only`` narrows it to ``{config path: the port found dead on it}``: one
    that names another port under the lock is left, and dropped from ``only``
    and from the answer. ``before`` is a `wired_env_keys` read
    taken earlier, whose keys are checked too. ``unsplice`` is
    ``(names_pin, logins, asked)`` for `_config_logins`: a config whose name
    passes ``names_pin`` gets its own login's name in the same write, since
    identity and env block share one file and one lock. A name the server gave
    is written only while that profile still holds the login asked about.
    ``timeout`` is the TOTAL lock wait.
    """
    import time

    from claude_swap.claude_locks import DEFAULT_TIMEOUT_S, proper_lockfile

    # Read before anything is written: afterwards no receipt names the keys.
    wired = {**wired_env_keys(switcher), **(before or {})}
    paths = list(_each_config(logging.WARNING))
    if only is not None:
        paths = [p for p in paths if p in only]
        wired = {p: keys for p, keys in wired.items() if p in only}

    deadline = time.monotonic() + (DEFAULT_TIMEOUT_S if timeout is None else timeout)
    for i, path in enumerate(paths):
        # A share of what is left, so a held config cannot starve a free one;
        # a free lock is taken even with nothing left.
        share = max(0.0, deadline - time.monotonic()) / (len(paths) - i)
        try:
            with proper_lockfile(path.parent / (path.name + ".lock"), timeout=share):
                raw = _read_config(path)
                if raw is None:
                    continue
                found = _wiring(path, raw)
                if only is not None and found and found[2] != only[path]:
                    del only[path]
                    wired.pop(path, None)
                    continue
                # THE PINNED NAME: left spliced with no record of a pin, the
                # config is read literally and the next switch backs the live
                # credential up under the pinned account's slot.
                current = raw.get("oauthAccount")
                names_pin, logins, asked = unsplice or (None, {}, {})
                login = logins.get(path)
                unspliced = bool(
                    login and names_pin and names_pin(current)
                    and not _same_account(current, login)
                    and (path not in asked
                         or _still_holds(switcher, path, asked[path])))
                if unspliced:
                    raw["oauthAccount"] = login
                if found:
                    keys, saved, _port = found
                    env = raw.get("env")
                    env = {k: v for k, v in env.items() if k not in keys} \
                        if isinstance(env, dict) else {}
                    env.update(saved)
                    # Both places: a marker left in the config would claim a
                    # wiring that is gone.
                    raw.pop(_WIRE_MARK, None)
                    raw.pop(f"{_WIRE_MARK}Saved", None)
                    if env:
                        raw["env"] = env
                    else:
                        raw.pop("env", None)
                if found or unspliced:
                    # The switcher's writer: atomic and 0600, and this file
                    # can hold credentials.
                    switcher._write_json(path, raw)
                if found or _read_ledger(path).get(_WIRE_MARK):
                    # The config first, then the receipt. EMPTIED, not deleted:
                    # the package's `_read_ledger` stops at an emptied one and
                    # goes on to the config's marker past a missing one. Its
                    # heal and clear go on to it either way, as `_wiring` does.
                    _empty_ledger(switcher, path)
        except Exception as exc:  # noqa: BLE001
            # Skips THIS file, never the other one.
            _logger.warning("%s could not be unwired: %s", path, exc)
    return env_keys_survive(wired)


def _empty_ledger(switcher, config_path) -> None:
    """Record "not wired" in the receipt. A failure is logged, not raised: the
    config is clean already."""
    try:
        receipt = _ledger_path(config_path)
    except Exception:  # noqa: BLE001 (no backup root means no receipt)
        return
    try:
        receipt.parent.mkdir(parents=True, exist_ok=True)
        switcher._write_json(receipt, {_WIRE_MARK: []})
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "%s could not be emptied (%s), so it still names env keys of %s",
            receipt, exc, config_path)


def _dead_ports(ports: set, connect_timeout: float) -> set:
    """Those of ``ports`` no connect reaches in `_DEAD_PROBES` rounds."""
    import socket
    import time

    for attempt in range(_DEAD_PROBES):
        if not ports:
            break
        if attempt:
            time.sleep(_DEAD_PROBE_GAP_S)
        for port in list(ports):
            try:
                socket.create_connection(
                    ("127.0.0.1", port), timeout=connect_timeout).close()
            except OSError:
                continue
            ports.discard(port)
    return ports


def _undo_dead(switcher, connect_timeout: float,
               lock_timeout: float | None) -> "dict | None":
    """Undo the wirings whose own port is dead; a live or portless one stays.
    None when there is none to undo, else what `clear_wiring` answers."""
    ports = {path: w[2] for path in _each_config() if (w := _wiring(path))}
    dead = _dead_ports({p for p in ports.values() if p}, connect_timeout)
    only = {path: port for path, port in ports.items() if port in dead}
    if not only:
        return None
    left = clear_wiring(switcher, lock_timeout, only=only)
    # Emptied: every one of them was re-wired since it was probed.
    return left if only else None


def _config_address(oauth) -> str:
    """``oauthAccount``'s ``emailAddress``, casefolded. "" when not a string.

    `.claude.json` is a file a human edits, and all THREE readers of this
    field casefold it: two on the clear path, whose contract is "never
    raises", and cswap-pin's `_config_already_names` on the rollback, where a raise is
    swallowed into a False that reports a clean rollback as a failure.
    """
    value = oauth.get("emailAddress")
    return value.casefold() if isinstance(value, str) else ""


def _config_names_the_pin(switcher, current: dict, pinned) -> bool:
    """Does this config's ``oauthAccount`` name the pinned account?

    THE RECORD AND THE CONFIG CAN SPEAK DIFFERENT VOCABULARIES for the org
    uuid. The record's ``pinnedOrganizationUuid`` is the ROSTER row's --
    `account_is_pinned` reads it that way -- while the splice writes the
    account's OWN ``oauthAccount``, which is what Claude Code compares a bridge
    owner against, with the row's organization added only where that one has
    none.

    So ask the WRITER. Whatever `identity_for_config` answers for the pinned
    account is what was spliced, and it carries an ``accountUuid`` -- a
    stronger key than the composite, and one the record does not hold.

    THE COMPOSITE REMAINS THE FALLBACK, because an address alone is not an
    account: the documented personal/org pattern puts one address in two
    slots, and an email-only test cannot tell a splice from a genuine /login
    into a same-address sibling.

    The address gate below is deliberately LOOSER than everything under it:
    it casefolds, because Claude Code round-trips ``emailAddress`` through
    its own login, while `_slot_for` and the row count match the roster
    exactly, as `_resolve_account_identifier` does.
    """
    if _config_address(current) != (pinned[0] or "").casefold():
        return False
    # THE SLOT, NEVER THE ADDRESS ALONE: given only an email,
    # `identity_for_config` falls to `_resolve_account_identifier`, which
    # RAISES on an address naming two slots. Every other caller here pairs
    # the two for that reason. No try needed -- `identity_for_config` wraps
    # its whole body in `except Exception: return None`.
    slot = _slot_for(switcher, pinned[0], pinned[1])
    mine = identity_for_config(switcher, email=pinned[0], num=slot) or {}
    uuid = mine.get("accountUuid")
    if uuid:
        return current.get("accountUuid") == uuid
    if slot is None:
        # NO SLOT PLUS AN AMBIGUOUS ADDRESS: the composite cannot arbitrate.
        # A record whose org names no roster row leaves both rows at this
        # address equally plausible, and an org-less sibling config satisfies
        # email-and-org while being a genuine /login. A stale name costs a
        # bridge; a wrong rewrite swaps the identity -- so decline.
        #
        # COUNTED, not inferred from a raise. `_resolve_account_identifier`
        # raises on this shape, but it raises on an unreadable `sequence.json`
        # too, and turning on the exception declines on a roster we merely
        # could not read -- narrowing the clear on the path that exists for
        # when things are broken. An unreadable roster is not ambiguity.
        try:
            rows = (switcher._get_sequence_data() or {}).get("accounts") or {}
            same = sum(1 for r in rows.values()
                       if isinstance(r, dict) and r.get("email") == pinned[0])
        except Exception:  # noqa: BLE001 — unreadable is not ambiguous
            same = 0
        if same > 1:
            # A clear leaves this name, and its message says so by address.
            _logger.warning(
                "the pin record names an address held by %d accounts and "
                "cannot say which; leaving oauthAccount alone", same)
            return False
    return (current.get("organizationUuid") or "") == (pinned[1] or "")


# THE ABSENCE MESSAGE STAYS HERE. It tells a user how to install the
# package, so it is the one thing that must read correctly when the
# package is missing —
# the same contract as `clear_wiring` and `wire_launch_env`.


def _install_hint() -> str:
    """How to install the extra, in a form that reaches THIS install.

    Not a constant, because `pip install` is wrong for the install method most
    users have. Under a uv tool install, pip puts a second copy in whatever pip
    is on PATH and the extra never reaches the tool's environment — the user
    follows the instruction, it succeeds, and the pin is still missing.
    `cswap upgrade` already solves this; reuse its detector rather than
    re-deriving it.

    THE ONE PLACE THAT DECIDES THE COMMAND, which is why the mapping is inline
    rather than in a helper of its own: a second hardcoded `uv tool install`
    once survived beside the derived hint and diverged from it on a pipx
    machine — one screen apart, both wrong for someone.
    `test_one_place_decides_the_install_command` enforces that by name.

    The README pointer is unconditional: the command resolves from the index,
    and a release that predates the extra only warns and installs without it.
    The installed metadata cannot speak for the index, so nothing here checks.
    """
    from claude_swap.update_check import _detect_install_method

    # `--force`: the install is usually there already, and uv and pipx take the
    # flag to act on one.
    how = {
        "uv": "uv tool install --force 'claude-swap[pin]'",
        "pipx": "pipx install --force 'claude-swap[pin]'",
    }.get(_detect_install_method() or "", "pip install 'claude-swap[pin]'")
    return (
        f"The cloud pin requires 'cswap-pin'. Install with: {how}. If that "
        "warns that claude-swap has no 'pin' extra, the release predates it: "
        "see the Install section of https://github.com/codeslake/cswap-pin#readme"
    )


def wire_launch_env(switcher, env: dict[str, str]) -> dict[str, str]:
    """``env`` for a child Claude Code, routed by the package when it can be.

    Never blocks a launch and never writes ``env``.
    """
    try:
        wired = _impl().launch_env(switcher, dict(env))
        # This reaches `os.execvpe`: None would give the child the parent's
        # environment, an empty one none, and a value that is not text would
        # raise there.
        if wired and isinstance(wired, dict) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in wired.items()
        ):
            return wired
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:  # noqa: BLE001 (a Rust panic is no Exception)
        pass
    # No answer from the package, which says nothing about the daemon: undo
    # only the wirings whose own port is dead.
    try:
        _undo_dead(switcher, _LAUNCH_PROBE_S, _LAUNCH_LOCK_BUDGET_S)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:  # noqa: BLE001
        pass
    return env


def _impl() -> ModuleType:
    """The pin implementation, or a clean error naming the fix.

    Raises the type the CLI already renders rather than letting an
    ``ImportError`` traceback out of a command the user typed.

    "Not installed" and "installed but broken" are separated by ``find_spec``
    instead of by catching ``ImportError``. Catching cannot tell them apart,
    and conflating them tells the user to install a package they already have
    when the real cause is, say, a missing ``cryptography``. A failure raised
    from inside a module that IS present propagates unchanged.
    """
    import importlib.util
    import sys

    # POSIX only, the same way the menu bar is macOS only. The proxy holds its
    # daemon lock with fcntl.flock and refcounts sessions through a FIFO
    # (os.mkfifo); neither exists on Windows, so an install there would fail at
    # first use with a ModuleNotFoundError from inside the dependency rather
    # than a sentence the user can act on. cswap itself advertises Windows
    # support (pyproject classifiers), so this has to be said, not assumed.
    if sys.platform == "win32":
        raise ClaudeSwitchError(
            "The cloud pin is not available on Windows: it needs POSIX file "
            "locks and FIFOs."
        )

    try:
        found = importlib.util.find_spec("cswap_pin.proxy") is not None
    except ImportError as exc:
        # find_spec has to IMPORT the parent package to read its __path__,
        # so a `cswap_pin/__init__.py` that raises surfaces here rather than
        # below. Swallowing it turns "your cryptography is broken" into
        # "install the package you already have". `e.name` tells them apart:
        # absent -> 'cswap_pin', broken root -> whatever it failed to import.
        if exc.name and not exc.name.startswith("cswap_pin"):
            raise
        found = False
    except ValueError:
        found = False
    if not found:
        raise ClaudeSwitchError(_install_hint())
    # NO RUNTIME VERSION FLOOR. The extra's floor lives in one place, the
    # `pin = ["cswap-pin>=X"]` requirement, exactly as the menubar extra
    # declares `rumps>=0.4.0` and then only asks whether the import works. A
    # hardcoded tuple here would need a pull request against THIS project for
    # every cswap-pin release, and a stale floor refuses a package the
    # installer just chose. Keeping a release out is an install-time job.
    return importlib.import_module("cswap_pin.proxy")


def _live_impl() -> ModuleType | None:
    """The implementation if it is usable RIGHT NOW, else None.

    Raises only ``KeyboardInterrupt``. Anything else out of the import means no
    usable package, including a ``BaseException`` from a broken Rust binding.

    Both display helpers below need the same thing: resolve the package, and
    treat every failure as "no pin" rather than an error. Callers that ACT on
    the pin use :func:`_impl` instead and report what it raises -- hiding a
    broken install is right for a badge and wrong for a command.

    ``invalidate_caches`` because a long-lived process caches each sys.path
    directory by mtime, so an install landing inside the same mtime tick stays
    invisible without it.

    NOT MEMOISED, deliberately. Under a TTL an install landing inside
    the window stays invisible until it expires. Measured, an uncached
    call is 185us against a 3000ms poll interval. Cache it when a
    measurement shows a tick that matters, not because the shape looks
    expensive.
    """
    import importlib

    importlib.invalidate_caches()
    try:
        return _impl()
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001
        return None


def is_available() -> bool:
    """Whether a usable pin package is here; the switcher asks."""
    return _live_impl() is not None


def pinned_email(switcher) -> str | None:
    """The pinned account's email, or None.

    The TUI's one question about the pin is "which account is it on", and
    None is the honest answer in every failure: no extra, no pin, a malformed
    pin file. With no extra there IS no pin, so a notice would be a permanent
    banner on machines that deliberately run without it, and an always-on
    warning is one people stop reading.
    """
    impl = _live_impl()
    if impl is None:
        return None
    try:
        pin = impl.load_pin(switcher.backup_dir)
    except Exception:  # noqa: BLE001 — a badge must not take the view down
        return None
    return pin[0] if pin else None


def account_is_pinned(identity, email: str, org_uuid: str) -> bool:
    """Is ``(email, org_uuid)`` the pinned account?

    THE COMPOSITE, and it is the badge's whole correctness. Two managed slots
    may share one address across organizations, so an email-only test lights
    BOTH rows -- and `pin_is_broken`/`pin_is_applying` are then read against
    whichever row matched first, rendering a healthy pin as broken on the
    sibling or a dead one as clean.

    ``org_uuid`` is normalised, never dropped: a roster row imported before the
    org fields existed carries "", which must still match a pin whose org is
    also "" and must not match one that has an org.
    """
    return identity is not None and (email, org_uuid or "") == identity


def pinned_identity(switcher) -> "tuple[str, str] | None":
    """The pinned account as `(email, organizationUuid)`, or None.

    THE COMPOSITE, because an email does not identify an account here: two
    managed slots may share one across organizations, and a person may hold a
    personal account at the same address as an org one. `_pinned_email_now`
    already returns both and `pinned_identity_email` discarded the second, so
    the only reader that could tell a splice from a genuine login as a
    same-email sibling was comparing on the half that does not decide.

    Never raises, for the reason `pinned_identity_email` documents.
    """
    try:
        return _pinned_email_now(switcher)
    except Exception:  # noqa: BLE001 — an optional extra cannot break a read
        return None


def _store_elsewhere(path) -> bool:
    """Whether the login read for the config at ``path`` can be another
    profile's: CLAUDE_SECURESTORAGE_CONFIG_DIR moves the store, and empty it
    is the default profile's."""
    from claude_swap.paths import get_default_global_config_path

    store = os.environ.get("CLAUDE_SECURESTORAGE_CONFIG_DIR")
    return store is not None and (
        store != "" or path != get_default_global_config_path())


def _default_profile_login(switcher) -> str:
    """The default profile's OAuth login, "" for none. Read by path and service
    name: every thread reads the Claude config variables of this process."""
    from claude_swap import macos_keychain
    from claude_swap.credentials import CLAUDE_CODE_KEYCHAIN_SERVICE, _blank_item
    from claude_swap.paths import get_default_claude_config_home
    from claude_swap.session import read_config_dir_credentials

    home = get_default_claude_config_home()
    with macos_keychain.fresh_reads():
        login = read_config_dir_credentials(
            str(home), strict_keychain=True,
            keychain_service=CLAUDE_CODE_KEYCHAIN_SERVICE)
    if not login:
        return ""
    # That read takes the Keychain item, and Claude Code may have written the
    # file since: then the file's login is the profile's.
    store = switcher._store
    login = store._fresher_plaintext_login(
        login, path=home / ".credentials.json",
        kc_mdat=lambda: store._active_oauth_keychain_mdat(
            CLAUDE_CODE_KEYCHAIN_SERVICE)) or login
    return "" if _blank_item(login) is not None else login


def _profile_login(switcher, data: dict, path) -> "tuple[str | None, str | None]":
    """``(slot, login)`` of the profile of the global config ``path``: the
    credential it holds, and the slot that one's account ids, a stored backup
    or its sign-in stamp name. A flagged or failed read of the store gives
    neither."""
    from claude_swap.credentials import ActiveCredentials
    from claude_swap.paths import get_global_config_path

    if _store_elsewhere(path):
        return None, None
    other = None
    if path != get_global_config_path():  # the default profile's
        # Read here: a raise is the caller's, never a label's slot.
        other = ActiveCredentials(_default_profile_login(switcher), False)
    # ("", "") is no label, so only the login itself names a slot.
    slot, active = switcher._active_slot(
        data, ("", ""), cached=False,
        read=None if other is None else lambda: other)
    active = active or other or switcher._read_active_credentials()
    if active.keychain_unavailable or active.degraded or not active.value:
        return None, None
    return slot, active.value


def _still_holds(switcher, path, login: str) -> bool:
    """Whether the profile of ``path`` holds ``login`` still. Where that cannot
    be read, it does not."""
    try:
        data = switcher._get_sequence_data() or {}
        return _profile_login(switcher, data, path)[1] == login
    except Exception as exc:  # noqa: BLE001 (the unwiring goes on)
        _logger.debug("no second read of %s: %s", path, _safe(exc))
        return False


def _server_name(switcher, token: str) -> "dict | None":
    """The ``oauthAccount`` of the account the server says ``token`` is for,
    None without an answer naming an address and an organization. A request,
    so never under a lock."""
    from claude_swap import oauth

    said = oauth.fetch_oauth_profile(token)
    if not said or not said["email"] or said["organizationUuid"] is None:
        return None
    email, org = said["email"], said["organizationUuid"]
    slot = _slot_for(switcher, email, org)
    stored = identity_for_config(switcher, email, slot) if slot else None
    if stored and stored.get("accountUuid") == said["uuid"]:
        return stored
    return {"emailAddress": email, "accountUuid": said["uuid"],
            "organizationUuid": org}


# Inside a clear, the server's answers by token: one request for each, the
# package's call of `_live_login_for_config` and a purge's check included.
_server_names: "ContextVar[dict | None]" = ContextVar("server_names", default=None)


@contextlib.contextmanager
def _keeping_server_answers():
    """One request for each token across what runs inside. Nested, the outer
    one's answers are kept."""
    held = _server_names.get()
    token = _server_names.set({} if held is None else held)
    try:
        yield
    finally:
        _server_names.reset(token)


# While a first pin runs, the ``oauthAccount`` a failed one puts back.
_name_before_pin: "ContextVar[dict | None]" = ContextVar(
    "name_before_pin", default=None)


def _config_logins(switcher, names_pin, asked: dict, paths=None) -> dict:
    """``{config path: the oauthAccount of the login its profile holds}``, None
    without proof. Never the recorded active slot or the config's own label.

    A config whose name passes ``names_pin`` and has no proof here has its
    token put to the server, so call this under no lock. ``asked`` gets the
    login each such answer was for.
    """
    from claude_swap import oauth

    answers = _server_names.get()
    answers = {} if answers is None else answers
    logins: dict = {}
    for path in paths or _each_config():
        logins[path] = None
        try:
            data = switcher._get_sequence_data() or {}
            slot, login = _profile_login(switcher, data, path)
            if slot:
                logins[path] = identity_for_config(
                    switcher, data["accounts"][slot]["email"], slot)
            elif login and names_pin and names_pin(
                    (_read_config(path) or {}).get("oauthAccount")):
                if token := oauth.extract_access_token(login):
                    if token not in answers:
                        answers[token] = _server_name(switcher, token)
                    logins[path], asked[path] = answers[token], login
        except Exception as exc:  # noqa: BLE001 (a name must not block a clear)
            _logger.debug("no login named for %s: %s", path, _safe(exc))
    return logins


def _names_pin(switcher, pinned):
    """A test of whether an ``oauthAccount`` names the pin: the recorded
    account ``pinned``, or with no record any account once pinned here. None
    when there is neither."""
    if pinned:
        return lambda account: isinstance(account, dict) and \
            _config_names_the_pin(switcher, account, pinned)
    listed = _pinned_accounts(switcher)
    if not listed:
        return None
    return lambda account: isinstance(account, dict) and any(
        account.get("accountUuid") == uuid
        and (not org or (account.get("organizationUuid") or org) == org)
        for uuid, org in listed)


def _same_account(one: dict, other: dict) -> bool:
    """Whether two ``oauthAccount`` carry one account's ids: the account uuid
    and the organization. One person's accounts share the uuid, so an
    organization only one of the two has tells them apart."""
    uuid = one.get("accountUuid")
    return bool(uuid) and other.get("accountUuid") == uuid and \
        (one.get("organizationUuid") or "") == \
        (other.get("organizationUuid") or "")


def _live_login_for_config(switcher) -> "dict | None":
    """The ``oauthAccount`` this terminal's config may be given, on the proof
    `_config_logins` asks for, else None, which the package reads as "leave the
    field alone". It calls this in its clear and in the rollback of a failed
    pin. While a first pin runs (`around_a_pin`) the answer is what that one
    kept for the rollback.
    """
    from claude_swap.paths import get_global_config_path

    if kept := _name_before_pin.get():
        return kept
    here = get_global_config_path()
    names_pin = _names_pin(switcher, pinned_identity(switcher))
    return _config_logins(switcher, names_pin, {}, [here])[here]


def _record_login_slot(switcher) -> None:
    """Record as active the slot of the login this profile holds: once a pin's
    name is in the config, the record stands in for that login.

    The login's own proof names the slot, else the config's label, unless the
    login's ids rule it out or it is an account once pinned here. With neither,
    or with no clean read, nothing is recorded. No server is asked."""
    from claude_swap import oauth
    from claude_swap.locking import FileLock
    from claude_swap.models import get_timestamp
    from claude_swap.paths import get_global_config_path

    with FileLock(switcher.lock_file):
        data = switcher._get_sequence_data() or {}
        slot, login = _profile_login(switcher, data, get_global_config_path())
        if login and not slot:
            identity = switcher._named_account()
            label = identity and switcher._find_account_slot(data, *identity)
            if label:
                row = data["accounts"][label]
                ids = oauth.login_account_ids(
                    switcher._store._without_stripped_ids(login))
                once = _names_pin(switcher, None)
                if not (ids and switcher._login_ids_fit_slot(row, *ids) is False
                        or once and once({
                            "accountUuid": row.get("uuid"),
                            "organizationUuid": row.get("organizationUuid")})):
                    slot = label
        if slot and data.get("activeAccountNumber") != int(slot):
            switcher._write_json(switcher.sequence_file, data | {
                "activeAccountNumber": int(slot),
                "lastUpdated": get_timestamp()})


@contextlib.contextmanager
def around_a_pin(switcher):
    """Around the package's pin. With no pin standing and no wiring left, the
    config's name is still the login's: record the login's slot, and keep the
    name for the package to put back should the pin fail. Where that name is an
    old pin's and the login is proven another's, the login's is kept instead.
    It refuses nothing."""
    from claude_swap.paths import get_global_config_path

    before = None
    try:
        if pinned_identity(switcher) is None and not _wiring_present(switcher):
            before = (_read_config(get_global_config_path()) or {}).get(
                "oauthAccount")
            # Raises in a session shell, whose login is not the one the list
            # records.
            switcher._refuse_session_shell()
            # An old pin's name is not put back over a login proven to be
            # another's. No server.
            if names_once_pinned(switcher, before):
                here = get_global_config_path()
                before = _config_logins(
                    switcher, None, {}, [here])[here] or before
            _record_login_slot(switcher)
    except Exception as exc:  # noqa: BLE001 (the pin goes ahead)
        _logger.warning("The login's slot was not recorded: %s", _safe(exc))
    token = _name_before_pin.set(before)
    try:
        yield
    finally:
        _name_before_pin.reset(token)


def was_pinned_here(switcher, account: dict) -> bool:
    """Whether an ``oauthAccount`` names an account once pinned here."""
    names = _names_pin(switcher, None)
    return bool(names and names(account))


def names_once_pinned(switcher, account: dict) -> bool:
    """Whether ``account``, what this terminal's config names, is an account
    once pinned here that nothing on this machine shows the live login to be.
    A clear can leave such a name."""
    from claude_swap.paths import get_global_config_path

    if not was_pinned_here(switcher, account):
        return False
    here = get_global_config_path()
    login = _config_logins(switcher, None, {}, [here])[here]
    return not (login and _same_account(login, account))


def identity_move_is_not_a_login(switcher, before, now) -> bool:
    """Did `oauthAccount` move for a PIN reason rather than a `/login`?

    In the seam, not on the switcher: a second `def` of this name on
    `ClaudeAccountSwitcher` is a redefinition, not an overlay, and which body
    survives depends on the order two branches merge: a `return False` stub
    defined later silently wins over the real body, while each branch passes
    its own tests.

    Under a pin the field has a second writer: the switch splices the pinned
    identity in, and the daemon's carry writes the account now signed in, so it
    swings between the two with nobody logging in. A guard that samples it
    twice and refuses on a difference refuses on the swing.

    The carry moves the CONFIG and nothing else, while a `/login` replaces the
    credential too. So the move is benign only when one of the two samples is
    the pinned identity AND the live credential is still the active slot's.

    FALSE when it cannot tell -- the safe direction here, because this answer
    only ever SUPPRESSES a refusal and a refusal writes nothing.
    """
    try:
        pinned = pinned_identity(switcher)
    except Exception:  # noqa: BLE001 — a tidy question must not raise here
        return False
    if not pinned:
        return False
    pair = tuple(pinned)[:2]
    if pair not in {tuple(t or ())[:2] for t in (before, now) if t}:
        return False        # neither sample is the pin — not our doing
    data = switcher._get_sequence_data() or {}
    recorded = data.get("activeAccountNumber")
    if recorded is None:
        return False
    slot = (data.get("accounts") or {}).get(str(recorded))
    if not isinstance(slot, dict) or not slot.get("email"):
        return False
    return switcher._live_credential_is(str(recorded), slot["email"]) is True


def _slot_for(switcher, email: "str | None", org_uuid: "str | None"):
    """The roster slot for ``(email, org_uuid)``, or None when it cannot tell.

    Callers pass this to :func:`identity_for_config` so it never has to resolve
    an ADDRESS. `_resolve_account_identifier` raises on an address that names
    two slots, and that raise becomes a silent "leave the config alone" -- on
    the one roster shape the composite key exists for.

    None is honest: the caller then gets today's behaviour rather than a wrong
    slot.
    """
    if not email:
        return None
    try:
        return switcher._find_account_slot(
            switcher._get_sequence_data() or {}, email, org_uuid or "")
    except Exception:  # noqa: BLE001 — a lookup must not break a repair
        return None


def identity_for_config(switcher, email: str | None = None,
                        num: str | None = None) -> "dict | None":
    """The `oauthAccount` the config should name while a pin is set, or None.

    ``email`` asks about a DIFFERENT account than the one currently recorded.
    Callers that pass it: in cswap-pin, the rollback, because by then the
    record has already been overwritten by the pin that failed,
    ``set_pin``, because this argument is evaluated BEFORE ``apply_pin``
    writes the record, ``repin_current``, which re-pins ``email`` and
    must not read the record for it, and ``heal_pin``; and here,
    `_config_names_the_pin`, `_config_logins` and `_server_name`, each with an
    address it has already read.

    ``num`` is a slot the caller already resolved, and passing it skips the
    lookup. `_resolve_account_identifier` RAISES when one address matches two
    slots -- cswap's documented personal+org pattern -- and the function-wide
    except turns that into ``None``, meaning "leave the config alone". So on
    exactly the roster the composite work exists for, the splice did nothing.

    It belongs here rather than in the package: `_pinned_email_now` must never
    ask the package, because the clear path has to work when the package is
    what is broken, and the remaining steps read cswap's OWN backup store.

    None on every doubt -- no pin, no stored config for it, an unreadable
    record. An optional feature must never be able to block a switch.
    """
    try:
        ident = pinned_identity(switcher)
        asked = email                    # an address the CALLER named
        email = email or (ident[0] if ident else None)
        if not email:
            return None
        if num is None and asked is None and ident:
            # The COMPOSITE, not the address, when the address is the pin's
            # own: `_resolve_account_identifier` raises on an address naming
            # two slots, the caller-wide `except` turns that into None, and
            # None here writes the account being switched TO as the bridge
            # owner. Only when `asked` is None -- a caller naming a different
            # address is asking about another account, whose org is not ours.
            num = _slot_for(switcher, email, ident[1] if len(ident) > 1 else None)
        num = num or switcher._resolve_account_identifier(email)
        if not num:
            return None
        raw = switcher._read_account_config(str(num), email)
        oauth = json.loads(raw).get("oauthAccount") if raw else None
        row = ((switcher._get_sequence_data() or {})
               .get("accounts", {}).get(str(num)) or {})

        # A stored config can name another account (`_config_naming_slot`), and
        # the package can remember this one's person in another organization.
        # The list of accounts says whose an identity is, by address and
        # organization: it alone knows of a sibling. Where it has no such row
        # the two fields decide, never the account uuid, which an add in place
        # leaves as it was in the row. A row without an organization takes any
        # but one of an account pinned here, whose row can be gone. The server
        # can spell the remembered copy's address otherwise than the row does.
        def is_rows(said, any_address: bool = False) -> bool:
            if not isinstance(said, dict):
                return False
            address = said.get("emailAddress")
            theirs = said.get("organizationUuid")
            slot = _slot_for(switcher, address, theirs)
            if slot is not None:
                return slot == str(num)
            own = row.get("organizationUuid")
            return (any_address and bool(address)
                    or address == (row.get("email") or email)) \
                and len({theirs, own} - {None, ""}) < 2 \
                and (bool(own) or not theirs
                     or (said.get("accountUuid"), theirs)
                     not in _pinned_accounts(switcher))

        if not is_rows(oauth):
            oauth = None
        if oauth and oauth.get("accountUuid"):
            kept = _fresher_remembered(switcher, oauth)
            said = kept if is_rows(kept, any_address=True) else oauth
            # With the row's organization where the copy has none: without it
            # this account's own name reads as another's (`_same_account`).
            org = row.get("organizationUuid")
            return said | {"organizationUuid": org} if org else said
        # A machine that has never switched INTO the pinned account has no
        # stored config to copy, and None here makes `_perform_switch` fall
        # back to the account being switched TO. The roster answers: its
        # `uuid` IS what a stored config calls `accountUuid`. A stored config
        # still wins when it has one -- it also carries displayName, which the
        # roster does not.
        uuid = (row.get("uuid") or "").strip()
        if not uuid:
            # Claude Code compares an owner on account uuid AND org uuid, so an
            # identity without one is no better than None — and None at least
            # means "leave the field alone".
            return oauth
        out = {"emailAddress": row.get("email") or email,
               "organizationUuid": row.get("organizationUuid") or "",
               "accountUuid": uuid}
        # EVERY KEY MISSING HERE IS STRIPPED, because the splice replaces
        # `oauthAccount` whole -- and Claude Code answers a stripped
        # `organizationName` with an unguarded profile fetch. Omitted rather
        # than blanked when the roster has none: an empty string is a wrong
        # name, where absence lets CC fill it in.
        org_name = (row.get("organizationName") or "").strip()
        if org_name:
            out["organizationName"] = org_name
        return out
    except Exception:  # noqa: BLE001 — never block a switch
        return None


def _fresher_remembered(switcher, oauth: dict) -> "dict | None":
    """The daemon's copy of this identity when it is newer than the backup's.

    The stored backup's `profileFetchedAt` is as old as that slot's last
    login; the daemon refreshes what it remembers from the server. Splicing
    the older stamp re-opens Claude Code's profile fetch, which answers as
    the ACTIVE account and moves the field off the pin. Only a copy with the
    same account uuid, which one person's accounts in two organizations share,
    so whose it is stays the caller's to decide. None whenever the package
    cannot be asked.
    """
    try:
        kept = _ask("remembered_pin_identity", _certdir(switcher))
    except Exception:  # noqa: BLE001 — a switcher with no backup dir: no daemon copy
        return None
    if not isinstance(kept, dict) or \
            kept.get("accountUuid") != oauth.get("accountUuid"):
        return None

    def stamp(d):
        v = d.get("profileFetchedAt")
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

    return kept if stamp(kept) > stamp(oauth) else None


# Claude Code seats a built-in plugin for a process's lifetime when the live
# credential's tier reads one of these. It reads the four tier keys together.
# The pin package reads `_SEAT_TIERS`, `_tier_of` and `_with_tier` by name.
_SEAT_TIERS = ("team", "enterprise")
_TIER_KEYS = ("subscriptionType", "rateLimitTier", "subscriptionTypeSource",
              "subscriptionTypeVerifiedAt")


def _tier_of(credentials: str) -> dict:
    from claude_swap import oauth

    login = oauth.extract_oauth_data(credentials) or {}
    return {k: login[k] for k in _TIER_KEYS if k in login}


def _with_tier(credentials: str, tier: dict) -> str:
    """``credentials`` with its tier fields replaced by ``tier``; a key ``tier``
    lacks is removed, not left from the old tier."""
    data = json.loads(credentials)
    login = data["claudeAiOauth"]
    data["claudeAiOauth"] = {
        **{k: v for k, v in login.items() if k not in _TIER_KEYS}, **tier}
    return json.dumps(data)


def splice_live_tier(switcher, credentials: str) -> str:
    """``credentials`` for the live store, as the package would write them.

    Only a team or enterprise login is handed over: a live one seats a plugin
    in every session for its lifetime, and under a pin the package puts the
    pinned account's tier there instead. Unchanged on every other login and
    when the package has no answer: a write is never blocked.
    """
    try:
        if _tier_of(credentials).get("subscriptionType") in _SEAT_TIERS:
            spliced = _ask("splice_live_tier", switcher, credentials)
            if isinstance(spliced, str) and spliced:
                return spliced
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        _logger.warning("Pin tier splice skipped: %r", e)
    return credentials


def _pinned_accounts(
    switcher, *, clearing: bool = False,
) -> "list[tuple[str, str]]":
    """``(accountUuid, organizationUuid)`` of every account pinned on this host,
    the present one added. Never raises.

    Claude Code copies a login's ids on at each refresh, so an old pin's stay
    after the pin moved or was cleared. A file of its own, beside
    ``pin-cleared``: ``sequence.json`` is copied whole between hosts.
    """
    from claude_swap import settings as _s

    listed: list = []
    path = None
    unread = False
    try:
        path = switcher.backup_dir / "pin-accounts.json"
        listed = [(u, o) for u, o in json.loads(path.read_text("utf-8"))]
    except FileNotFoundError:
        pass
    except Exception as e:  # noqa: BLE001, the present pin is still added
        # A read that failed may have left a whole list: not to be written over.
        unread = isinstance(e, OSError)
        _logger.warning("The list of accounts pinned here is unreadable: %r", e)
    try:
        pinned = pinned_identity(switcher)
        if pinned:
            key = _slot_for(switcher, *pinned)
            uuid = ((switcher._get_sequence_data() or {}).get("accounts", {})
                    .get(key, {}).get("uuid"))
            save = bool(uuid)
            if not uuid:
                # The config still says it while it names that account, else
                # the package's remembered copy if it is of that account. Not
                # certain enough to be saved, except by a clear or a removal:
                # the record goes there, and the name can stay.
                # Read literally: the proven name is found through this list.
                named = switcher._named_identity_triple()
                uuid = named[2] if named and named[:2] == pinned else ""
                if not uuid:
                    kept = _ask("remembered_pin_identity",
                                _certdir(switcher)) or {}
                    if (str(kept.get("emailAddress")).casefold(),
                            kept.get("organizationUuid") or "") == \
                            (pinned[0].casefold(), pinned[1]):
                        uuid = kept.get("accountUuid")
                save = clearing
            if uuid and (uuid, pinned[1]) not in listed:
                listed.append((uuid, pinned[1]))
                if save and not unread:
                    _s.atomic_write_json(path, listed)
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        _logger.warning("The accounts pinned here could not be listed: %r", e)
    return listed


def login_ids(switcher, credentials: str) -> "tuple[str, str] | None":
    """``oauth.login_account_ids`` of :func:`without_ids`'s answer.

    Not none once a pin has run: an account never pinned here keeps its own.
    """
    from claude_swap import oauth

    return oauth.login_account_ids(without_ids(switcher, credentials))


def without_ids(switcher, credentials: str) -> str:
    """``credentials`` for a slot backup, without a PINNED account's ids.

    Under a pin Claude Code stamps the pinned account's ids on whatever login
    is live; a backup that keeps them names the wrong account for its slot.
    Only the ids of accounts pinned here (:func:`_pinned_accounts`), not every
    id: the others still say whose a login is. Unchanged where none was and on
    any failure.
    """
    try:
        pinned = _pinned_accounts(switcher)
        if not pinned:
            return credentials
        from claude_swap.credentials import IDENTITY_ID_KEYS, _credential_object

        data = _credential_object(credentials) or {}
        login = data.get("claudeAiOauth")
        if not isinstance(login, dict):
            return credentials
        org = login.get("organizationUuid")
        if not any(
            login.get("accountUuid") == uuid
            and not (org and pinned_org and org != pinned_org)
            for uuid, pinned_org in pinned
        ):
            return credentials
        data["claudeAiOauth"] = {k: v for k, v in login.items() if k not in IDENTITY_ID_KEYS}
        return json.dumps(data)
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        _logger.warning("Pin backup-ids strip skipped: %r", e)
        return credentials


def keep_slot_tier(previous: str, credentials: str) -> str:
    """``credentials`` for a slot's backup, keeping the team or enterprise tier
    of ``previous`` (its stored backup) against an incoming non-seat one.

    Live bytes may carry a pin's tier, and a slot is not the pinned account.
    Claude Code's profile writer refuses the same downgrade, so no pin is read.
    """
    try:
        stored = _tier_of(previous)
        incoming = _tier_of(credentials).get("subscriptionType")
        if stored.get("subscriptionType") not in _SEAT_TIERS \
                or incoming in (None, *_SEAT_TIERS):
            return credentials
        return _with_tier(credentials, stored)
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        _logger.warning("Slot tier keep skipped: %r", e)
        return credentials


def _ask(name: str, *args, **kwargs):
    """Call `name` on the package, or None when it cannot be asked.

    None means it could not be asked, or that it answered None: a caller that
    needs to tell them apart should not use this.
    """
    impl = _live_impl()
    if impl is None:
        return None
    try:
        return getattr(impl, name)(*args, **kwargs)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 (an optional extra cannot break a caller)
        _logger.debug("%s failed: %s", name, _safe(exc))
        return None


def client_ssl_context():
    """The package's TLS context for a call to the API host, or None when it
    cannot be asked."""
    return _ask("client_ssl_context")


def carry_live_pointers(switcher):
    """Point every live session's bridge record at the pin's account when one
    is set, else the account signed in.

    Called right after a switch writes `~/.claude.json`. The package's daemon
    does this too, on noticing that file move -- but only while it is running,
    so a switch made with the daemon down left every live session vetoed until
    it came back. The process that wrote the file can do it without waiting,
    asking the package for the SAME login its own daemon beat carries
    (`_pointer_owner`) rather than recomputing one here.

    None when the extra is absent, the call raised, or there is no login to
    carry: the switch has already written both files by then, and an
    optional feature must not turn a completed switch into a reported
    failure.
    """
    try:
        login = _ask("_pointer_owner", _certdir(switcher))
    except Exception:  # noqa: BLE001 — a switcher with no backup dir: nothing to carry
        return None
    if not login:
        return None
    return _ask("carry_live_pointers", login)


def pin_is_applying(switcher) -> bool | None:
    """Whether the daemon serving right now can actually mint the pinned token.

    THE SECOND QUESTION, and the one nothing asked. `pinned_email` answers
    "which account is it SET to", and every indicator the owner sees was lit on
    that alone: the TUI badge, the statusline, and `pin-coherence` — settings,
    proxy.json, pid and port all agreeing. Measured: all three read healthy
    while every request went out UNPINNED, because the daemon
    could not reach the macOS keychain and had marked its own record
    `unpinnable`. Nothing in this package had ever read that flag.

    The proxy's own comment says where that ends: reusing such a daemon "makes
    `cswap pin` report success forever while Remote Control sessions keep
    landing on the wrong account."

    ``False`` means SET BUT NOT APPLYING — the state worth shouting about.
    ``None`` is "cannot tell" (no extra, no daemon record, an unreadable one)
    and must read the same as healthy at the call sites: a badge that fires on
    "I could not look" is one people stop reading, which is the rule
    :func:`pin_is_broken` already follows.
    """
    impl = _live_impl()
    if impl is None:
        return None
    try:
        state = impl.read_daemon_state(_certdir(switcher))
    except Exception:  # noqa: BLE001 — a badge must not take the view down
        return None
    if not state:
        return None
    return not state.get("unpinnable")


def _pin_cleared_path(backup_root):
    """This host's "cleared the pin" marker, beside settings.json."""
    return backup_root / PIN_CLEARED_FILENAME


def _pinned_email_now(switcher) -> tuple[str, str] | None:
    """The pin record as cswap's OWN file has it, or None. Never the package.

    None while this host's clear marker stands: a settings.json shared across
    machines keeps its record for the others (see :func:`_clear_pin_record`),
    and every reader that decides whether to wire, heal or report goes through
    here. :func:`_raw_pin_record` is the marker-blind read.
    """
    if _pin_cleared_path(switcher.backup_dir).exists():
        return None
    return _raw_pin_record(switcher)


def _raw_pin_record(switcher) -> tuple[str, str] | None:
    """The record in settings.json, whether or not this host cleared it.

    Both the clear and set paths need this and neither can ask ``cswap_pin``
    for it: the package is precisely what may be broken, and on the set path
    ``apply_pin`` has already written the record by the time a failure is
    known. ``settings.json -> remoteControl`` is cswap's file, so read it.
    """
    from claude_swap import settings as _s

    section = _s._read_raw(_s.settings_path(switcher.backup_dir)).get("remoteControl")
    if not isinstance(section, dict):
        return None
    email = section.get("pinnedEmail")
    # A STRING, checked HERE. `settings.json` is a file a human edits, and a
    # non-string `pinnedEmail` is truthy all the way down to the one consumer
    # that calls `.casefold()` on it -- raising out of `clear_pin` AFTER the
    # record and the wiring are gone, so a clear that fully succeeded exits 1
    # blaming the optional package. Read as "no opinion" here and every
    # downstream reader inherits that.
    if not isinstance(email, str) or not email:
        return None
    # `or ""` to match the WRITER. cswap_pin.save_pin always writes
    # `org_uuid or ""`, so a record with no org key read back as None here
    # while the same record after a rollback read as "" — unequal, and
    # cswap-pin's _restore_pin then reported a successful rollback as a failure. The
    # package's own load_pin already normalizes; this reader had diverged.
    return email, section.get("pinnedOrganizationUuid") or ""


def _safe(exc: object) -> str:
    """An exception rendered for display, with URL userinfo removed.

    Every failure renderer here interpolates ``str(exc)`` — into CLI output,
    into a TUI modal, into a MENU LABEL — and the text comes out of an
    optional third-party package the seam does not control. A proxy URL
    carrying ``user:secret@host`` in a message would reach the screen
    verbatim. No path here builds one; the scrub exists because the seam has
    no way to promise none ever will.

    USERINFO ONLY. This is not general redaction: a bearer token in a header
    dump or a ``password 'x'`` embedded in a package's own message passes
    through untouched. Only ``scheme://user:pass@host`` is recognized and
    scrubbed.
    """
    import re

    try:
        text = str(exc)
    except Exception:  # noqa: BLE001 (a renderer must not raise over its own input)
        text = type(exc).__name__
    # scheme://userinfo@host  ->  scheme://***@host. Anchored on "://" so an
    # ordinary email address in a message is left alone.
    return re.sub(r"(?<=://)[^/\s@]+@", "***@", text)


def _at_address(email: str):
    """A test of whether an ``oauthAccount`` names ``email``, whatever its ids."""
    return lambda account: isinstance(account, dict) \
        and _config_address(account) == email.casefold()


def _still_named(says_pin, logins: dict) -> list:
    """The configs of ``logins`` that pass ``says_pin`` while their login is
    not shown to be the account they name. One that cannot be read counts, an
    absent one names nobody."""
    left = []
    for path, login in logins.items() if says_pin else ():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            left.append(path)
            continue
        current = raw.get("oauthAccount") if isinstance(raw, dict) else None
        if says_pin(current) and not (login and _same_account(current, login)):
            left.append(path)
    return left


def _says_pin(switcher, pinned):
    """The test a clear reports a name by: the recorded account's address,
    with no record the ids of any account once pinned here. None when there is
    neither. Taken before the clear, while the record still says which."""
    return _at_address(pinned[0]) if pinned else _names_pin(switcher, None)


def _left_wiring(survivors: dict) -> dict:
    """``{config path: env keys that still lead to the pin}``: ``survivors``,
    and receipt or none the port key, the proxies at its port and a CA file in
    the pin's folder. With that file and no port key, any loopback proxy
    beside it counts too: a loopback proxy alone is not the pin's."""
    left = {path: list(keys) for path, keys in survivors.items()}
    for path in _each_config():
        env = (_read_config(path) or {}).get("env")
        if not isinstance(env, dict):
            continue
        ported, ca = "CSWAP_PIN_PORT" in env, _pins_ca(env)
        if not (ported or ca):
            continue
        port = re.escape(str(env["CSWAP_PIN_PORT"])) if ported else r"\d+"
        keys = [k for k in _PROXY_KEYS if _leads_to(env.get(k, ""), port)]
        keys += ["NODE_EXTRA_CA_CERTS"] * ca + ["CSWAP_PIN_PORT"] * ported
        left[path] = list(dict.fromkeys(left.get(path, []) + keys))
    return left


def _forget_pinned_name(switcher) -> None:
    """Remove the package's memo of the pinned account, which its clear keeps
    over a wiring it could not undo: with the record gone, its heal would write
    the record again from it."""
    for name in (PIN_IDENTITY_FILENAME, "pin-profile.json"):
        try:
            (_certdir(switcher) / name).unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 (the clear is done already)
            _logger.warning("could not remove %s: %s", name, exc)


def _clear_pin_record(switcher, everywhere: bool = False) -> None:
    """Drop the pin record from settings.json and the settings.local.json read
    over it. Never raises.

    Only for `clear_pin`, after the package's own clear: it writes settings.json
    only, and may be absent. Normally the package owns this file's pin section,
    and going around it would race the daemon's own writes.

    A settings.json that is a symlink is ONE record for every host linking it,
    and the write goes through the link, so dropping the pair there unpins them
    all once it is committed. Unless ``everywhere``, it is left alone, and a
    pair it records gets this host's marker in the drop's own slot; anything
    else there is nobody's pin. The local file is this host's own.
    Only the two pin keys go, never ``remoteControl``'s other keys, and in
    place, so a committed file keeps its key order.
    """
    from claude_swap import settings as _s

    try:
        path = _s.settings_path(switcher.backup_dir)
        local = path.with_name(_s.LOCAL_SETTINGS_FILENAME)
        shared = path.is_symlink() and not everywhere
        for file in (local,) if shared else (path, local):
            # A file that cannot be rewritten does not keep the other's pair.
            with contextlib.suppress(Exception):
                raw = _s._read_raw_for_write(file)
                section = raw.get("remoteControl")
                if isinstance(section, dict):
                    n = len(section)
                    section.pop("pinnedEmail", None)
                    section.pop("pinnedOrganizationUuid", None)
                    changed = len(section) != n
                    if not section:
                        del raw["remoteControl"]
                else:
                    changed = raw.pop("remoteControl", None) is not None
                if changed:
                    _s.atomic_write_json(file, raw)
        # With the local pair gone, a record still read is the shared one.
        if shared and _raw_pin_record(switcher) is not None:
            _pin_cleared_path(switcher.backup_dir).touch()
    except Exception:  # noqa: BLE001 — the caller re-reads and reports
        pass


# -- command -----------------------------------------------------------------


# -- the operations, shared by the CLI and the TUI ---------------------------
#
# The verdict lives here, not at each call site: these return `(ok, message)`
# the caller only has to render, so a divergence between the CLI and
# tui/dashboard.py needs someone to write a second copy of the logic rather
# than to forget a line.


def _is_verdict(answer) -> bool:
    """A package's ``(flag, message)``, as `heal` takes it."""
    return (isinstance(answer, tuple) and len(answer) == 2
            and isinstance(answer[0], bool) and isinstance(answer[1], str))


def clear_pin(switcher, everywhere: bool = False) -> tuple[bool, str]:
    """Remove the pin AND its wiring. ``(ok, message)``. It never refuses and
    never keeps the record: what it could not do, the message says.

    The undo here runs first and gives each config its own login's name; the
    package's ``clear_pin`` follows for the record, its marker and its memo,
    and what it left is finished here. Over a config the undo could not
    rewrite, or a receipt it could not empty, the package is not asked: its
    own undo takes a proxy the user set since. ``ok`` is False while a config
    still leads to the pin or a second clear has something to do.

    On a settings.json shared across machines this clears THIS host only (see
    :func:`_clear_pin_record`). ``everywhere`` drops the shared record, and
    reads it marker-blind: a host that already cleared must still be able to.
    """
    record = _raw_pin_record if everywhere else _pinned_email_now
    # All read before anything unwires: afterwards no receipt says which keys
    # were wired, and no record says whom a config may name.
    pinned = record(switcher)
    before = wired_env_keys(switcher)
    # While the record still says which.
    _pinned_accounts(switcher, clearing=True)
    names_pin = _names_pin(switcher, pinned)
    says_pin = _says_pin(switcher, pinned)
    # Imported before anything is removed: an exit raised while the package
    # imports must pass with nothing changed, so not `_ask`.
    try:
        package = _impl()
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:  # noqa: BLE001 (this command must work when the pin does not)
        package = None
    asked: dict = {}
    with _keeping_server_answers():
        logins = _config_logins(switcher, names_pin, asked)
        named_before = _still_named(names_pin, logins)
        survivors = clear_wiring(
            switcher, before=before, unsplice=(names_pin, logins, asked))
        # Nor over a receipt that stays: the package's undo goes by it.
        if package is not None and not survivors and not any(
                _read_ledger(p).get(_WIRE_MARK) for p in _each_config()):
            try:
                package.clear_pin(switcher, everywhere=everywhere)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:  # noqa: BLE001 (finished below)
                _logger.debug("the package's clear failed: %s", _safe(exc))
    _clear_pin_record(switcher, everywhere=everywhere)
    still_pinned = record(switcher) is not None
    if not still_pinned:
        _forget_pinned_name(switcher)
        # The marker goes with the record, or this host would still read as
        # cleared once the record is pinned again.
        if everywhere:
            try:
                _pin_cleared_path(switcher.backup_dir).unlink(missing_ok=True)
            except OSError as exc:
                _logger.warning(
                    "could not remove the clear marker (%s); this host keeps "
                    "reading as unpinned until it is removed by hand", exc)

    left = _left_wiring(survivors)
    named = _still_named(says_pin, logins)
    todo = []
    for path, keys in left.items():
        said = f"{path} still leads to the pin (wiring: {', '.join(keys)})"
        # A second clear undoes what has its receipt still, or cannot be read.
        if _read_config(path) is None or _wiring(path):
            todo.append(f"{said}: run `cswap pin --clear` again to finish")
        else:
            todo.append(
                f"{said} and cswap cannot undo that: delete those entries from "
                "its \"env\" block")
    # A proven name the undo should have written and did not.
    owed = [p for p in _still_named(names_pin, logins) if logins[p]]
    todo += [
        f"{path} still names the pinned account: run `cswap pin --clear` "
        "again to finish"
        for path in owed if path not in left]
    ok = not (todo or still_pinned)
    if kept := [str(p) for p in named if p not in owed]:
        todo.append(
            "a config still names the pinned account as logged in "
            f"({' and '.join(kept)}): it stays until a switch, or `/login` in "
            "Claude Code, corrects it")

    stale = [p for p in _each_config()
             if p not in survivors and not _wiring(p)
             and _read_config(p) is not None and _read_ledger(p).get(_WIRE_MARK)]
    removed = "Removed the pin record" if pinned else "No cloud account pinned"
    if still_pinned:
        said = "Could not remove the pin record; run `cswap pin --clear` again"
    elif stale:
        # A re-run cannot rewrite a directory it may not write, so name the
        # file. What still leads to the pin is said after it.
        said = (
            (removed if left else "Removed the cloud pin wiring")
            + ". A stale receipt could not be deleted; remove "
            + " and ".join(str(_ledger_path(p)) for p in stale)
            + " by hand, or a later pin may bring back a proxy that is gone")
    elif not (todo or before or pinned or named_before):
        return True, "No cloud account pinned"
    elif left:
        said = removed
    else:
        said = "Unpinned the cloud account"
    if todo:
        rest = "; ".join(todo)
        said += f". {rest[0].upper()}{rest[1:]}" if stale or still_pinned \
            else f", but {rest}"
    return ok, said


def heal(
    switcher, *, connect_timeout: float = 2.0,
    lock_timeout: float | None = None,
) -> tuple[bool, str]:
    """Make the pin serve again, or make it harmless. ``(changed, message)``.

    Restarting and wording it are the package's ``heal_pin``. With no answer
    from it, a wiring whose own port is dead is undone. Never raises: it runs
    before a launch, which bounds each loopback probe (``connect_timeout``) and
    the config locks (``lock_timeout``).
    """
    answer = _ask("heal_pin", switcher, connect_timeout=connect_timeout,
                  lock_timeout=lock_timeout)
    if _is_verdict(answer):
        return answer
    # No usable answer, which says nothing about the daemon: undo only the
    # wirings whose own port is dead.
    try:
        left = _undo_dead(switcher, connect_timeout, lock_timeout)
        if left is not None:
            if not left:
                return True, (
                    "Removed a cloud pin wiring whose proxy was gone. "
                    "sessions fall back to the proxy they had before the pin")
            # No cause named: a held lock and an unwritable config directory
            # both land here.
            return False, (
                "A cloud pin wiring points at a proxy that is gone, and it "
                "could not be removed; re-run `cswap pin --heal`, or "
                "`cswap pin --heal --debug` for the reason (a held config "
                "lock and a config directory you cannot write both land here)")
        # Left alone, since it may be serving, but never reported healthy.
        unread = [p for p in _each_config()
                  if (found := _wiring(p)) and found[2] is None]
        if unread:
            return False, (
                "A cloud pin wiring names no readable "
                "CSWAP_PIN_PORT in " + " and ".join(map(str, unread))
                + " and is left alone; run `cswap pin --clear` to remove it")
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:  # noqa: BLE001 (a Rust panic is no Exception)
        return False, f"Could not heal the cloud pin ({_safe(exc)})"
    return False, "Nothing to heal"


def run(
    switcher,
    account: str | None,
    clear: bool = False,
    heal_only: bool = False,
    get_certdir: bool = False,
    ensure: bool = False,
    state: bool = False,
    everywhere: bool = False,
) -> int:
    """The verbs of ``cswap pin`` that must work with the package broken or
    absent. cswap's CLI and the package's ``command`` make the same call;
    ``account`` is unused, pinning being the package's.
    """
    from claude_swap.printer import accent, dimmed, warning

    # NOTHING HERE MAY NEED THE PACKAGE: these are the commands a user reaches
    # for when the pin is the broken thing. Each can be answered from cswap's
    # own files (`--state`, `--heal` and `--ensure` ask the package first).
    if ensure:
        # An rc hook runs this before every hand-launched `claude`: silent,
        # exit 0 on every path, and no package import when nothing is wired or
        # recorded.
        try:
            if not _wiring_present(switcher) and _pinned_email_now(switcher) is None:
                return 0
            answer = _ask("heal_pin", switcher,
                          connect_timeout=_LAUNCH_PROBE_S,
                          lock_timeout=_LAUNCH_LOCK_BUDGET_S)
            # A False is final: the package left the wiring on more than a
            # connect tells, or could not remove it, and then the next launch
            # tries again. A True is checked, since "restored" over a dead
            # port must not leave the wiring. One pass, so a dead port costs
            # its pauses once; a held config lock waits for the next launch.
            if not (_is_verdict(answer) and not answer[0]):
                _undo_dead(switcher, _LAUNCH_PROBE_S, _LAUNCH_LOCK_BUDGET_S)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 (a launch must never fail on the pin)
            pass
        return 0

    if get_certdir:
        # The state directory is not at the same path on Darwin as on Linux,
        # and a layout that cannot be ASKED for is one every consumer has to
        # SEARCH for. No probe: "where does this host keep it" is true whether
        # or not a daemon is up.
        print(_certdir(switcher))
        return 0

    if state:
        # EXIT 0 ON EVERY PATH, including a raise from the probes below: a
        # caller's `grep -c OK` must not see an unreachable host and a
        # broken pin merge into one exit code.
        import sys

        try:
            # The verdict is cswap-pin's. `_live_impl` is None for a package
            # that is absent or fails to import; the getattr covers one that
            # has no `pin_state`.
            ask = getattr(_live_impl(), "pin_state", None)
            if ask is not None:
                verdict, detail = ask(switcher)
            elif _wiring_present(switcher) or _pinned_email_now(switcher) is not None:
                verdict, detail = "NOT-OK", (
                    "a pin wiring or record is left, and no usable cswap-pin "
                    "can check it"
                )
            else:
                verdict, detail = "OK", "nothing wired, nothing recorded"
        except Exception as exc:  # noqa: BLE001 — no verdict, not a crash
            verdict, detail = "UNKNOWN", f"the probe raised: {_safe(exc)}"
        print(verdict)
        print(detail, file=sys.stderr)
        return 0

    if heal_only:
        # Exit 0 either way, so this is safe in a timer or a shell chain.
        # The budgets stay the HUMAN ones (`heal`'s 2.0s probe,
        # 9.0s lock) -- Claude Code holds `.claude.json.lock` routinely during
        # a credential refresh, and `--ensure` is the flag with the launch
        # budgets.
        changed, msg = heal(switcher)
        print(msg if changed else dimmed(msg))
        return 0

    if clear:
        # Any failure falls back, not just a
        # missing package -- "installed but unusable" is the other way a user
        # ends up here. The same `clear_pin` the TUI calls: one decision, one
        # implementation, two renderings.
        ok, msg = clear_pin(switcher, everywhere=everywhere)
        if not ok:
            warning(msg)
            return 1
        # Print what `clear_pin` decided. Rendering the returned message only
        # when it started with "No " and replacing every other one hid the
        # stale-receipt success, whose entire value is the PATH it names, from
        # the CLI while the TUI printed it verbatim. The accent stays on the
        # ordinary unpin, the only case whose wording this layer owns.
        print(
            f"{accent('Unpinned')} the cloud account"
            if msg == "Unpinned the cloud account"
            else msg
        )
    return 0
