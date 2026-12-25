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

import json
import logging
import sys
from types import ModuleType

from claude_swap.exceptions import ClaudeSwitchError

_logger = logging.getLogger("claude-swap")

def _certdir(switcher):
    """Where the pin keeps its own files. The ONLY spelling of this path.

    `test_the_certdir_literal_appears_exactly_once` enforces that, because a
    prose claim about a grep is a claim nothing checks: this docstring made
    one twice while other call sites still built the path themselves."""
    from pathlib import Path

    return Path(switcher.backup_dir) / "pin-proxy"


# -- the wiring, and its undo -------------------------------------------------
# The pin writes its proxy into the `env` block of `.claude.json`, which Claude
# Code applies at boot, so a wiring naming a dead port strands every new
# session. The case to undo it in is the package being broken or gone: the undo
# and everything that decides whether it runs live here and ask it for nothing.
#
# A receipt says which env keys the pin wrote and what they displaced: a file
# of the config's own under the account store, or, from an older pin, two keys
# inside the config. Both are read.

_WIRE_MARK = "_cswapPinWiredKeys"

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


def _wiring(path, raw: "dict | None" = None) -> "tuple[dict, dict, int | None] | None":
    """The pin wiring one config carries, or None.

    ``(keys, displaced, port)``: ``{env key: the value a clear puts back, or
    None}``, everything the wiring displaced, and the port it names. Keys and
    displaced values come from ONE place, the config's receipt or, when that
    names no keys, the marker inside the config. The port is the env block's
    own: a receipt outlives its wiring, so its port says nothing about the env.
    """
    if raw is None:
        raw = _read_config(path)
        if raw is None:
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
    # A displaced block naming CSWAP_PIN_PORT is itself a pin wiring, not the
    # user's: none of it counts as put back.
    put_back = {} if "CSWAP_PIN_PORT" in saved else saved
    keys = {k: put_back.get(k) for k in mark}
    env = raw.get("env")
    port = env.get("CSWAP_PIN_PORT") if isinstance(env, dict) else None
    # Range-checked here: a connect outside 1-65535 raises no OSError.
    try:
        port = int(port)
    except (TypeError, ValueError, OverflowError):
        port = 0
    return keys, saved, port if 0 < port <= 65535 else None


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
    back.

    ``only`` narrows it to ``{config path: the port found dead on it}``: one
    that names another port under the lock is left, and dropped from ``only``
    and from the answer. ``before`` is a `wired_env_keys` read
    taken earlier, whose keys are checked too; ``unsplice`` is
    ``(pinned, identity)`` and puts ``identity`` back into a config that still
    names the pinned account, in the same write, since identity and env block
    share one file and one lock. ``timeout`` is the TOTAL lock wait.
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
                unspliced = bool(
                    unsplice and unsplice[1] and isinstance(current, dict)
                    and _config_names_the_pin(switcher, current, unsplice[0]))
                if unspliced:
                    raw["oauthAccount"] = unsplice[1]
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
                if found:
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
            "%s could not be emptied (%s), so cswap keeps reading %s as wired",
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

    THE RECORD AND THE CONFIG SPEAK DIFFERENT VOCABULARIES for the org uuid,
    so never compare across them. The record's ``pinnedOrganizationUuid`` is
    the ROSTER row's -- `account_is_pinned` reads it that way -- while the
    splice writes the account's OWN ``oauthAccount``, which is what Claude
    Code compares a bridge owner against and which a backup config may carry
    with no org key at all.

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
            # THE ONLY RECORD THAT THIS HAPPENED. `clear_pin` decides on the
            # record and the env keys, neither of which sees the splice, so
            # it reports success over a config that still names the ex-pin.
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

    how = {
        "uv": "uv tool install 'claude-swap[pin]'",
        "pipx": "pipx install 'claude-swap[pin]'",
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
        # environment, and a value that is not text would raise there.
        if isinstance(wired, dict) and all(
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


def _live_login_for_config(switcher) -> "dict | None":
    """The identity the config should carry when NO pin is being named.

    Both callers reach this by the same route -- a clear, and a rollback with
    nothing to restore -- and both mean "hand the machine back to whoever is
    actually logged in". `_live_login_identity` un-splices, which is the
    point: under a pin the config names the pin, and the account that has been
    SERVING is the one the config should name once the pin is gone.

    None on any doubt, which the package reads as "leave the field alone".
    While the config names the pin over a login, only proof answers
    (:func:`_login_behind_the_pin`).
    """
    if _spliced_name(switcher) is not None and _holds_a_login(switcher):
        return _login_behind_the_pin(switcher)
    live = switcher._live_login_identity()
    if not live:
        return None
    return identity_for_config(switcher, email=live[0],
                               num=switcher.current_account_number())


def _spliced_name(switcher) -> "tuple[str, str] | None":
    """The config's ``(email, organizationUuid)`` while it is a pin splice,
    else None. No slot is derived from it."""
    try:
        identity = switcher._get_current_account()
        if identity and switcher._config_names_the_pin(*identity):
            return identity
    except Exception:  # noqa: BLE001, nothing optional may block a clear
        pass
    return None


def _login_behind_the_pin(switcher) -> "dict | None":
    """The ``oauthAccount`` of the live login, on proof only: the slot its ids
    or a stored backup show, else the server's answer. None when neither says.

    Not the recorded active slot, which ``_live_login_identity`` falls back to:
    that one can name another account than the login's.
    """
    data = switcher._get_sequence_data() or {}
    num, _ = switcher._active_slot(data, ("", ""), cached=False)
    if num:
        return identity_for_config(
            switcher, email=data["accounts"][num]["email"], num=num)
    owner = switcher._login_identity_from_the_oracle()
    if not owner:
        return None
    email, org_uuid, account_uuid = owner
    slot = _slot_for(switcher, email, org_uuid)
    return (slot and identity_for_config(switcher, email=email, num=slot)) or {
        "emailAddress": email, "accountUuid": account_uuid,
        "organizationUuid": org_uuid,
    }


def _holds_a_login(switcher) -> bool:
    """Whether the live store holds a login whose owner a name could be of, or
    cannot be read. Signed out and an API key have none."""
    from claude_swap import oauth

    active = switcher._read_active_credentials()
    if active.keychain_unavailable or active.degraded or active.value is None:
        return True
    return bool((oauth.extract_oauth_data(active.value) or {}).get("refreshToken"))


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

    Same discriminator as `ClaudeAccountSwitcher._live_login_identity`: the
    carry moves the CONFIG and nothing else, while a `/login` replaces the
    credential too. So the move is benign only when one of the two samples is
    the pinned identity AND the live credential is still the active slot's.

    FALSE when it cannot tell -- the safe direction here, and the opposite of
    `_live_login_identity`'s, because this answer only ever SUPPRESSES a
    refusal and a refusal writes nothing.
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
    `_config_names_the_pin` and `_live_login_for_config`, each with an address
    it has already read.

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
        if isinstance(oauth, dict) and oauth.get("accountUuid"):
            return _fresher_remembered(switcher, oauth) or oauth
        # A machine that has never switched INTO the pinned account has no
        # stored config to copy, and None here makes `_perform_switch` fall
        # back to the account being switched TO. The roster answers: its
        # `uuid` IS what a stored config calls `accountUuid`. A stored config
        # still wins when it has one -- it also carries displayName, which the
        # roster does not.
        row = ((switcher._get_sequence_data() or {})
               .get("accounts", {}).get(str(num)) or {})
        uuid = (row.get("uuid") or "").strip()
        if not uuid:
            # Claude Code compares an owner on account uuid AND org uuid, so an
            # identity without one is no better than None — and None at least
            # means "leave the field alone".
            return oauth if isinstance(oauth, dict) and oauth else None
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
    the ACTIVE account and moves the field off the pin. Same account only,
    and None whenever the package cannot be asked.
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


def _pinned_accounts(switcher) -> "list[tuple[str, str]]":
    """``(accountUuid, organizationUuid)`` of every account pinned on this host,
    the present one added. Never raises.

    Claude Code copies a login's ids on at each refresh, so an old pin's stay
    after the pin moved or was cleared. A file of its own, beside
    ``pin-cleared``: ``sequence.json`` is copied whole between hosts.
    """
    from claude_swap import settings as _s

    listed: list = []
    path = None
    try:
        path = switcher.backup_dir / "pin-accounts.json"
        if path.exists():
            listed = [(u, o) for u, o in json.loads(path.read_text("utf-8"))]
    except Exception as e:  # noqa: BLE001, the present pin is still added
        _logger.warning("The list of accounts pinned here is unreadable: %r", e)
    try:
        pinned = pinned_identity(switcher)
        if pinned:
            key = _slot_for(switcher, *pinned)
            uuid = ((switcher._get_sequence_data() or {}).get("accounts", {})
                    .get(key, {}).get("uuid"))
            if uuid and (uuid, pinned[1]) not in listed:
                listed.append((uuid, pinned[1]))
                _s.atomic_write_json(path, listed)
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        _logger.warning("The accounts pinned here could not be listed: %r", e)
    return listed


def without_pinned_ids(switcher, credentials: str) -> str:
    """``credentials`` for a slot backup, without a PINNED account's ids.

    Under a pin Claude Code stamps the pinned account's ids on whatever login
    is live; a backup that keeps them names the wrong account for its slot.
    Only ids of an account pinned here (:func:`_pinned_accounts`) are dropped.
    Unchanged where none was and on any failure.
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
    return backup_root / "pin-cleared"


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


def _config_still_names(email: str, instead_of: "dict | None") -> bool:
    """A config still carrying ``email`` that is NOT what the clear meant.

    `clear_pin` decides on the record and the env block and NEITHER sees the
    `oauthAccount` splice, so every reason the un-splice did not happen ends
    at the same sentence a finished clear prints.

    ``instead_of`` is the identity the clear handed the un-splice, and it is
    what separates the two states: pinning the account you are logged in as
    is ordinary, and a FINISHED clear then leaves that same address named,
    correctly. The accountUuid tells them apart. An identity WITHOUT one
    cannot exempt anything, so the address alone decides and this warns --
    the safe direction here, because the cost of a wrong warning is a
    sentence and the cost of a wrong silence is a stranded config.

    AN UNREADABLE CONFIG COUNTS AS NAMING IT, matching `env_keys_survive`,
    the sibling reader that decides this same message: "I cannot check it"
    must not render as "it is clean" in the one sentence a purged user gets.

    AN ABSENT ONE DOES NOT -- a different question wearing the same
    `OSError`. `env_keys_survive` only ever iterates configs that WERE wired,
    hence existed; this walks every path `_each_config` can name.
    """
    want = (instead_of or {}).get("accountUuid")
    for path in _each_config():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue        # a config that is not there names nobody
        except (OSError, ValueError):
            return True     # cannot check is not clean -- see the docstring
        oauth = raw.get("oauthAccount") if isinstance(raw, dict) else None
        if not isinstance(oauth, dict):
            continue
        if _config_address(oauth) != email.casefold():
            continue
        if want and oauth.get("accountUuid") == want:
            continue        # this IS the identity the clear put there
        return True
    return False


def _clear_pin_record(switcher, everywhere: bool = False) -> None:
    """Drop the pin record from settings.json. Never raises.

    Only for `clear_pin`'s undo: normally the package owns this file's pin
    section, and going around it would race the daemon's own writes.

    A settings.json that is a symlink is ONE record for every host linking it,
    and the write goes through the link, so dropping the pair there unpins them
    all once it is committed. Unless ``everywhere``, a recorded pair is left
    alone and this host's marker is written in the drop's own slot; anything
    else there is nobody's pin, so nothing is written through the link.
    Otherwise only the two pin keys go, never ``remoteControl``'s other keys,
    and in place, so a committed file keeps its key order.
    """
    from claude_swap import settings as _s

    try:
        path = _s.settings_path(switcher.backup_dir)
        if path.is_symlink() and not everywhere:
            if _raw_pin_record(switcher) is not None:
                _pin_cleared_path(switcher.backup_dir).touch()
            return
        raw = _s._read_raw_for_write(path)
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
            _s.atomic_write_json(path, raw)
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
    """A package's ``(flag, message)``, as `clear_pin` and `heal` take it."""
    return (isinstance(answer, tuple) and len(answer) == 2
            and isinstance(answer[0], bool) and isinstance(answer[1], str))


def pin_over_login(switcher, pin_account):
    """Run ``pin_account``, the package's pin of an account, and return what it
    does. With no pin standing the config names the live login, so its slot is
    recorded as active first: the record stands in for that name once the
    pin's is there. If no pin stands afterwards and the login did not move,
    the name is put back. A wiring that outlived its record leaves the config
    naming an old pin, so neither is done; a failed or flagged read of the
    login shows nothing about whether it moved, so no name is kept to put
    back."""
    from claude_swap.claude_locks import claude_config_lock
    from claude_swap.locking import FileLock
    from claude_swap.models import get_timestamp
    from claude_swap.paths import get_default_global_config_path

    named = login = None
    try:
        path = switcher._get_claude_config_path()
        # Another profile's config and login say nothing about the record.
        if (
            pinned_identity(switcher) is None
            and path == get_default_global_config_path()
        ):
            identity = switcher._get_current_account()
            if identity is None or not switcher._config_names_the_pin(*identity):
                active = switcher._read_active_credentials()
                if not (
                    active.keychain_unavailable or active.degraded
                    or active.value is None
                ):
                    named = (switcher._read_json(path) or {}).get("oauthAccount")
                    login = active.value
                if identity is not None:
                    with FileLock(switcher.lock_file):
                        data = switcher._get_sequence_data()
                        slot = switcher._active_slot(
                            data, identity, cached=False)[0]
                        if slot and data.get("activeAccountNumber") != int(slot):
                            data["activeAccountNumber"] = int(slot)
                            data["lastUpdated"] = get_timestamp()
                            switcher._write_json(switcher.sequence_file, data)
    except Exception as e:  # noqa: BLE001, the pin goes on without this
        _logger.warning("The login was not recorded ahead of the pin: %s", e)
    try:
        return pin_account()
    finally:
        try:
            if (
                named
                and pinned_identity(switcher) is None
                and switcher._read_credentials() == login
            ):
                with claude_config_lock():
                    config = switcher._read_json(path)
                    if config and config.get("oauthAccount") != named:
                        config["oauthAccount"] = named
                        switcher._write_json(path, config)
        except Exception as e:  # noqa: BLE001, the pin's own error stands
            _logger.warning("The config's account name was not put back: %s", e)


def clear_pin(switcher, everywhere: bool = False) -> tuple[bool, str]:
    """Remove the pin AND its wiring. ``(ok, message)``.

    Clearing and wording it are the package's ``clear_pin``. Its answer is
    taken when it reports a failure (it has tried the same undo), or when the
    record is gone and no wired key survives. Otherwise the wiring is undone
    here and the record dropped last.

    On a settings.json shared across machines this clears THIS host only (see
    :func:`_clear_pin_record`). ``everywhere`` drops the shared record, and
    reads it marker-blind: a host that already cleared must still be able to.

    A clear always undoes the wiring. The record alone stays, with ``ok``
    False, while the config names the pinned account over a login that neither
    a stored slot nor the server identifies: it then still accounts for that
    name, and a later clear can finish. Not for an account no slot holds.
    """
    record = _raw_pin_record if everywhere else _pinned_email_now
    # All of this is read before anything unwires: afterwards no receipt says
    # which keys were wired, and no record says whom the config may name.
    pinned = record(switcher)
    before = wired_env_keys(switcher)
    _pinned_accounts(switcher)  # while the record still says which
    spliced = pinned is not None and _spliced_name(switcher) == pinned
    try:
        back_to = _live_login_for_config(switcher)
    except Exception:  # noqa: BLE001 — nothing optional may block a clear
        back_to = None
    untold = False
    try:
        untold = (
            spliced and back_to is None
            and _slot_for(switcher, *pinned) is not None
            and _holds_a_login(switcher)
        )
    except Exception:  # noqa: BLE001
        _logger.warning("Whether the login is named could not be told",
                        exc_info=True)
    # Not `_ask`: an exit raised while the package imports must pass too, with
    # nothing removed.
    # Not over an untold login: the package drops the record.
    try:
        answer = None if untold else _impl().clear_pin(
            switcher, everywhere=everywhere)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException:  # noqa: BLE001 (this command must work when the pin does not)
        answer = None
    if _is_verdict(answer) and (
        not answer[0]
        or (record(switcher) is None and not env_keys_survive(before))
    ):
        return answer
    survivors = clear_wiring(
        switcher, before=before,
        unsplice=(pinned, back_to) if pinned and back_to else None)
    # THE RECORD GOES LAST, and only once the wiring is gone: a process killed
    # with the record kept converges on a re-run. With the record gone first, a
    # re-run still finds the receipt but has no name to take out of the config.
    if untold and not survivors:
        return False, (
            f"Removed the cloud pin wiring but kept the record: cswap cannot "
            f"tell which account is signed in, so the config still names "
            f"{pinned[0]}. Run `cswap pin --clear` again once the server can "
            "be reached, or run `cswap switch <num> --force` first, which "
            "replaces the login with that account's stored one"
        )
    if not survivors:
        _clear_pin_record(switcher, everywhere=everywhere)
    still_pinned = record(switcher) is not None
    # The marker goes with the wiring and the record, or this host would still
    # read as cleared once the record is pinned again.
    if everywhere and not survivors and not still_pinned:
        try:
            _pin_cleared_path(switcher.backup_dir).unlink(missing_ok=True)
        except OSError as exc:
            _logger.warning(
                "could not remove the clear marker (%s); this host keeps "
                "reading as unpinned until it is removed by hand", exc)
    if still_pinned or survivors:
        what = " and ".join(
            w for w, on in (("the pin", still_pinned), ("the wiring", bool(survivors)))
            if on
        )
        return False, f"Could not remove {what}; re-run once it frees up"
    # Asked before the stale-receipt ending, which must not swallow it.
    left_spliced = bool(pinned and _config_still_names(pinned[0], back_to))
    stale = wired_env_keys(switcher)
    if stale:
        # Nothing dials a dead port any more; only the bookkeeping is stuck, and
        # a re-run cannot rewrite a directory it may not write. Name the file.
        return True, (
            "Removed the cloud pin wiring. A stale receipt could not be "
            "deleted; remove "
            + " and ".join(str(_ledger_path(p)) for p in stale)
            + " by hand, or cswap will keep reporting a wiring that is gone"
            + (". A config also still names the ex-pin as the logged-in "
               "account; switch to the account you want."
               if left_spliced else "")
        )
    if left_spliced:
        # A config still names it, or cannot be read: new sessions may still be
        # owned by an account nothing is pinned to.
        return True, (
            "Unpinned the cloud account, but a config still names it as the "
            "logged-in account. Switch to the account you want, so new "
            "sessions stop being owned by the old one"
        )
    if not before and pinned is None:
        return True, "No cloud account pinned"
    return True, "Unpinned the cloud account"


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
                "A cloud pin wiring or receipt names no readable "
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
