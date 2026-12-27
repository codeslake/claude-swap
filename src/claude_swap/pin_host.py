"""This build's additions beside the pin connector (:mod:`claude_swap.pin`),
asked by the switcher and the TUI."""

from __future__ import annotations

import json

from claude_swap import pin


def wiring_present(_switcher) -> bool:
    """Does either config still carry a pin wiring?"""
    return bool(pin.wired_env_keys(_switcher))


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


def identity_move_is_not_a_login(switcher, before, now) -> bool:
    """Did `oauthAccount` move for a PIN reason rather than a `/login`?

    Not on the switcher: a second `def` of this name on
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
        pinned = pin.pinned_identity(switcher)
    except Exception:  # noqa: BLE001 (a tidy question must not raise here)
        return False
    if not pinned:
        return False
    pair = tuple(pinned)[:2]
    if pair not in {tuple(t or ())[:2] for t in (before, now) if t}:
        return False        # neither sample is the pin: not our doing
    data = switcher._get_sequence_data() or {}
    recorded = data.get("activeAccountNumber")
    if recorded is None:
        return False
    slot = (data.get("accounts") or {}).get(str(recorded))
    if not isinstance(slot, dict) or not slot.get("email"):
        return False
    return switcher._live_credential_is(str(recorded), slot["email"]) is True


# Claude Code seats a built-in plugin for a process's lifetime when the live
# credential's tier reads one of these. It reads the four tier keys together.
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
            spliced = pin._ask("splice_live_tier", switcher, credentials)
            if isinstance(spliced, str) and spliced:
                return spliced
    except Exception as e:  # noqa: BLE001 (an optional feature cannot block a write)
        pin._logger.warning("Pin tier splice skipped: %r", e)
    return credentials


def accounts_pinned_here(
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
        pin._logger.warning("The list of accounts pinned here is unreadable: %r", e)
    try:
        pinned = pin.pinned_identity(switcher)
        if pinned:
            key = pin._slot_for(switcher, *pinned)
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
                    kept = pin._ask("remembered_pin_identity",
                                    pin._certdir(switcher)) or {}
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
        pin._logger.warning("The accounts pinned here could not be listed: %r", e)
    return listed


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
        pin._logger.warning("Slot tier keep skipped: %r", e)
        return credentials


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
        login = pin._ask("_pointer_owner", pin._certdir(switcher))
    except Exception:  # noqa: BLE001 (a switcher with no backup dir has nothing to carry)
        return None
    if not login:
        return None
    return pin._ask("carry_live_pointers", login)


def pin_is_applying(switcher) -> bool | None:
    """Whether the daemon serving right now can actually mint the pinned token.

    THE SECOND QUESTION, and the one nothing asked. `pinned_email` answers
    "which account is it SET to", and every indicator the owner sees was lit on
    that alone: the TUI badge, the statusline, and `pin-coherence`: settings,
    proxy.json, pid and port all agreeing. Measured: all three read healthy
    while every request went out UNPINNED, because the daemon
    could not reach the macOS keychain and had marked its own record
    `unpinnable`. Nothing in this package had ever read that flag.

    The proxy's own comment says where that ends: reusing such a daemon "makes
    `cswap pin` report success forever while Remote Control sessions keep
    landing on the wrong account."

    ``False`` means SET BUT NOT APPLYING, the state worth shouting about.
    ``None`` is "cannot tell" (no extra, no daemon record, an unreadable one)
    and must read the same as healthy at the call sites: a badge that fires on
    "I could not look" is one people stop reading, which is the rule
    :func:`pin_is_broken` already follows.
    """
    impl = pin._live_impl()
    if impl is None:
        return None
    try:
        state = impl.read_daemon_state(pin._certdir(switcher))
    except Exception:  # noqa: BLE001 (a badge must not take the view down)
        return None
    if not state:
        return None
    return not state.get("unpinnable")
