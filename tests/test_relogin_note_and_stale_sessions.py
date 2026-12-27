"""A claim the code could not support: the "re-login needed" note calling
the ACCOUNT's refresh token dead. Evidence is in the commit; the test states
the state it drives.
"""
import json

from claude_swap import oauth
from claude_swap.credentials import ActiveCredentials
from claude_swap.json_output import USAGE_RELOGIN_REQUIRED
from claude_swap.switcher import SENTINEL_NOTES, ClaudeAccountSwitcher
from claude_swap.usage_store import FetchRecord

OLD = json.dumps({"claudeAiOauth": {"accessToken": "sk-old",
                                    "refreshToken": "rt-old", "expiresAt": 1000}})
NEW = json.dumps({"claudeAiOauth": {"accessToken": "sk-new", "refreshToken": "rt-new",
                                    "expiresAt": 99999999999000}})


def test_the_relogin_note_does_not_condemn_a_live_credential_that_moved_on(
    temp_home, mock_claude_config, sample_sequence_data, monkeypatch,
):
    """The note renders in a state where the account is NOT dead.

    The premise assert is the load-bearing half: it drives the real collector,
    so it fails if the backup-confirms branch ever stops being reachable and
    the wording assert below stops standing on anything.
    """
    sample_sequence_data["accounts"]["2"]["email"] = "b@example.com"
    s = ClaudeAccountSwitcher()
    s._setup_directories()
    s._write_json(s.sequence_file, sample_sequence_data)
    idents = {"2": ("b@example.com", "")}
    # Struck on the generation the BACKUP still holds.
    s._usage_store.record(
        {"2": FetchRecord(error="invalid_grant",
                          struck_fp=oauth.credential_fingerprint(OLD))},
        idents,
    )
    s._write_account_credentials("2", "b@example.com", OLD)
    # The LIVE credential rotated past it — a healthy, non-degraded read.
    monkeypatch.setattr(s, "_read_active_credentials",
                        lambda: ActiveCredentials(NEW, False, False))
    monkeypatch.setattr(s, "_get_current_account", lambda: ("b@example.com", ""))

    entries = s._collect_usage_entries(s._build_accounts_info(), fetch=set())

    assert entries["2"].sentinel == USAGE_RELOGIN_REQUIRED, (
        "PREMISE BROKEN: the backup-confirms branch did not fire, so this test "
        "no longer measures the state the note is wrong about"
    )
    note = SENTINEL_NOTES[USAGE_RELOGIN_REQUIRED]
    assert "refresh token dead" not in note and "stored" in note, (
        f"{note!r} must name the STORED copy: here the live credential "
        "authenticates and only a stored one failed"
    )
    # `no_refresh_token` strikes onto this same sentinel, sends nothing and
    # rotates nothing, so one static note must be true of both errors.
    assert "rotation" not in note and "rejected" not in note, (
        f"{note!r} is false for the no_refresh_token half of this sentinel"
    )
    # The strike supports "the refresh failed" and nothing more.
    assert "if it persists" in note and "cswap login" in note, (
        f"{note!r} must keep the remedy AND keep it conditional: one "
        "invalid_grant on a single-use grant does not require a re-login"
    )


