# Automatic switching: the exact rules

Reference for `cswap auto`, and for the menu bar's auto-switch, which runs the same engine. Everyday use is in the [README](../README.md#automatic-switching).

## Strategies

Set with `--strategy`, or `cswap config set autoswitch.strategy`. In the TUI's auto-switch view, `s` changes it for that session.

- `best` (default) stays put until the active account nears its limit, then moves to the account with the most quota left.
- `weekly-first` switches at the same lines as `best`, with the same landing rules and hysteresis margin, but among the accounts that qualify it lands on the one whose **weekly window resets soonest** (most quota left breaks ties), so weekly quota that would otherwise expire unused gets spent first. Its at-limit and failover escapes, and the all-over-the-lines case, rank by quota left exactly as `best` does.
- `consume-first` proactively keeps you on the account whose **weekly window resets soonest** — use-it-or-lose-it — switching to a sooner-resetting account (with room to spare) even below the threshold, so perishable weekly quota isn't wasted.
- `priority-consume-first` follows your own ranking first (see *Account priority tiers* below), then the soonest weekly reset within a tier.
- `dynamic` is `consume-first` with fewer early moves, since each move makes Claude Code write its prompt cache again on the other account. It leaves early for an account whose weekly window resets sooner in two cases. One is a pause: for an hour, no 5-hour or 7-day reading of the account in use has changed, so the prompt cache has expired anyway. The other is that waiting could let the sooner account's weekly quota lapse: its reset is nearer than the time its quota, up to its 7-day switch line, takes when the work fills half of what all accounts in rotation hold (a full week for a whole quota with two accounts, two fifths of a week with five). The real pace is not measured, plans of different sizes count alike, and readings are whole percents, so less than one point of work an hour looks like a pause. With no history of the account in use (the first start, or just after a switch it sees), the hour starts then. Every line, the hysteresis margin and the rest of this page apply as under `consume-first`, except that an early move may go straight back to the account it just left.

  A switch you make by hand while auto-switch runs, or since it last ran, is kept: a pause does not move it, and it leaves early only when waiting could let a sooner account's weekly quota lapse. A `/login` into another managed account is kept the same way, unless `autoswitch.returnAfterLogin` is on (see [Going back after a `/login`](#going-back-after-a-login)). Quota past an account's weekly cap is never spent, so it does not count as quota that could lapse.

  With `--model`, when the watched models' weekly windows are all that leaves no account to work on, it decides by the 5h and 7d windows.

## Cooldown and hysteresis

A cooldown (default 5 min) and a hysteresis margin stop it flip-flopping near the threshold: a proactive switch only lands on an account that's below the threshold *and* better than the current one by the margin — a candidate that clears the margin is always taken, but two accounts hovering at the line never ping-pong. When every account is already over its switch lines, it moves to the one with the most quota left before a limit (the lowest usage on its fullest window, whatever line that window carries) under `best`, `weekly-first`, `consume-first` and `dynamic` alike, once that account has twice the current one's remaining quota or 3 points more than it, whichever is less. When every account is exhausted it keeps checking on a bounded slow cadence, waking sooner for an imminent reset. `priority-consume-first` does neither: it holds rather than land on an account over its lines (see [Account priority tiers](#account-priority-tiers)). Under every strategy, though, a spent active account that none can take over from waits on the spent account that can serve again first, if that is more than five minutes before it can itself.

Under `consume-first` the margin (10 points by default, `autoswitch.hysteresisPct`) is instead the room a landing needs. A move made below the threshold only lands on an account with at least that many points left under every one of its lines, each window against its own line: the cooldown that move starts would otherwise hold it on an account that crosses its line minutes later. Setting the margin to 0 removes that bar. A move forced by the active account's line prefers targets with that room, under `weekly-first` too, and still takes the soonest reset when none has it. An at-limit or failover escape lands on an account below its lines before one over them under every strategy; under `consume-first` it keeps the soonest-reset order only among accounts with that room, and otherwise takes the one with the most quota left.

With `--include-api-key-accounts`, an API-key account is the last resort. Once on one, auto-switch stays until another account is known to be below its switch lines, and it never moves from one API-key account to another.

A weekly window (7-day, a per-model one counted with `--model`, or a counted spend limit) that reads 99% or more counts as spent, under every strategy and for `cswap switch --strategy`: the usage API reports whole percents, so the next one is the limit. So a weekly line above 99 acts at 99. The 5-hour window is spent at 100%. Switching to a named account is not restricted.

## A separate line for the weekly windows

Set with `--weekly-threshold 97`, or `cswap config set autoswitch.weeklyThreshold 97`.

One threshold compared against the busiest window forces the same number on windows that want different ones — the 5-hour window recycles in hours (an overshoot costs one interrupted turn), while the weekly window is the budget (quota unspent before its reset is gone). With a weekly line, the 7-day window and any per-model window (`--model`) are judged against it and the threshold keeps governing the 5-hour window; every window is compared against its own line, so 7d 93% under a 97 line holds while 5h 95% under an 85 line switches, and the log names the window it measured (`7d 93% < 97%`). Points on different windows are not the same amount of work — the lines are comparable, the clocks are not.

## Per-account threshold

`cswap threshold <num|email> <pct>` gives one account its own switch-away line (40–99.9) in place of the global one: auto-switch leaves that account when *its* line is reached and prefers candidates still under *theirs*, with ranking and the hysteresis margin counting room under each account's own line rather than raw headroom. Like the global threshold it is a switch-away line, not a hard cap — with nothing under its line, or the active account at its limit, it still lands somewhere rather than stall (`priority-consume-first` is the exception: it holds, see below). With a weekly line set, the override applies to the 5-hour window only. Accounts without one keep the global threshold. `cswap threshold` alone lists the default and every override, `--unset` clears one, and the [TUI](../README.md#interactive-dashboard-tui) shows a `th 85%` badge.

## Per-account weekly cap

`cswap threshold <num|email> <pct> --weekly-cap` (50–100; 100 is no cap, `--unset` clears it; the TUI sets it too, from its *Weekly cap…* menu) is a ceiling on one account's weekly windows: the 7-day one and every per-model one its usage reports, whatever `--model` names, and a counted spend limit. The 5-hour window never counts. Under every strategy auto-switch never lands on an account at its cap to work on it, and leaves one at once, without waiting for the cooldown, while another can take over. With no account that can serve, it moves to the one at its limit that resets soonest, so work pauses there instead of going on past the cap; a capped account is one of those only when it is at its limit too and the reset that ends the limit ends the cap. With none of those either it stays, and the log names each capped account (when every account is at its limit it may report only that all are exhausted).

The cap is checked when the account's usage is read, so what is used between two checks can pass it. A manual `cswap switch <num|email>` or plain `cswap switch` still lands on a capped account and says so; `--strategy best` and `next-available` skip it. The cap is independent of both switch lines: setting one leaves the others alone. The TUI shows a `cap 90%` badge, and `at cap 90%` once the cap is reached.

## Account priority tiers

`cswap priority <num|email> <tier>` ranks an account for the `priority-consume-first` strategy: higher tiers are used first, accounts without one are tier 0 (valid tiers are 0–1000), and within a tier the account whose weekly window resets soonest goes first. It moves back to a higher tier as soon as that account is usable again (after the cooldown), and when nothing qualifies, even at the limit, it holds and keeps polling instead of landing on an account at or over its switch lines, except that a spent active account waits on the account that can serve again first, and one at its weekly cap, spent or not, moves to any account that can still serve and waits like that only when there is none. Tiers alone change nothing; `best`, `weekly-first`, `consume-first`, `dynamic` and manual switching ignore them. It uses neither the hysteresis margin nor the exhausted slow cadence described above: equal tiers and reset times keep the active account, and a blocked state keeps polling at the normal interval. `cswap priority` lists every account's tier and `--unset` clears one.

## Holding an account out of rotation

To hold an account out of rotation yourself — a work account you don't want touched, one you're resting — run `cswap disable <num|email>`; `cswap enable <num|email>` puts it back. Disabled accounts are skipped by auto-switch, bare `cswap switch`, and the `best` / `next-available` strategies, but stay fully managed and remain a valid explicit `cswap switch <num|email>` target. They show a `(disabled)` marker in `cswap list`, in the [TUI](../README.md#interactive-dashboard-tui), and in the [menu bar](../README.md#menu-bar-macos) — both of which also let you toggle the state in place (TUI: menu → *Disable / enable account…*; menu bar: *Disable / enable account*).

Disabling the account you are on also makes a running auto-switch leave it, without waiting for the cooldown, at its next check that finds another account to go to. It is left as an account at its limit is, an API-key account included; only a `/login` not yet saved in its slot waits while that account is under its lines, under `dynamic`, and under the other strategies with `autoswitch.returnAfterLogin` on. The next switch, by hand or automatic, ends that: to stay on the account, run `cswap switch <num|email>` for it (a `/login` is not a switch). On any disabled account it is not to leave, auto-switch is paused and makes no switch, the way back after a `/login` aside. `cswap enable <num|email>` ends the pause, and so does moving to an account in rotation, by a switch or a `/login`.

Automatic selection also skips an account whose stored login has passed the end date recorded with it, until you sign in again with `cswap login <num>`; the account you are on is not dropped for this.

## Going back after a `/login`

A `/login` in Claude Code as another managed account moves your work to that account, and auto-switch carries on from there. If you use `/login` to renew a login, `cswap config set autoswitch.returnAfterLogin true` changes that (it is off by default): at its next check auto-switch goes back to the account it was using, under every strategy and without waiting for the cooldown. The switch is shown as `login-renewed`. Until it goes back, running sessions work on the account you signed in to. A way back from a disabled account runs in the same way; until it does, and where there is none, auto-switch is paused on that account: the check then reports `active-held-out`, at the account's lines too (under `dynamic`, a check that could not refresh the former account's login for the way back reports that error instead, unless the login was refused or is in use).

A `/login` is told from a switch by the account cswap records as active: `cswap switch N`, `cswap add` and any switch that moves you write it, and a `/login` does not. A `/login` is therefore undone only if the record still names the account that an earlier check of the running auto-switch saw logged in. One made before auto-switch started stays, so `cswap auto --once` never goes back. `dynamic` asks only that the record and the login have agreed at some earlier check, and goes back to the account recorded now. So it also undoes a `/login` made right after a `cswap switch`, and it follows a switch made from another config directory.

It does not go back, and carries on from the account you signed in to, when the former account is at one of its switch lines or its weekly cap, is disabled, has a login that ended, is refused or cannot be refreshed just then, has usage that cannot be read, cannot be switched to, is an API-key account, or is used by a `cswap run` session. `dynamic` then takes the account its own order names at once. It tries a refresh that failed for the network again at the next check, while the account you signed in to has room or auto-switch is paused on it. A `/login` with an API key stays too. To keep the new account on purpose, run `cswap switch N` or `cswap add` before the next check.

It goes back only once the new login is saved in its account's slot, which the next reading of that account's usage does, usually within a few minutes. Until then, and while that account is below its lines, the check reports `login-not-saved` and moves nowhere. When nothing can confirm whose login it is, that can last until the account reaches its line. `cswap add` saves the login at once and keeps the new account. With the setting off, `dynamic` waits the same way before it moves early.

## Per-model limits

By default only the account-wide 5h/7d windows drive switching. If you work on one model and hit its **weekly per-model limit** first (e.g. Fable), add `--model Fable` (or `cswap config set autoswitch.model Fable`) to fold that model's window into the decision, so it switches off an account whose model quota is spent even while its 5h/7d windows still have room. Under `dynamic`, once those model windows are all that leaves no account to work on (the active account is at one of its lines, no other has 2 points under each of its own, and without the model windows one of these accounts is under all of its lines), they are not counted until one has room with them again, and they alone never move you to an API-key account; the poll line says so (`modelWindowsFull` in `--json`). While they are counted, an account that a running `cswap run` session uses, or whose session records cannot be read, does not count as having that room. One exception and the way back from it: while the account in use has such a window spent (99%), they stay counted as long as another account has 2 points under its 5h and 7d lines and 2 points short of 99% on each such window, whatever that window's line, and while they are not counted an account with one spent is not moved to by choice unless the one in use has one spent too, and comes last when a line forces a move.

**Model names** are Anthropic's own per-model `display_name`s, matched case-insensitively. The exact strings for your accounts are the per-model rows in `cswap list` (e.g. a line reading `Fable: 100%`).

A setup-token account (`cswap add-token`) has a Fable row only with `usage.fableProbe` on, next to `usage.headerProbe`. Without it, `--model Fable` leaves that account's reading shown but not used for switching, except while `dynamic` is not counting the model windows.

## Accounts with no 5-hour window

When the usage API reports no `five_hour` window for an account (verified Ultra accounts have no 5-hour limit), cswap judges it on its 7-day window and any `--model` window alone and shows no 5h row. A setup-token read through the rate-limit headers (`usage.headerProbe`) is judged the same way when its response carries no 5-hour headers at all; a 5-hour header without a usable utilization fails the reading instead.

## Usage polling

Usage polling is adaptive: the active account and every account whose poll is due, busy alternates watched more closely, and exhausted ones checked about every ten minutes (or slower after 429s). One machine starts at most 28 usage checks of an account in an hour.
A running `cswap auto` also looks every few seconds whether another process, such as `cswap import-usage`, stored a reading that has the active account full, and then checks at once instead of at the end of its wait.
An account whose organization has no plan to read is asked once a day, or sooner once `cswap login`, `cswap add` or `cswap import` stores a new login for it. If it is the active account and its token expires, auto-switch does not hold on it for long but moves on.

## When something fails

It fails safe: if a usage check errors it keeps trusting the last-known numbers, for a bounded time, while retries back off, and an expired token on an idle machine makes it hold rather than fail over (Claude Code refreshes the token on your next message). A window whose reset time has passed counts as unused until the next reading. A hold that lasts past half an hour counts toward a failover after all, and the other accounts are read again for it, unless the token could not be refreshed for lack of network: then it keeps holding. When the active account is at its limit and no other subscription account qualifies or can be switched to, an account whose last check got a 429 is judged on its last reading, however old, as long as that reading showed room, names a reset, and no window of it has reset since; `priority-consume-first` does not do this. Unless `autoswitch.includeUsageBilledAccounts` is on, an active account that is billed by use and reports no rate-limit window is not a failed check: auto-switch stays on it, reporting `active-spend-only`, until its spend reaches 100% of the limit.

The active account is the exception while its usage checks are being rate-limited (a 429). It is the one being used, so its last-known numbers only show how far it had got: enough to act on once they reach a switch line, not enough to stay on. Once they are more than five minutes old the check reports `active-usage-stale`, and after `autoswitch.unhealthyTicks` such checks (about eight minutes after the last good reading by default) it moves, once the cooldown allows, to an account it has just read with at least the hysteresis margin of room under every one of its lines. While no account qualifies it stays and reports `no-verified-target`. An ordinary switch straight back to the account it just left waits until that account's usage has been read again. One refused check is enough to start this. If that refusal is the first failed check in a row and its backoff is five minutes or less, an account last read more than 15 points below every one of its lines is not left before the backoff ends, unless that reading stops counting first: at two hours old, or when one of its usage windows resets.

An account whose refresh token has died is quarantined and reported until you either sign it in again with `cswap login N`, or replace its stored credentials from a known-good export. A plain `cswap import backup.cswap` replaces dead-token slots on its own (`--force` is still required to replace other existing accounts; note a stale export can carry an already-superseded token). A refusal met by `cswap run` counts as well, even while the stored access token has time left. When the new login is the active one, a later usage check saves it without `cswap add`, once the profile endpoint confirms it belongs to that account; until then the account stays reported and the check is retried with the usual backoff. A new login is saved without `cswap add` too when Claude Code's config names another account: a usage check asks the profile endpoint whose it is and stores it for the account and organization that answer names, without switching. A try that saves nothing is repeated after a few minutes. On macOS, a `/login` made over ssh, where the Keychain is locked, is saved to its account by the next usage check or switch at which the Keychain can be read, while its access token lasts (about eight hours). An account that holds an API key or a setup token keeps it, and so does one marked "re-login needed" whose `cswap run` session holds a newer login that was not refused. A stored login whose access token ends later than the new one's, and that was not refused, stays too. An account set aside because its stored login belongs to another account comes back only once it holds its own login again. A login that carries no account ids and whose access token has expired is recognised only after something renews it, such as `cswap list`. API-key accounts are never rotated onto unless you pass `--include-api-key-accounts`.

An account billed by use, which reports no rate-limit window, is not ranked and never a target unless you run `cswap config set autoswitch.includeUsageBilledAccounts true`. Its spend, as a share of the spend limit, is then its one window, which resets when the reading says, else at the start of the next month (UTC). It is judged like a weekly window, active or not, by auto-switch and `cswap switch --strategy best`, and `--strategy next-available` skips it once it is spent. This spends money, and only the switch lines and a [weekly cap](#per-account-weekly-cap) hold it back. A spend without a limit stays unknown, and the extra usage of an account that has windows is never counted.

Auto-switch passes over an account that a running `cswap run` session uses, or one whose session records cannot be read. In the second case the log names the folder.

An account that cannot be switched to because its stored config is damaged, or its session profile is newer than its stored login, is reported as an error and passed over for the next one. It is not quarantined, and is tried again at the next switch.

## Running alongside Claude Code

Runs safely alongside Claude Code: switches take the same credential locks Claude Code uses, so a swap never collides with a token refresh. If you switch or log in to another account while a check is running, that stands: the check does not switch, and reports `active-changed` (or `already-active` if you chose the account it had picked).

Recent Claude Code versions tie an open session to the account that started it. When the login changes under a session, Claude Code can stop it with "This session belongs to another account" until you answer, and background agents running in it can be ended rather than left waiting. So by default an open session does not carry on unattended across an automatic switch. Sessions started after the switch are not affected.

To let open sessions carry on, run `cswap config set claude.disableAccountDialog true`. It sets `CLAUDE_CODE_DISABLE_ACCOUNT_DIALOG=1` in the `env` block of Claude Code's own `~/.claude/settings.json`, which you can also do by hand or in your shell; a project's `.claude/settings.json` cannot set it. It applies to Claude Code sessions started afterwards. Scripted `claude -p` runs that resume an earlier conversation can be stopped the same way, and the same setting lets them continue.

Claude Code asks because continuing shares the conversation's history with the account you switched to, so leave the check on if your accounts should not see each other's work. `cswap auto` reminds you of the setting when it starts; `cswap config set claude.disableAccountDialog false` keeps the check and hides that reminder. Answering the dialog with "don't ask again" does the same as the setting for one pair of accounts, in one direction.

This behaviour is recent and still changing; Claude Code's [changelog](https://github.com/anthropics/claude-code/blob/main/CHANGELOG.md) has the details for your version.

## Cron and systemd timers

For cron/systemd timers, `--once` reports the outcome in its exit code (`0` switched, `1` error, `2` nothing to do, `3` blocked: no viable target, `130`/`143` check stopped by Ctrl-C/SIGTERM), and `--json` emits one JSON event per line:

```bash
*/5 * * * * cswap auto --once --json >> ~/.cswap-auto.log 2>&1
```

## One live engine per machine

Only one engine switches at a time, whether it is `cswap auto`, the TUI or the menu bar. A second one is on standby: it switches nothing, says so, and takes over once the first stops. An engine started while the previous one still finishes a check is also on standby until its next check. A `cswap auto --once` that would have switched while another engine is live changes nothing and exits `2`.

## Decision log

`cswap config set autoswitch.decisionLog true` writes each event of a live engine, with its reason, to `autoswitch-decisions.log` in the backup directory (rotated at 1 MB, two old files kept). It is off by default. The file holds account emails.

## Defaults

Defaults like the threshold and cooldown are configurable with `cswap config set autoswitch.threshold 80` — flags override them (see [Configuration](../README.md#configuration)).
