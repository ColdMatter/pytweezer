---
name: pytweezer-machines
description: Work on, or read data from, another lab PC over SSH — PH-BEAST (the server PC), the Rb and CaF client PCs, ph-bonesaw. Use whenever the task needs something that lives on another PC (the server's data root, saved-parameter log, measurement files, logs, database), when asked to check, update, start or stop pytweezer on a lab PC, when `pytweezer-machines` or `ssh beast` comes up, or when you are about to say a file or service "is on the server PC" and so out of reach. It is not out of reach; read this first.
---

# Lab PCs over SSH

Agents may SSH to any PC in `MACHINES` (`pytweezer/configuration/config.py`) and
work on it. Reading is always fine. **Ask the user first before anything that
could affect a running experiment or whoever is using that PC** (the list is
below). Don't conclude that something is unreachable because it is on another
PC: try, read-only, first.

## Reaching a PC

- `MACHINES[name]` gives `address`, `user`, `repo` (the pytweezer checkout),
  `os` and `launcher` (`server` or `client`, the GUI that runs there). PH-BEAST
  (10.59.3.1, user `tweez`) is the server PC; `ssh beast` works from a PC with
  the key installed.
- **The remote shell is `cmd`**, not PowerShell or bash. For a PowerShell script
  use `-EncodedCommand` (see `pytweezer/machines.py`; piping a script to
  `powershell -Command -` over SSH is unreliable). WSL is behind
  `wsl -d Ubuntu-24.04 -- <command>` (ChillTheBeams runs there as user `sim`;
  see the bay3 `beast-sims` skill).
- In Python, `from pytweezer.machines import machines, run` and
  `run(machines(["PH-BEAST"])[0], r"dir C:\...")` gives a `CompletedProcess`
  over batch-mode SSH (never prompts, times out). Prefer it to hand-built `ssh`
  lines.
- `uv run pytweezer-machines status` (read-only) shows, for every PC: whether it
  is reachable, its branch, commits behind/ahead, whether the checkout is dirty,
  and **who holds the GUI**. Run it before acting on a PC.
- `reach` column: `no key` means this PC's key isn't installed there (the user
  runs `install_key`; it needs their password); `host key changed` means stop
  and tell the user, do not clear it yourself.

## Where things are

On PH-BEAST the checkout is `C:\Users\tweez\ColdMatter\pytweezer`, and the
Experiment Manager's data root is its `data\` folder (`data_root` is `None` in
CONFIG, so `<repo>\data`): measurement `.h5` files, `queue_state.json`,
`saved_parameters.json` and `saved_parameters_log.jsonl`. Logs are under
`logs\` in the checkout. The checkout there may be on a branch other than main
and have uncommitted work in it: it is someone's working copy.

## Ask first

Check with the user before any of these on a lab PC:

- starting, stopping or restarting a process or the pytweezer GUI
  (`pytweezer-machines start|stop|update` included), or killing anything you
  did not start;
- `git` changes in its checkout (pull, checkout, stash, reset): the checkout
  may hold someone's uncommitted work;
- writing to the lab database, the data root, saved parameters, the queue or
  anything on a hardware-facing path;
- touching the SLM, cameras, MOTMaster or any device the running experiment may
  hold;
- installing or updating software, changing settings, rebooting;
- anything heavy (the server also runs the experiment: no large searches or
  jobs without asking).

If the status table shows someone's GUI session on the PC, or a run is going,
say so when you ask.

## When a deployment step fails

If anything in a deployment doesn't work (a command rejected, a step reported
as skipped, a warning where a clean result was expected), fix the cause, or
change pytweezer's default behaviour so the step works next time. Don't work
around it by hand and move on: the next person to deploy hits the same thing.

## Fine without asking

Listing and reading files, `dir`/`type`, `pytweezer-machines status`, read-only
database queries, reading logs and measurement files. Copy data you need to a
scratch directory on this PC rather than working on it in place.

## Running pytweezer code against the server's data

Code that reads the server's files (`backfill`, `Dataset`) can read a copy
fetched with `scp` to the scratchpad. Anything that writes to the lab database
needs the writer DSN (`PYTWEEZER_DB_DSN`, set on the lab PCs and not in the
repo) and the user's go-ahead.
