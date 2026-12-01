# Shared device process for DCAM cameras

## Why

On PH-BEAST, Hamamatsu's DCAM library works from **one process at a time**.
While any process has DCAM initialised, even with no camera open, every other
process's `dcamapi_init` fails with `DCAMERR_NOCAMERA`. It recovers as soon as
that process closes DCAM. Measured on 2026-11-16 with both device servers
stopped (one process held DCAM, a second listed cameras):

| Holder process | Other process sees |
| --- | --- |
| DCAM initialised, no camera open | `NOCAMERA` |
| ORCA-Fusion (CaFMOT Cam) open | `NOCAMERA` |
| C9100 (Rb HamCam) open, listed after 0 s, 20 s, 45 s | `NOCAMERA` |
| Camera opened then closed, process alive | both cameras |
| Holder exited | both cameras |

So `CaFMOT Cam` and the `Rb Rearrangement Rig` (whose `Rb HamCam` is the other
DCAM camera) cannot run as two processes. Whichever starts second fails, which
happened repeatedly on 2026-11-16. The docstrings in `drivers/hamamatsu.py`
that say a camera held by another process is merely skipped are wrong on this
PC.

The cameras therefore have to share a process. To the user they must stay two
separate things.

## Goals

- `CaFMOT Cam` and `Rb Rearrangement Rig` run in one process on PH-BEAST.
- Each starts, stops and restarts on its own: stopping or restarting one never
  stops, restarts or blocks the other. The rig's per-sub-device control (HamCam,
  SLM) keeps working as now.
- A slow call on one (a 20 s HamCam acquisition, a coordinator batch) does not
  hold up calls to the other.
- The Devices tab still shows the rig with its HamCam and SLM rows, and
  `CaFMOT Cam` as a separate row, with the same Start/Stop toggles, from any PC.
  The shared process is not a row the user manages.
- Clients are untouched: `get_device(...)`, ports, Device Status probing and the
  Experiment Manager's reservations all work as now.

## Non-goals

- Making DCAM itself multi-process.
- Sharing processes across PCs, or any group other than this one; the mechanism
  is general, but only this group is configured.
- Changing composites or coordinators.

## Anti-goals (failure even if it "works")

- One member's call stalling the other's (one sipyco event loop for both).
- The rig's coordinator depending on `CaFMOT Cam` being up.
- A new row or button the operator has to start before the devices.
- Two copies of the shared process running at once, which brings the DCAM
  failure straight back.

## Constraints

- A sipyco server runs plain `def` methods inline on one asyncio loop, so every
  member needs its **own** event loop, thread and server.
- Signal handlers can only be installed on the main thread.
- On Windows, stopping a process is `TerminateProcess`: no teardown runs. A
  member must therefore be stopped through the shared process, never by killing
  it, while the other member should keep running.
- A native crash in any member kills the whole process. The DCAM
  probe-in-a-child (`_probe_dcam_library`) stays and covers the known case. The
  rest is the accepted cost of sharing.
- CONFIG is the single source of truth for what runs where. Adding a port in the
  middle of CONFIG renumbers every later port.

## Approaches considered

1. **Shared host process (chosen).** Members keep their own config entries and
   ports. One process serves each member on its own thread, loop and port, and
   has a small control port to start and stop members. The GUI asks it to start
   and stop members instead of spawning a process per row.
2. **Fold `CaFMOT Cam` into the rig composite and hide it in the GUI.** Rejected:
   the coordinator only runs while every sub-device is up, so `CaFMOT Cam` being
   down would disable rearrangement; both cameras would share one event loop and
   block each other; stopping the rig would stop `CaFMOT Cam`.
3. **A DCAM broker process, with both camera drivers as proxies to it.**
   Rejected: frames would cross a process boundary, which undoes the reason the
   HamCam sits in the same process as the SLM.

The user chose 1.

## Design

### Config

- A new top-level section, `CONFIG["DeviceProcesses"]`, declared **last** in
  `CONFIG` so its port does not renumber any existing one:

  ```python
  "DeviceProcesses": {
      "PH-BEAST DCAM": {"host": HOSTS["PH-BEAST"], "port": get_next_port()},
  },
  ```

- A top-level `CONFIG["Devices"]` entry joins a group with
  `"process": "PH-BEAST DCAM"`. Here: `Rb Rearrangement Rig` and `CaFMOT Cam`.
  A comment at the group says why (DCAM is single-process on that PC).
- Validation, failing loudly at startup like other config errors: a member's
  `host` must equal its group's `host`; `"process"` must name an existing group;
  `"process"` is only allowed on top-level entries, not on sub-devices.

### The shared process

- A new script, launched by the standard protocol:
  `python <script> "<group>" [--start <member> ...]`.
- On its main thread it serves a **control** RPC target on the group's port:
  `status()` → `{member: "up" | "failed" | "stopped"}`, and `start(member)`,
  `stop(member)`, `restart(member)`, each returning the member's state
  afterwards, like `_RigControl`. Member names match leniently, like
  `_RigControl.resolve`.
- Each running member has its own thread. That thread builds the member with
  `build_spec` (so a composite member is a full composite with its own
  `rigcontrol`), then serves it with an `RPCServer` on its own event loop at the
  member's own `host`/`port`, exactly as `run_device_server` does today but
  without installing signal handlers. A build failure is logged exactly as now
  ("Device %r failed to start") and leaves the member `"failed"`. The other
  member and the process are unaffected.
- `stop(member)` makes that member's server terminate, waits for its thread, and
  runs the member's teardown. Calls in flight finish first, as on a normal stop.
- **The process exits when a stop or a failed start leaves no member up.** This
  keeps today's behaviour for the operator: a device that fails to start makes
  its row show the exit, and stopping everything leaves no process behind.
- On SIGTERM or Ctrl+C on the main thread, it stops every member (teardowns
  run), then exits.
- **Single instance:** if the group's control port is already bound, the new
  process exits with an error naming the group, so two copies never coexist.

### GUI (Devices tab on the host PC)

- `DevicesPanel` keeps one owner object per group whose host is this PC. Member
  rows stay ordinary rows (same name, address, status from the Device Status
  feed, same toggle), but their start and stop go through that owner, not a
  `Popen` of their own:
  - start: if the group's process is not running, spawn it with
    `--start <member>`; otherwise call `start(member)` on its control port.
  - stop: call `stop(member)` on the control port.
  - Control calls run off the GUI thread; building a device takes seconds.
- At GUI launch, every `active` member of a group is started by **one** spawn
  with all of them in `--start`, not one spawn per row.
- If the group process exits unasked, each member row that was up or starting
  shows "crashed", and the exit code is logged once, naming the group and its
  members.
- Closing the GUI stops the group's process, as it does for the device processes
  it owns today.
- Remote requests from other PCs are unchanged: they reach the member row, which
  goes through the owner.
- Member rows get a tooltip saying which devices they share a process with, and
  why.
- Rows of devices whose host is another PC are unchanged. They are feed-driven
  and send requests to the host PC's GUI.

### Orphans, kill-stale, standalone launch

- Stopping an orphaned member (running, but not started by this GUI) calls
  `stop(member)` on the group's control port instead of killing a process.
- `pytweezer-kill-stale` finds the group process like any other device server.
- `pytweezer-device "<member>"` runs the group process in the foreground with just
  that member started. If the group's process is already running, it exits with
  a message saying so and how to start the member through it.

### DCAM diagnostics (small, alongside)

- When `dcamapi_init` returns `DCAMERR_NOCAMERA`, the error says which other
  processes have `dcamapi.dll` loaded (pid and command line), so the next
  occurrence is a one-line diagnosis.
- Correct the `hamamatsu.py` docstrings that claim cameras held by another
  process are merely skipped.

### Docs and skills

- `pytweezer-device-framework` gets a section on shared device processes (why,
  config, lifecycle, the one-loop-per-member rule). `pytweezer-architecture`
  gets the new `DeviceProcesses` section and launch line. `add-device-driver`
  notes that DCAM devices on one PC must share a group. Approving this design
  approves these skill changes.

### Tests (per the `write-tests` skill)

- Group process with two simulated members on loopback ports: both answer; a
  blocking call on one does not delay the other; stopping or restarting one
  leaves the other answering; a member that fails to build leaves the other
  up; the process exits when the last member stops or fails.
- A composite member keeps its `rigcontrol` working inside the group.
- Config validation: host mismatch, unknown group, `"process"` on a sub-device.
- Single instance: a second process for the same group exits with an error.
- Kill-stale and orphan stop find the group process.

## Left to the builder

- Module, class and CLI names.
- How a member's server thread is told to stop.
- How the GUI owner is wired into `ManagedRow`, provided rows look and behave as
  described above.
- Whether the group process reuses `serve()` with signal handling made optional
  or has its own serving loop.
