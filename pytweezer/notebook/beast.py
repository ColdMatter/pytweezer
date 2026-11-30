"""Run ChillTheBeams simulation jobs on PH-BEAST from a notebook.

::

    from pytweezer.notebook import beast

    job = beast.submit(
        "bdm_smoke",
        "python ~/ChillTheBeams/molecules/caf/experiments/bay3/results/blue_mot_ramp/scripts/15_freq_maps.py",
        threads=8,
        env={"SETS": "test"},
    )
    job.status()              # running / paused / finished / failed / stopped
    job.wait()                # blocks until it ends
    job.fetch("freq_test.npz")

PH-BEAST runs the jobs in its WSL Ubuntu as user ``sim``, through the ``ctb-run``
launcher set up there: every job runs at low priority, all jobs together are held
to 44 threads, and an SLM guard pauses every job while the tweezer rig uses the
SLM. A job's working directory is its own folder, ``C:\\Users\\tweez\\sims\\out\\<name>``
(``/mnt/c/Users/tweez/sims/out/<name>`` in WSL): its inputs are copied there, and
whatever it writes there can be fetched. It runs against PH-BEAST's own
ChillTheBeams clone and build (``$CTB_REPO``), which this module never changes.

Every call goes over SSH to the PH-BEAST entry in ``MACHINES``, so this PC's key
must be installed there once: ``uv run pytweezer-machines setup PH-BEAST``.
"""

import base64
import getpass
import json
import re
import shlex
import shutil
import socket
import subprocess
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pytweezer import machines
from pytweezer.configuration.config import this_pc_address
from pytweezer.logging_utils import get_logger

logger = get_logger("notebook beast")

MACHINE = "PH-BEAST"
_DISTRO = "Ubuntu-24.04"
_OUT_WINDOWS = "C:/Users/tweez/sims/out"
_OUT_WSL = "/mnt/c/Users/tweez/sims/out"
_JOB_NAME = re.compile(r"[A-Za-z0-9._-]+")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENDED = ("finished", "failed", "stopped")


class BeastError(RuntimeError):
    """PH-BEAST could not be reached, or refused or failed a request (the message says which)."""


@dataclass(frozen=True)
class JobStatus:
    """One job as PH-BEAST sees it.

    ``state`` is ``running``, ``paused`` (by the SLM guard), ``finished`` (exit 0),
    ``failed`` (another exit code), ``stopped`` (ended without an exit code: killed,
    or PH-BEAST restarted) or ``missing`` (no such job). ``commit`` is the
    ChillTheBeams commit the job ran against.
    """

    name: str
    state: str
    exit_code: int | None
    threads: int | None
    started: str
    commit: str
    last_line: str


class Job:
    """A job on PH-BEAST, by name. :func:`submit` returns one; :func:`job` finds an existing one."""

    def __init__(self, name: str) -> None:
        self.name = _check_name(name)

    def __repr__(self) -> str:
        return f"beast.Job({self.name!r})"

    def status(self) -> JobStatus:
        """Where the job is now."""
        return _statuses([self.name])[0]

    def log(self, tail: int | None = None) -> str:
        """The job's ``run.log`` (launcher lines, then the command's output), or its last ``tail`` lines."""
        log = f"~/jobs/{self.name}/run.log"
        return _wsl(f"tail -n {int(tail)} {log}" if tail else f"cat {log}")

    def wait(self, poll_s: float = 30, timeout_s: float | None = None) -> JobStatus:
        """Block until the job ends, checking every ``poll_s``, and return its final status.

        Raises:
            TimeoutError: it is still running or paused after ``timeout_s``.
        """
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while (status := self.status()).state not in (*_ENDED, "missing"):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"job {self.name} is still {status.state}")
            time.sleep(poll_s)
        return status

    def files(self) -> list[str]:
        """The files in the job's folder, as paths relative to it."""
        listing = _wsl(
            f"cd {_OUT_WSL}/{self.name} && find . -type f -printf '%P\\n' | sort"
        )
        return listing.splitlines()

    def fetch(self, *names: str, to: str | Path | None = None) -> list[Path]:
        """Copy files from the job's folder to ``to`` (default: a folder named after the job).

        With no ``names``, every file in the job's folder is copied.
        """
        names = names or tuple(self.files())
        destination = Path(to if to is not None else self.name)
        destination.mkdir(parents=True, exist_ok=True)
        fetched = []
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy(f"{_OUT_WINDOWS}/{self.name}/{name}", target, upload=False)
            fetched.append(target)
        return fetched

    def kill(self) -> str:
        """Stop the job (its whole process group). Only for jobs you started."""
        return _wsl(f"ctb-kill {self.name}").strip()


def submit(
    name: str,
    command: str | list[str],
    threads: int = 8,
    inputs: list[str | Path] = (),
    env: dict[str, str] | None = None,
) -> Job:
    """Start a job on PH-BEAST and return at once.

    Args:
        name: A new job name (letters, digits, ``.``, ``_``, ``-``). A name already
            used on PH-BEAST is refused, so earlier jobs' logs and outputs are kept.
        command: Run by bash in the job's folder: a string may use pipes, ``~`` and
            ``$CTB_REPO`` (PH-BEAST's ChillTheBeams clone); a list is quoted word by word.
        threads: ``OMP_NUM_THREADS`` for the job. PH-BEAST refuses a job that would
            take all running jobs above 44 threads.
        inputs: Local files copied into the job's folder before it starts.
        env: Extra environment variables for the command.

    Raises:
        BeastError: PH-BEAST refused the job or could not be reached.
    """
    _check_name(name)
    env = dict(env or {})
    for key in env:
        if not _ENV_NAME.fullmatch(key):
            raise ValueError(f"not an environment variable name: {key!r}")
    inputs = [Path(path) for path in inputs]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    shell_command = command if isinstance(command, str) else shlex.join(command)
    folder = f"{_OUT_WSL}/{name}"
    record = {
        "name": name,
        "command": shell_command,
        "threads": threads,
        "env": env,
        "inputs": [path.name for path in inputs],
        "submitted_by": f"{getpass.getuser()}@{socket.gethostname()}",
        "submitted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    record_b64 = base64.b64encode(json.dumps(record, indent=2).encode()).decode()
    _wsl(
        f"if [ -e ~/jobs/{name} ] || [ -e {folder} ]; then "
        f"echo 'job name {name} is already used on PH-BEAST; choose another' >&2; exit 3; fi\n"
        f"mkdir -p {folder} && echo {record_b64} | base64 -d > {folder}/job.json"
    )
    for path in inputs:
        _copy(path, f"{_OUT_WINDOWS}/{name}/{path.name}", upload=True)

    assignments = " ".join(
        shlex.quote(f"{key}={value}")
        for key, value in {"CTB_REPO": "/home/sim/ChillTheBeams", **env}.items()
    )
    in_folder = f"cd {folder} && {shell_command}"
    answer = _wsl(
        f"ctb-run {name} --threads {int(threads)} -- "
        f"env {assignments} bash -c {shlex.quote(in_folder)}"
    )
    logger.info("Submitted job %s to PH-BEAST: %s", name, shell_command)
    for line in answer.splitlines():
        if line.startswith("note:"):
            warnings.warn(
                f"job {name}: {line.removeprefix('note:').strip()}", stacklevel=2
            )
    return Job(name)


def job(name: str) -> Job:
    """An existing job, by name.

    Raises:
        BeastError: PH-BEAST has no job of that name.
    """
    found = Job(name)
    if found.status().state == "missing":
        raise BeastError(f"PH-BEAST has no job {name}")
    return found


def jobs() -> list[JobStatus]:
    """Every job on PH-BEAST, newest first."""
    return _statuses(None)


def guard() -> str:
    """Whether the SLM guard lets jobs run now: ``running``, ``paused: <why>``, or ``not running``."""
    answer = _wsl(
        "read -r mode t n why < /run/ctb-enforcer.state 2>/dev/null || { echo 'not running'; exit 0; }\n"
        "[ $(( $(date +%s) - t )) -le 10 ] || { echo 'not running'; exit 0; }\n"
        '[ "$mode" = stop ] && echo "paused: $why" || echo running'
    )
    return answer.strip()


def _check_name(name: str) -> str:
    if not _JOB_NAME.fullmatch(name):
        raise ValueError(
            f"job name {name!r}: use letters, digits, '.', '_' and '-' only"
        )
    return name


def _statuses(names: list[str] | None) -> list[JobStatus]:
    """Each named job's status (all jobs, newest first, when ``names`` is None)."""
    folders = (
        " ".join(f"~/jobs/{name}" for name in names)
        if names is not None
        else "$(ls -td ~/jobs/*/ 2>/dev/null)"
    )
    # One tab-separated line per job: name, state, threads, exit code, first log line, last log line.
    script = (
        f"for d in {folders}; do d=${{d%/}}; n=$(basename $d)\n"
        '  if [ ! -e "$d/run.log" ]; then printf "%s\\tmissing\\n" "$n"; continue; fi\n'
        '  pg=$(cat "$d/pgid" 2>/dev/null || echo 0)\n'
        '  if [ "$pg" != 0 ] && kill -0 -- "-$pg" 2>/dev/null; then\n'
        '    [ "$(ps -o stat= -p "$pg" | cut -c1)" = T ] && st=paused || st=running\n'
        "  else st=ended; fi\n"
        "  code=$(grep -E '^exit [0-9]+ ' \"$d/run.log\" | tail -1 | cut -d' ' -f2)\n"
        '  printf "%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" "$n" "$st" "$(cat "$d/threads" 2>/dev/null)" "$code" '
        "\"$(head -1 \"$d/run.log\" | tr '\\t' ' ')\" \"$(tail -1 \"$d/run.log\" | tr '\\t' ' ' | cut -c1-200)\"\n"
        "done"
    )
    statuses = []
    for line in _wsl(script).splitlines():
        fields = line.split("\t")
        if fields[1] == "missing":
            statuses.append(JobStatus(fields[0], "missing", None, None, "", "", ""))
            continue
        name, state, threads, code, first, last = fields
        exit_code = int(code) if code else None
        if state == "ended":
            state = (
                "stopped"
                if exit_code is None
                else ("finished" if exit_code == 0 else "failed")
            )
        header = re.search(r"started (\S+) commit (\S+)", first)
        statuses.append(
            JobStatus(
                name=name,
                state=state,
                exit_code=exit_code,
                threads=int(threads) if threads.isdigit() else None,
                started=header[1] if header else "",
                commit=header[2] if header else "",
                last_line=last,
            )
        )
    return statuses


def _beast() -> machines.Machine:
    return machines.machines([MACHINE])[0]


def _wsl(script: str, timeout_s: float = 60) -> str:
    """Run a bash script as ``sim`` in PH-BEAST's WSL and return its output.

    The script travels base64-encoded, so no quoting has to survive cmd and wsl.exe.

    Raises:
        BeastError: SSH failed, or the script exited non-zero (with its own message).
    """
    encoded = base64.b64encode(script.encode()).decode()
    result = machines.run(
        _beast(),
        f'wsl.exe -d {_DISTRO} --exec bash -c "echo {encoded} | base64 -d | bash"',
        timeout_s=timeout_s,
    )
    if result.returncode != 0:
        raise BeastError(_reason(result))
    return result.stdout


def _copy(source: str | Path, target: str | Path, upload: bool) -> None:
    """Copy one file to (``upload``) or from PH-BEAST: by scp, or directly on PH-BEAST itself."""
    beast = _beast()
    remote = target if upload else source
    if beast.address == this_pc_address():
        shutil.copyfile(source, target)
        return
    remote = f"{beast.user}@{beast.address}:{remote}"
    args = ["scp", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
    args += [str(source), remote] if upload else [remote, str(target)]
    result = subprocess.run(
        args, capture_output=True, text=True, errors="replace", check=False
    )
    if result.returncode != 0:
        raise BeastError(f"copying {source}: {_reason(result)}")


def _reason(result: subprocess.CompletedProcess[str]) -> str:
    reason = machines.failure_reason(result)
    if reason == "no key":
        return (
            "PH-BEAST refused this PC's SSH key; "
            "install it once with: uv run pytweezer-machines setup PH-BEAST"
        )
    return reason
