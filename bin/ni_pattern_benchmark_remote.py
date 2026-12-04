"""Copy ``bin/ni_pattern_benchmark.py`` to the CaF PC, run it there over SSH and fetch its results.

::

    uv run python -m bin.ni_pattern_benchmark_remote channels
    uv run python -m bin.ni_pattern_benchmark_remote all
    uv run python -m bin.ni_pattern_benchmark_remote all --start

The script goes to ``C:\\Users\\<user>\\ni_pattern_benchmark`` on the PC, outside
the pytweezer checkout, and runs on that checkout's venv. Every run first
lists the channels it would open and refuses while MOTMaster is running; with
``--start`` it asks here before anything is started. Results land in
``--dest`` on this PC. Any other arguments go to the benchmark unchanged.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from pytweezer.machines import machines, run

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE / "ni_pattern_benchmark.py"
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "LogLevel=ERROR"]


def scp(source: str, target: str) -> None:
    result = subprocess.run(
        ["scp", *SSH_OPTIONS, source, target],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"scp {source} -> {target} failed: {result.stderr.strip()}")


def checked(machine, command: str, timeout_s: float = 120) -> str:
    result = run(machine, command, timeout_s=timeout_s)
    output = (result.stdout + result.stderr).strip()
    if result.returncode != 0:
        raise SystemExit(f"Failed on {machine.name}: {command}\n{output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage")
    parser.add_argument("--machine", default="ph-bonesaw")
    parser.add_argument(
        "--start", action="store_true", help="start tasks: drives the outputs"
    )
    parser.add_argument(
        "--dest",
        default=str(HERE.parent / "docs/superpowers/reports/ni-pattern-benchmark"),
    )
    args, passthrough = parser.parse_known_args()

    machine = machines([args.machine])[0]
    remote_dir = rf"C:\Users\{machine.user}\ni_pattern_benchmark"
    remote_script = rf"{remote_dir}\ni_pattern_benchmark.py"
    python = rf"{machine.repo}\.venv\Scripts\python.exe"
    target = f"{machine.user}@{machine.address}"

    checked(machine, f'if not exist "{remote_dir}" mkdir "{remote_dir}"')
    scp(str(BENCHMARK), f"{target}:C:/Users/{machine.user}/ni_pattern_benchmark/")
    print(
        checked(
            machine, f'"{python}" "{remote_script}" channels {" ".join(passthrough)}'
        )
    )
    if args.stage == "channels":
        return

    if (
        "MOTMaster.exe"
        in run(machine, 'tasklist /FI "IMAGENAME eq MOTMaster.exe"').stdout
    ):
        raise SystemExit("MOTMaster is running on the PC; run this when it is closed.")
    benchmark_args = [args.stage, *passthrough]
    if args.start:
        answer = input(f"Start tasks on these channels on {machine.name}? Type 'yes': ")
        if answer.strip() != "yes":
            raise SystemExit("Not confirmed; nothing was run.")
        benchmark_args += ["--start", "--yes"]

    name = f"{machine.name}_{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    remote_out = rf"{remote_dir}\{name}"
    command = (
        f'"{python}" "{remote_script}" {" ".join(benchmark_args)} --out "{remote_out}"'
    )
    result = run(machine, command, timeout_s=1800)
    print((result.stdout + result.stderr).strip())
    if result.returncode != 0:
        sys.exit(result.returncode)

    Path(args.dest).mkdir(parents=True, exist_ok=True)
    scp(f"{target}:C:/Users/{machine.user}/ni_pattern_benchmark/{name}", args.dest)
    print(f"\nFetched {Path(args.dest) / name}")


if __name__ == "__main__":
    main()
