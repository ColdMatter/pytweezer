"""The Results Analysis server: computes the Results tab's analyses for GUIs on other PCs.

Serves :data:`~pytweezer.analyses.default.analyser.RPC_TARGET` over sipyco RPC
on CONFIG ``Servers["Results Analysis"]["port"]``. Each request runs
:func:`~pytweezer.analyses.default.service.analyse_file` against this PC's data
root, so a GUI receives only the result, never the frames or images behind it.

Requests run in a pool of worker processes, never in this one, and the pool is
replaced whenever a ``.py`` file of the package outside ``GUI/`` changes, so an
edit to an analysis applies from the next request on without restarting the
server, as the Experiment Manager's fresh worker per task does for
experiments. Requests already running finish on the old code.
"""

import argparse
import asyncio
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

from sipyco.pc_rpc import simple_server_loop

import pytweezer
from pytweezer.analyses.default.analyser import RPC_TARGET, SERVER_NAME
from pytweezer.analyses.default.service import analyse_file
from pytweezer.configuration.config import get_config
from pytweezer.experiment.storage import data_root
from pytweezer.logging_utils import get_logger

logger = get_logger(SERVER_NAME)

PACKAGE_DIR = Path(pytweezer.__file__).parent


def code_fingerprint(package_dir: Path = PACKAGE_DIR) -> tuple:
    """``(path, mtime, size)`` of every module an analysis could import; the GUI's are left out."""
    gui = package_dir / "GUI"
    return tuple(
        sorted(
            (path.relative_to(package_dir).as_posix(), stat.st_mtime_ns, stat.st_size)
            for path in package_dir.rglob("*.py")
            if gui not in path.parents
            for stat in (path.stat(),)
        )
    )


class AnalysisTarget:
    """RPC target answering ``analyse`` from a worker pool on the current code.

    Args:
        root: The data root the files are read from.
        workers: Worker processes, so one slow analysis does not hold up the rest.
    """

    def __init__(self, root: Path, workers: int = 2):
        self.root = str(root)
        self.workers = workers
        self._fingerprint = None
        self._pool: ProcessPoolExecutor | None = None

    def _pool_for(self, fingerprint: tuple) -> ProcessPoolExecutor:
        if self._pool is None or fingerprint != self._fingerprint:
            if self._pool is not None:
                logger.info("Analysis code changed; starting fresh workers")
                self._pool.shutdown(wait=False)
            self._pool = ProcessPoolExecutor(
                self.workers, mp_context=multiprocessing.get_context("spawn")
            )
            self._fingerprint = fingerprint
        return self._pool

    async def analyse(
        self, name: str, path: str, rid: int, settings_wire: Any
    ) -> dict[str, Any]:
        """:func:`~pytweezer.analyses.default.service.analyse_file`'s reply for this data root."""
        fingerprint = await asyncio.to_thread(code_fingerprint)
        pool = self._pool_for(fingerprint)
        try:
            future = pool.submit(
                analyse_file, self.root, name, path, rid, settings_wire
            )
            return await asyncio.wrap_future(future)
        except BrokenProcessPool:
            logger.exception("An analysis worker died analysing %s with %s", path, name)
            self._pool = None
            return {"error": "failed", "message": "the analysis worker crashed"}

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Results Analysis server")
    parser.add_argument(
        "name",
        nargs="?",
        default=SERVER_NAME,
        help='CONFIG["Servers"] key, optionally prefixed with "Servers/"',
    )
    args, _unknown = parser.parse_known_args()
    conf = get_config()["Servers"][args.name.removeprefix("Servers/")]
    target = AnalysisTarget(data_root())
    logger.info(
        "Results Analysis serving %s on %s:%s", target.root, conf["host"], conf["port"]
    )
    try:
        simple_server_loop(
            {RPC_TARGET: target}, conf["host"], conf["port"], allow_parallel=True
        )
    finally:
        target.close()


if __name__ == "__main__":
    main()
