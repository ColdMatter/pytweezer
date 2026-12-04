"""The CaF wavemeter lock's laser set points, over .NET remoting.

``WavemeterLock`` reaches the same ``WavemeterLock.exe`` as the MOTMaster
interface, through the ``"wavemeter_lock"`` entry of its MOTMaster config file,
so pattern experiments can move the lasers without a MOTMaster. Set points are
in THz.
"""

import json
import pathlib
import sys
import time
from typing import Any

from pytweezer.servers.simulated_device import simulate

SIMULATED_LASER_SET_POINTS = {
    "v0": 494.431874,
    "BX": 564.582340,
    "v1": 476.958908,
    "v2": 477.299380,
    "v3": 477.627302,
    "TCool": 494.431874,
}


def laser_set_points(lock: Any, lasers) -> dict[str, float]:
    """``{laser: set point}`` for each of ``lasers``, read from the lock proxy ``lock``."""
    return {laser: float(lock.getSlaveFrequency(laser)) for laser in lasers}


def ramp_set_point(
    lock: Any, laser: str, target: float, step: float = 1e-5, pause_s: float = 0.05
) -> None:
    """Walk ``laser``'s set point to ``target`` in ``step`` THz so the lock follows."""
    start = float(lock.getSlaveFrequency(laser))
    direction = 1.0 if target > start else -1.0
    for i in range(1, int(abs(target - start) // step) + 1):
        lock.setSlaveFrequency(laser, start + direction * i * step)
        time.sleep(pause_s)
    lock.setSlaveFrequency(laser, float(target))


def _wavemeter_lock_controller(config: dict) -> Any:
    import clr  # type: ignore
    from System import Activator  # type: ignore

    for path in [*config["dll_paths"].values(), config["wavemeter_lock"]["exe_path"]]:
        parent = str(pathlib.Path(path).parent)
        if parent not in sys.path:
            sys.path.append(parent)
        clr.AddReference(path)
    import WavemeterLock  # type: ignore

    return Activator.GetObject(
        WavemeterLock.Controller, config["wavemeter_lock"]["remote_path"]
    )


class WavemeterLock:
    """The set points of the lasers a wavemeter lock holds.

    Args:
        config_file: MOTMaster config file in the package ``configuration/``
            dir, whose ``"wavemeter_lock"`` entry names the lock and whose
            ``"lasers"`` lists the lasers.
    """

    def __init__(self, config_file: str) -> None:
        # Not at the top: motmaster imports this module.
        from pytweezer.drivers.motmaster import CONFIG_DIR

        with open(CONFIG_DIR / config_file) as f:
            config = json.load(f)
        self.lasers = list(config["lasers"])
        self._lock = _wavemeter_lock_controller(config)

    def laser_set_points_wml(self) -> dict[str, float]:
        """``{laser: set point}`` for every laser."""
        return laser_set_points(self._lock, self.lasers)

    def set_laser_set_point_wml(self, laser: str, value: float) -> None:
        self._lock.setSlaveFrequency(laser, float(value))

    def ramp_laser_set_point_wml(
        self, laser: str, target: float, step: float = 1e-5, pause_s: float = 0.05
    ) -> None:
        """Walk ``laser``'s set point to ``target`` in ``step`` THz so the lock follows."""
        ramp_set_point(self._lock, laser, target, step, pause_s)


@simulate(WavemeterLock)
class SimulatedWavemeterLock:
    """A lock that takes every set point at once."""

    def __init__(self, *args, **kwargs):
        self.set_points = dict(SIMULATED_LASER_SET_POINTS)

    def laser_set_points_wml(self) -> dict[str, float]:
        return dict(self.set_points)

    def set_laser_set_point_wml(self, laser: str, value: float) -> None:
        self.set_points[laser] = float(value)

    def ramp_laser_set_point_wml(
        self, laser: str, target: float, step: float = 1e-5, pause_s: float = 0.05
    ) -> None:
        self.set_points[laser] = float(target)
