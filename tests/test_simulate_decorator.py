"""The generic simulated-device mechanism (pytweezer/servers/simulated_device.py)
and the simulated backends built with it."""

from functools import wraps

import pytest

from pytweezer.drivers.imagemX2 import ImagEMX2Camera, SimulatedImagEMX2Camera
from pytweezer.drivers.ni_cards import NICards, SimulatedNICards
from pytweezer.drivers.orca_fusion import ORCAFusionCamera, SimulatedORCAFusionCamera
from pytweezer.drivers.orca_r2 import ORCAR2Camera, SimulatedORCAR2Camera
from pytweezer.drivers.sequencer import Sequencer, SimulatedSequencer
from pytweezer.drivers.slm import SLM, SimulatedSLM
from pytweezer.drivers.spectrum_dds import (
    SimulatedSpectrumDDSDevice,
    SpectrumDDSDevice,
)
from pytweezer.drivers.wavemeter_lock import SimulatedWavemeterLock, WavemeterLock
from pytweezer.servers.simulated_device import public_methods, simulate


def _guard(func):
    """A functools.wraps decorator, as a driver may put on its methods."""

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        return func(self, *args, **kwargs)

    return wrapper


class RealBase:
    def base_method(self):
        raise RuntimeError("real base hardware call")


class Real(RealBase):
    def __init__(self):
        raise RuntimeError("real __init__ must never be called")

    def acquire(self):
        raise RuntimeError("real hardware call")

    @_guard
    def guarded(self, x):
        raise RuntimeError("real hardware call")

    def get_config(self):
        raise RuntimeError("real hardware call")

    def _private(self):
        raise RuntimeError("real private call")

    @staticmethod
    def a_staticmethod():
        raise RuntimeError("real static call")


def test_simulate_stubs_missing_public_methods_and_keeps_hand_written_ones():
    @simulate(Real)
    class Sim:
        def __init__(self):
            pass

        def acquire(self):
            return "hand-written"

    sim = Sim()
    assert sim.acquire() == "hand-written"
    assert sim.get_config() is None
    assert sim.base_method() is None
    assert sim.guarded(42, keyword="ok") is None
    assert not hasattr(Sim, "_private")
    assert Sim._simulates is Real


def test_simulate_defaults_and_exclude():
    @simulate(Real, exclude={"acquire"}, defaults={"get_config": dict, "guarded": 7})
    class Sim:
        def __init__(self):
            pass

    sim = Sim()
    assert not hasattr(Sim, "acquire")
    assert sim.guarded() == 7
    first = sim.get_config()
    first["mutated"] = True
    # A callable default must give a fresh mutable per call.
    assert sim.get_config() == {}


@pytest.mark.parametrize(
    "real, simulated",
    [
        (ImagEMX2Camera, SimulatedImagEMX2Camera),
        (ORCAR2Camera, SimulatedORCAR2Camera),
        (ORCAFusionCamera, SimulatedORCAFusionCamera),
        (SLM, SimulatedSLM),
        (NICards, SimulatedNICards),
        (Sequencer, SimulatedSequencer),
        (SpectrumDDSDevice, SimulatedSpectrumDDSDevice),
        (WavemeterLock, SimulatedWavemeterLock),
    ],
)
def test_simulated_backend_covers_real_interface(real, simulated):
    assert not set(public_methods(real)) - set(dir(simulated))
