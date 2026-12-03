import numpy as np
import pytest

from pytweezer.drivers.motmaster import SIMULATED_SCRIPT_PARAMETERS
from pytweezer.experiment import motmaster as motmaster_experiment
from pytweezer.experiment import optimisers, run_local
from pytweezer.experiments import slm_tweezer_array
from pytweezer.experiments.merge_caf_tweezer import IMAGING_PARAMETERS
from pytweezer.optimisers.optimise_caf_tweezer_imaging import (
    OptimiseCaFTweezerImaging,
)
from tests.helpers import motmaster_record
from tests.test_slm_tweezer_array import SAVED as SLM_SAVED
from tests.test_slm_tweezer_array import RecordingRig
from tests.test_tweezer_array import RecordingCamera

SCRIPT = "MERGE.CaFTweezerHamCamBackground"
#: A 1x2 array 8 µm apart at 2 px/µm, unrotated, blaze spot at sensor (60, 60):
#: its traps land at (y, x) = (60, 60) and (60, 44) in a frame read from (0, 0).
SITES = [(60, 60), (60, 44)]
ARRAY = {"rows": 1, "columns": 2, "spacing": 8e-6, "iterations": 2}
SITE_LIGHT = 500.0
SAVED = SLM_SAVED | {
    "caf_hamcam_centre_x": 60.0,
    "caf_hamcam_centre_y": 60.0,
    "caf_hamcam_px_per_m": 2.0e6,
    "caf_hamcam_angle": 0.0,
    "tLambdaImaging1Amp": 0.24,
    "tLambdaImaging2Amp": 0.1,
    "tLambdaImagingGlobalOffset": -3.2,
    "tLambdaImagingRelativeOffset": 0.0,
}


class FakeSequencer:
    def __init__(self):
        self.goes = []

    def close_rpc(self):
        pass

    def set_linked(self, value): ...
    def set_motmaster_experiment(self, script): ...
    def set_run_until_stopped(self, value): ...
    def set_iterations(self, value): ...
    def set_save_toggle(self, value): ...
    def set_trigger_mode(self, value): ...

    def get_params(self):
        return dict(SIMULATED_SCRIPT_PARAMETERS[SCRIPT])

    def start_motmaster_experiment_recorded(self, parameters):
        self.goes.append(parameters)
        return motmaster_record(parameters)


class FakeHamCam(RecordingCamera):
    """Loads both sites in every other shot; three frames per shot on a flat offset."""

    def __init__(self):
        super().__init__()
        self.shots = 0

    def set_roi(self, x0, width, y0, height):
        return (0, 0)

    def frame_geometry(self):
        return 1, (0, 0)

    def start_shot(self, header):
        return 0

    def wait_frames(self, mark, n):
        background = np.full((128, 128), 100.0)
        imaging = background.copy()
        if self.shots % 2 == 0:
            for y, x in SITES:
                imaging[y, x] += SITE_LIGHT
        self.shots += 1
        return np.stack([background + 7.0, imaging, background])


class FakeCaFMOTCam(RecordingCamera):
    def start_shot(self, header):
        return 0

    def wait_frames(self, mark, n):
        return np.ones((n, 4, 4))


@pytest.fixture
def caf(monkeypatch):
    sequencer = FakeSequencer()
    devices = {
        "CaF MotMaster": sequencer,
        "Rb HamCam": FakeHamCam(),
        "CaFMOT Cam": FakeCaFMOTCam(),
        "Rb Rearrangement Rig": RecordingRig(),
    }
    monkeypatch.setattr(
        "pytweezer.experiment.experiment._get_device",
        lambda name, timeout: devices[name],
    )
    saved = dict(SAVED)
    for module in (slm_tweezer_array, motmaster_experiment, optimisers):
        monkeypatch.setattr(module, "get_saved_parameters", lambda: saved)
    monkeypatch.setattr(
        "pytweezer.experiment.client.get_saved_parameters", lambda: saved
    )
    for client in ("ImageClient", "DataClient"):
        monkeypatch.setattr(
            f"pytweezer.servers.clients.{client}.send", lambda *a, **k: None
        )
    return sequencer


def test_the_four_imaging_parameters_are_searched_and_proposed():
    assert OptimiseCaFTweezerImaging.proposes() == list(IMAGING_PARAMETERS)
    arguments = OptimiseCaFTweezerImaging.schema()["arguments"]
    for dimension in OptimiseCaFTweezerImaging.dimensions:
        assert arguments[f"{dimension.setting}_run"]["default"] is True
    assert arguments["shots"]["default"] == 20
    assert arguments["free_fall_duration"]["default"] == 2000


def test_an_evaluation_scores_the_mean_light_summed_over_the_sites(caf):
    m = run_local(OptimiseCaFTweezerImaging, **ARRAY, shots=4, n_calls=2, n_initial=2)
    assert m.status == "completed", m.attrs["error"]
    # Both sites lit in half the shots: 2 x 500 x 1/2 per shot.
    assert m.results["site_signal"] == pytest.approx([SITE_LIGHT] * 2)
    assert m.results["loading_signal"] == pytest.approx([7.0 * 128 * 128] * 2)


def test_every_shot_sends_the_off_time_and_the_searched_light(caf):
    m = run_local(
        OptimiseCaFTweezerImaging,
        **ARRAY,
        shots=3,
        n_calls=2,
        n_initial=2,
        free_fall_duration=1500,
        imaging_amp1_run=False,
    )
    assert m.status == "completed", m.attrs["error"]
    assert len(caf.goes) == 6
    for index, sent in enumerate(caf.goes):
        evaluation = index // 3
        assert sent["tFreeFallDuration"] == 1500
        assert sent["tLambdaImaging1Amp"] == 0.24
        assert sent["tLambdaImagingGlobalOffset"] == pytest.approx(
            m.results["imaging_global_offset"][evaluation]
        )
    assert "proposed.tLambdaImaging1Amp" not in m.constants


def test_a_site_ring_outside_the_frame_fails_after_one_shot(caf):
    m = run_local(
        OptimiseCaFTweezerImaging,
        **ARRAY,
        shots=5,
        n_calls=1,
        n_initial=1,
        site_centre_x=10.0,
    )
    assert m.status == "failed"
    assert "ring" in m.attrs["error"]
    assert len(caf.goes) == 1


def test_the_photometry_radii_are_set_in_the_form(caf):
    # A ring reaching the other site, 16 px away, subtracts some of its light.
    m = run_local(
        OptimiseCaFTweezerImaging,
        **ARRAY,
        shots=2,
        n_calls=1,
        n_initial=1,
        site_ring_inner=14.0,
        site_ring_outer=18.0,
    )
    assert m.status == "completed", m.attrs["error"]
    assert m.results["site_signal"][0] < SITE_LIGHT


def test_the_amplitudes_are_never_searched_past_full_power():
    limits = {d.save_as: d.limits for d in OptimiseCaFTweezerImaging.dimensions}
    assert limits["tLambdaImaging1Amp"] == (0, 0.28)
    assert limits["tLambdaImaging2Amp"] == (0, 0.115)
