import time
import warnings
from datetime import date

import numpy as np
import pytest

from pytweezer.notebook import PycafCamera, zips
from tests.test_notebook_zips import fake_motmaster_zip, read_zip_like_analysis3

MONTHS = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


class FakeCamera:
    """Gains ``frames_per_iteration`` frames per MOTMaster iteration when triggered.

    With ``lag_polls``, the last frame of a shot only shows up after that many more
    ``frames_acquired()`` calls, as a frame still in transit would.
    """

    def __init__(self, frames_per_iteration, lag_polls=0, shape=(4, 5)):
        self.frames_per_iteration = frames_per_iteration
        self.lag_polls = lag_polls
        self.shape = shape
        self.count = 0
        self.late = 0
        self.polls_until_late = 0
        self.live_buffer = None
        self.live_starts = 0
        self.value = lambda index: index
        self.shot_tags = []

    def start_live(self, buffer_frames=1000):
        self.live_buffer = buffer_frames
        self.live_starts += 1

    def start_shot(self, header):
        mark = self.frames_acquired()
        self.shot_tags.append((mark, dict(header)))
        return mark

    def end_shots(self):
        self.shot_tags.append((self.frames_acquired(), None))

    def close_rpc(self):
        self.closed = True

    def trigger(self, iterations):
        n = self.frames_per_iteration * iterations
        if self.lag_polls and n:
            self.count += n - 1
            self.late, self.polls_until_late = 1, self.lag_polls
        else:
            self.count += n

    def frames_acquired(self):
        if self.late:
            if self.polls_until_late == 0:
                self.count += self.late
                self.late = 0
            else:
                self.polls_until_late -= 1
        return self.count

    def read_frames_from(self, start):
        if start >= self.count:
            return np.empty((0, 0, 0), dtype=np.uint16)
        return np.stack(
            [
                np.full(self.shape, self.value(index), dtype=np.uint16)
                for index in range(start, self.count)
            ]
        )

    def settings(self):
        return {"fake": True}


class FakeHamCam(FakeCamera):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def stop_live(self):
        self.calls.append("stop_live")

    def set_external_exposure_mode(self):
        self.calls.append("external")

    def start_live(self, buffer_frames=1000):
        self.calls.append("start_live")
        super().start_live(buffer_frames)

    def saturated_frames_since(self, start):
        values = ((index, self.value(index)) for index in range(start, self.count))
        return [(index, value) for index, value in values if value >= 65535]


class FakeMotMasterController:
    def __init__(self):
        self.stopping = False
        self.stops = 0

    def Stop(self):
        self.stopping = True
        self.stops += 1


class FakeExperiment:
    """pycaf.Experiment's scan loop: one ``self._go`` per value, errors printed.

    Each Go fires ``iterations`` shots, ``shot_s`` apart, and like MOTMaster
    fires no more once ``motmaster.Stop()`` is called.
    """

    def __init__(self, root, cameras, save=True):
        self.root = root
        self.cameras = cameras
        self.save = save
        self.frames_per_run = None  # list overriding the camera's count per run
        self.gos = 0
        self.shots = 0
        self.iterations = 1
        self.shot_s = 0.0
        self.motmaster = FakeMotMasterController()

    def __setattr__(self, name, value):
        self.__dict__[name] = value

    def _go(self, dictionary=None):
        n = self.frames_per_run[self.gos] if self.frames_per_run else None
        self.gos += 1
        self.motmaster.stopping = False
        for _ in range(self.iterations):
            if self.motmaster.stopping:
                break
            self.shots += 1
            for camera in self.cameras:
                if n is None:
                    camera.trigger(1)
                else:
                    camera.count += n
            time.sleep(self.shot_s)
        if self.save:
            today = date.today()
            folder = zips.day_folder(self.root, today)
            number = len(zips.snapshot([folder], "CaF"))
            tag = f"CaF{today.day:02d}{MONTHS[today.month - 1]}{today:%y}50"
            fake_motmaster_zip(folder, f"{tag}_{number:03d}")

    def scan_motmaster_parameter(self, script, parameter, values):
        try:
            for value in values:
                self._go({parameter: value})
        except Exception as e:
            print(f"Error: {e} encountered")
        return []

    def motmaster_single_run(self, script):
        self._go({})


@pytest.fixture
def parts(tmp_path):
    def make(frames=3, save=True, **kwargs):
        camera = FakeHamCam(frames, **kwargs)
        expt = FakeExperiment(tmp_path, [camera], save=save)
        hamcam = PycafCamera(
            expt,
            camera,
            element="CaF",
            data_root=tmp_path,
            frame_settle_s=0.03,
            frame_poll_s=0.005,
        )
        return hamcam, expt, camera

    return make


def test_setup_puts_camera_in_external_exposure_then_live(parts):
    _, _, camera = parts()
    assert camera.calls == ["stop_live", "external", "start_live"]


def test_scan_frames_are_split_per_run_and_saved_beside_each_zip(parts):
    hamcam, expt, camera = parts(frames=3)
    camera.value = lambda index: index
    expt.scan_motmaster_parameter("s", "tBlueMOTField", [1, 2, 3, 4])

    images = hamcam.store_images()

    assert [stack.shape for stack in images] == [(3, 4, 5)] * 4
    assert [stack[:, 0, 0].tolist() for stack in images] == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7, 8],
        [9, 10, 11],
    ]
    assert hamcam.last_zips == [0, 1, 2, 3]
    assert [path.name[:2] for path in hamcam.last_zip_paths] == ["Rb"] * 4
    for stack, path in zip(images, hamcam.last_zip_paths):
        from_zip, params = read_zip_like_analysis3(path)
        assert np.array_equal(from_zip, stack)
        assert params == {"dummy": 0.0}
    # Each Rb zip has the same run number as the CaF zip it sits beside.
    assert [p.name.split("_")[-1] for p in hamcam.last_zip_paths] == [
        "000.zip",
        "001.zip",
        "002.zip",
        "003.zip",
    ]


def test_each_runs_live_frames_are_tagged_as_that_run_from_its_first_frame(parts):
    _, expt, camera = parts(frames=3)
    expt.scan_motmaster_parameter("s", "p", [1, 2])

    (first, run_1), (end_1, none_1), (second, run_2), (end_2, none_2) = camera.shot_tags
    assert (first, end_1, second, end_2) == (0, 3, 3, 6)
    assert none_1 is none_2 is None
    assert run_1["pycaf_run"] != run_2["pycaf_run"]


def test_store_takes_only_runs_since_the_last_store(parts):
    hamcam, expt, camera = parts(frames=2)
    expt.scan_motmaster_parameter("s", "p", [1, 2])
    hamcam.store_images()
    camera.count += 5  # stray frames between scans are not any run's
    expt.motmaster_single_run("s")

    images = hamcam.store_images()

    assert len(images) == 1
    assert images[0][:, 0, 0].tolist() == [9, 10]
    assert hamcam.last_zips == [2]
    assert hamcam.last_zip_paths[0].name.endswith("_002.zip")


def test_uneven_frame_counts_stay_with_their_run_and_warn(parts):
    hamcam, expt, _ = parts()
    expt.frames_per_run = [3, 2, 3]
    expt.scan_motmaster_parameter("s", "p", [1, 2, 3])

    with pytest.warns(UserWarning, match=r"different frame counts \[2, 3\]"):
        images = hamcam.store_images()

    assert [len(stack) for stack in images] == [3, 2, 3]
    assert images[2][:, 0, 0].tolist() == [5, 6, 7]


def test_late_frame_is_waited_for(parts):
    hamcam, expt, _ = parts(frames=3, lag_polls=2)
    expt.scan_motmaster_parameter("s", "p", [1, 2])
    images = hamcam.store_images()
    assert [stack[:, 0, 0].tolist() for stack in images] == [[0, 1, 2], [3, 4, 5]]


def test_unsaved_runs_return_frames_and_warn(parts):
    hamcam, expt, _ = parts(save=False)
    expt.motmaster_single_run("s")
    with pytest.warns(UserWarning, match="no new MOTMaster zip"):
        images = hamcam.store_images()
    assert len(images) == 1
    assert hamcam.last_zips == [None]
    assert hamcam.last_zip_paths == [None]


def test_store_with_no_runs_warns(parts):
    hamcam, _, _ = parts()
    with pytest.warns(UserWarning, match="No MOTMaster runs"):
        assert hamcam.store_images() == []
    assert hamcam.last_zips == hamcam.last_zip_paths == []


def test_rerunning_the_cell_replaces_the_old_watcher(parts, tmp_path):
    first, expt, camera = parts()
    second = PycafCamera(
        expt,
        camera,
        element="CaF",
        data_root=tmp_path,
        frame_settle_s=0.03,
        frame_poll_s=0.005,
    )
    expt.motmaster_single_run("s")
    assert len(second.store_images()) == 1
    with pytest.warns(UserWarning, match="No MOTMaster runs"):
        first.store_images()


def test_close_restores_go(parts):
    hamcam, expt, _ = parts()
    hamcam.close()
    assert "_go" not in expt.__dict__
    expt.motmaster_single_run("s")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert hamcam._runs == []


def test_closing_the_inner_of_two_cameras_keeps_the_outer(parts, tmp_path):
    inner, expt, camera = parts()
    other = FakeHamCam(1)
    expt.cameras.append(other)
    outer = PycafCamera(
        expt,
        other,
        key="Tweezer",
        element="CaF",
        data_root=tmp_path,
        frame_settle_s=0.03,
        frame_poll_s=0.005,
    )
    inner.close()
    expt.motmaster_single_run("s")
    assert inner._runs == []
    assert [len(stack) for stack in outer.store_images()] == [1]


def test_saturated_frame_stops_motmaster_and_the_scan(parts, capsys):
    hamcam, expt, camera = parts(frames=1)
    expt.iterations, expt.shot_s = 50, 0.01
    camera.value = lambda index: 65535 if index == 2 else index

    expt.scan_motmaster_parameter("s", "p", [1, 2, 3])

    assert expt.motmaster.stops == 1
    assert expt.gos == 1  # the rest of the scan did not run
    assert 3 <= expt.shots < 50
    assert "Rb camera saturated" in capsys.readouterr().out
    # The run's frames are kept, saturated one included, to see what happened.
    (stack,) = hamcam.store_images()
    assert stack[2].max() == 65535


def test_saturation_in_a_runs_last_shot_still_ends_the_scan(parts, capsys):
    hamcam, expt, camera = parts(frames=1)
    expt.iterations = 3  # fired with no gap: over before the watch's first look
    camera.value = lambda index: 65535 if index == 2 else index

    expt.scan_motmaster_parameter("s", "p", [1, 2])

    assert expt.gos == 1
    assert "Rb camera saturated" in capsys.readouterr().out
    assert [len(stack) for stack in hamcam.store_images()] == [3]


def test_saturation_before_the_run_does_not_stop_it(parts):
    hamcam, expt, camera = parts(frames=1)
    camera.value = lambda index: 65535 if index == 0 else index
    camera.count += 1  # a saturated frame from before pycaf's run
    expt.iterations = 3

    expt.scan_motmaster_parameter("s", "p", [1, 2])

    assert expt.motmaster.stops == 0
    assert [len(stack) for stack in hamcam.store_images()] == [3, 3]


def test_camera_server_without_saturation_watch_warns_and_still_collects(tmp_path):
    class OldServerHamCam(FakeHamCam):
        def saturated_frames_since(self, start):
            raise RuntimeError("no such method")

    camera = OldServerHamCam(1)
    expt = FakeExperiment(tmp_path, [camera])
    with pytest.warns(UserWarning, match="not watched for saturation"):
        hamcam = PycafCamera(
            expt, camera, element="CaF", data_root=tmp_path, frame_settle_s=0.03
        )
    expt.motmaster_single_run("s")
    assert [len(stack) for stack in hamcam.store_images()] == [1]


def _caf_keyed(tmp_path, frames=2):
    camera = FakeHamCam(frames)
    expt = FakeExperiment(tmp_path, [camera])
    cam = PycafCamera(
        expt,
        camera,
        key="CaF",
        element="CaF",
        data_root=tmp_path,
        frame_settle_s=0.03,
        frame_poll_s=0.005,
    )
    return cam, expt


def test_key_equal_to_motmaster_element_adds_frames_to_motmasters_zip(tmp_path):
    cam, expt = _caf_keyed(tmp_path)
    expt.scan_motmaster_parameter("s", "p", [1, 2])

    images = cam.store_images()

    assert cam.last_zips == [0, 1]
    assert [path.name[:3] for path in cam.last_zip_paths] == ["CaF"] * 2
    folder = cam.last_zip_paths[0].parent
    assert sorted(p.name[:3] for p in folder.iterdir()) == ["CaF", "CaF"]
    for stack, path in zip(images, cam.last_zip_paths):
        from_zip, params = read_zip_like_analysis3(path)
        assert np.array_equal(from_zip, stack)
        assert params == {"dummy": 0.0}


def test_motmaster_zip_already_holding_frames_is_left_alone(tmp_path):
    cam, expt = _caf_keyed(tmp_path)
    expt.motmaster_single_run("s")
    run_zip = cam._runs[0].zip
    zips.inject_frames(run_zip, "CImage", np.zeros((1, 4, 5)), {})
    before = run_zip.read_bytes()

    with pytest.warns(UserWarning, match="already holds"):
        images = cam.store_images()

    assert len(images) == 1
    assert cam.last_zips == [None]
    assert run_zip.read_bytes() == before


def test_run_started_outside_pycaf_between_scans_is_ignored(parts, tmp_path):
    hamcam, expt, camera = parts(frames=2)
    expt.scan_motmaster_parameter("s", "p", [1])
    # A run from the MOTMaster window: the camera fires and MOTMaster saves a zip,
    # but not through expt._go.
    type(expt)._go(expt, {})
    expt.scan_motmaster_parameter("s", "p", [2])

    images = hamcam.store_images()

    assert [stack[:, 0, 0].tolist() for stack in images] == [[0, 1], [4, 5]]
    assert hamcam.last_zips == [0, 2]
    folder = hamcam.last_zip_paths[0].parent
    assert not any(
        p.name.startswith("Rb") and p.name.endswith("_001.zip")
        for p in folder.iterdir()
    )
