"""Locating a specific Hamamatsu camera among several on one DCAM host."""

import ctypes
import subprocess
import sys
import threading
from typing import Any

import numpy as np
from pylablib.devices.DCAM import dcamapi4_lib
from pylablib.devices.DCAM.DCAM import DCAMCamera, lib, libctl

from pytweezer.drivers.camera_base import LOGGER, Camera, Control, roi_controls
from pytweezer.drivers.temperature_monitor import TemperatureMonitor

PROBE_TIMEOUT_S = 60

# Bare ctypes so the child skips pylablib's import, which pulls in pandas and
# scipy and would add ~6 s to every start. The struct is DCAMAPI_INIT.
_PROBE_SCRIPT = """
import ctypes
ctypes.windll.ole32.CoInitializeEx(None, 0)
class Init(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int32), ("count", ctypes.c_int32),
                ("reserved", ctypes.c_int32), ("optionbytes", ctypes.c_int32),
                ("option", ctypes.c_void_p), ("guid", ctypes.c_void_p)]
lib = ctypes.CDLL("dcamapi.dll")
init = Init(size=ctypes.sizeof(Init))
if lib.dcamapi_init(ctypes.byref(init)) >= 0:
    lib.dcamapi_uninit()
"""


EXPOSURE_MODE = Control(
    "exposure_mode",
    "Exposure mode",
    "Exposure & trigger",
    "choice",
    "internal",
    choices=("internal", "edge", "level"),
)

#: DCAM ``trigger_active`` for each external exposure mode.
#: DCAM attribute of the internal trigger's frame period, in seconds.
FRAME_INTERVAL = "internal_frame_interval"

_TRIGGER_ACTIVE = {"edge": 1, "level": 2}
#: DCAM ``trigger_global_exposure`` value for global reset.
_GLOBAL_RESET = 5


def set_dcam_exposure_mode(camera: DCAMCamera, mode: str) -> None:
    """Put ``camera`` in exposure mode ``"internal"``, ``"edge"`` or ``"level"``.

    In ``"edge"`` each trigger starts an exposure of the set time; in
    ``"level"`` the trigger pulse's width sets it. Both take the trigger
    inverted (active low). A running acquisition is paused while the mode
    changes, since DCAM refuses trigger properties while capturing.

    Raises:
        ValueError: For any other ``mode``.
    """
    if mode != "internal" and mode not in _TRIGGER_ACTIVE:
        raise ValueError(
            f"exposure mode is 'internal', 'edge' or 'level', not {mode!r}"
        )
    with camera.pausing_acquisition():
        if mode == "internal":
            camera.set_trigger_mode("int")
            return
        camera.set_trigger_mode("ext")
        camera.set_attribute_value("trigger_active", _TRIGGER_ACTIVE[mode])
        camera.setup_ext_trigger(invert=True)


def get_dcam_exposure_mode(camera: DCAMCamera) -> str:
    """The mode :func:`set_dcam_exposure_mode` would have set: ``"internal"``
    for the internal trigger, otherwise ``"edge"`` or ``"level"`` by the
    camera's ``trigger_active`` (any other activation reads as ``"edge"``)."""
    if camera.get_trigger_mode() == "int":
        return "internal"
    active = int(camera.get_attribute_value("trigger_active"))
    return {value: mode for mode, value in _TRIGGER_ACTIVE.items()}.get(active, "edge")


def set_dcam_trigger_polarity(camera: DCAMCamera, polarity: str) -> None:
    """Trigger on the ``"rise"`` or ``"fall"`` edge of the external trigger.

    A running acquisition is paused while it changes.

    Raises:
        ValueError: For any other ``polarity``.
    """
    if polarity not in ("rise", "fall"):
        raise ValueError(f"trigger polarity is 'rise' or 'fall', not {polarity!r}")
    with camera.pausing_acquisition():
        camera.setup_ext_trigger(invert=polarity == "fall")


def dcam_trigger_controls(camera: DCAMCamera) -> dict:
    """The camera's ``exposure_mode``, ``trigger_source`` and ``trigger_polarity``, as the
    controls of that name hold them; they are coupled, so they are read together."""
    inverted, _delay = camera.get_ext_trigger_parameters()
    return {
        "exposure_mode": get_dcam_exposure_mode(camera),
        "trigger_source": camera.get_trigger_mode(),
        "trigger_polarity": "fall" if inverted else "rise",
    }


def read_dcam_controls(camera: DCAMCamera) -> dict:
    """Every control the ImagEM and the ORCA share, read from ``camera``."""
    return {
        "exposure": float(camera.get_exposure()),
        **dcam_trigger_controls(camera),
        **roi_controls(camera.get_roi()),
    }


def read_dcam_range_timed(
    camera: DCAMCamera, start: int, stop: int
) -> tuple[np.ndarray, list[float]]:
    """Frames ``start`` to ``stop - 1`` without marking them read, and each one's
    camera timestamp in seconds. Both are empty when no acquisition is set up."""
    images, infos = camera.read_multiple_images(
        (start, stop), peek=True, return_info=True
    )
    if images is None:
        return np.asarray([]), []
    return np.asarray(images), [info.timestamp_us * 1e-6 for info in infos]


def _dcam_session():
    """A DCAM library session on the calling thread.

    With a USB3 camera (the ORCA-Fusion) attached, ``dcamapi_init`` fast-fails
    the process in ``combase.dll`` unless the thread has initialised COM. Any
    apartment will do, and initialising it again is harmless.
    """
    ctypes.windll.ole32.CoInitializeEx(None, 0)
    return libctl.temp_open()


def _normalise_serial(serial: str) -> str:
    return serial.removeprefix("S/N:").strip()


def list_dcam_cameras() -> list[dict[str, str]]:
    """Index, model and serial number of every connected DCAM camera.

    The cameras are queried without being opened, so this works while another
    process holds one of them.
    """
    idstr = dcamapi4_lib.DCAM_IDSTR
    cameras = []
    with _dcam_session():
        for index in range(libctl.cameras):
            model = lib.dcamdev_getstring(index, idstr.DCAM_IDSTR_MODEL)
            serial = lib.dcamdev_getstring(index, idstr.DCAM_IDSTR_CAMERAID)
            cameras.append(
                {
                    "index": index,
                    "model": model.decode().strip(),
                    "serial_number": _normalise_serial(serial.decode()),
                }
            )
    return cameras


def find_dcam_index(serial_number: str | None, model_prefix: str) -> int:
    """DCAM index of the camera with ``serial_number``, or, if that is None, of
    the only connected camera whose model starts with ``model_prefix``.

    DCAM indices depend on enumeration order, so they are never configured
    directly.
    """
    cameras = list_dcam_cameras()
    if serial_number is not None:
        wanted = _normalise_serial(str(serial_number))
        matches = [c for c in cameras if c["serial_number"] == wanted]
        description = f"serial number {wanted}"
    else:
        matches = [c for c in cameras if c["model"].startswith(model_prefix)]
        description = f"model {model_prefix}*"
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one DCAM camera with {description}, found {len(matches)}; "
            f"connected: {cameras}"
        )
    return matches[0]["index"]


def _probe_dcam_library() -> None:
    """Initialise the DCAM library in a throwaway process, raising if that dies.

    A broken DCAM install can kill the calling process outright (a fast-fail in
    ``combase.dll``, exit code ``0xC0000602``), which no ``except`` can catch. In
    a composite device that would take every other sub-device down with it, so
    the library is first exercised in a child that may die instead. A DCAM error
    code is not a failure here: the real open reports it by name.
    """
    probe = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE_SCRIPT],
        capture_output=True,
        text=True,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    if probe.returncode != 0:
        last_line = (probe.stderr.strip().splitlines() or ["no error output"])[-1]
        raise RuntimeError(
            f"DCAM library probe failed (exit code {probe.returncode & 0xFFFFFFFF:#x}): "
            f"{last_line}"
        )


def open_dcam_camera(serial_number: str | None, model_prefix: str) -> DCAMCamera:
    """Open the camera :func:`find_dcam_index` selects.

    A camera held by another process is not enumerated, so indices shift
    whenever the DCAM library is re-initialised; the lookup and the open
    therefore share one library session. The library is first probed in a
    child process (:func:`_probe_dcam_library`) so that a crash in it surfaces as
    a failed device instead of killing this one.
    """
    _probe_dcam_library()
    with _dcam_session():
        camera = DCAMCamera(find_dcam_index(serial_number, model_prefix))
    opened_serial = _normalise_serial(camera.get_device_info().serial_number)
    if serial_number is not None and opened_serial != _normalise_serial(
        str(serial_number)
    ):
        camera.close()
        raise RuntimeError(
            f"Opened DCAM camera {opened_serial}, expected {serial_number}"
        )
    return camera


class HamamatsuCamera(Camera):
    """Shared base of the Hamamatsu cameras driven through pylablib's DCAM backend.

    A subclass sets :attr:`model_prefix`, :attr:`image_prefix`, :attr:`default_timeout`
    and :attr:`CONTROLS`, adds its own controls, and extends
    :meth:`_read_control_values` with their values.

    Args:
        serial_number: DCAM serial number of the camera to open. If None, the only
            connected camera whose model starts with :attr:`model_prefix` is opened.
        external_exposure: Start in :meth:`set_external_exposure_mode`; otherwise
            the camera keeps DCAM's own trigger mode (internal after power-up).
        global_reset: Put a rolling-shutter sensor (the ORCA-Fusion) in global
            reset: every row starts exposing together on the trigger, but rows still
            end in turn as they are read out, so the light must be off by then for
            an even exposure. A camera without the setting fails to start with it.
        object_pixel_m: Metres per unbinned sensor pixel at the atoms.
        temperature_measurement: Database measurement the sensor temperature is
            written to every ``temperature_interval_s``; None to not monitor it.
        max_temperature_c: Sensor temperature above which the monitor warns.
        timeout: Seconds to wait for frames; :attr:`default_timeout` if None.
        readout_speed: DCAM readout speed (1 is slowest); None keeps the camera's own.
    """

    model_prefix: str
    default_timeout: float
    #: Frame rate live mode fires software triggers at, on a camera without
    #: DCAM's internal frame interval (the ORCA-R2).
    _paced_rate: float = 10.0

    def __init__(
        self,
        image_dir: str | None = None,
        timeout: float | None = None,
        stream_name: str | None = None,
        serial_number: str | None = None,
        external_exposure: bool = False,
        global_reset: bool = False,
        object_pixel_m: float | None = None,
        temperature_measurement: str | None = None,
        temperature_interval_s: float = 30.0,
        max_temperature_c: float | None = None,
        readout_speed: int | None = None,
    ):
        self.serial_number = serial_number
        self.readout_speed = readout_speed
        super().__init__(
            image_dir=image_dir,
            timeout=self.default_timeout if timeout is None else timeout,
            stream_name=stream_name,
            object_pixel_m=object_pixel_m,
        )
        if external_exposure:
            self.set_external_exposure_mode()
        if global_reset:
            with self._lock, self._backend.pausing_acquisition():
                self._backend.set_attribute_value(
                    "trigger_global_exposure", _GLOBAL_RESET
                )
        self.read_controls()
        if temperature_measurement is not None:
            self._temperature_monitor = TemperatureMonitor(
                self.get_temperature,
                temperature_measurement,
                temperature_interval_s,
                max_temperature_c,
            )

    # ------------------------------------------------------------------ #
    # Camera hooks
    # ------------------------------------------------------------------ #

    def _connect(self) -> None:
        try:
            camera = open_dcam_camera(self.serial_number, self.model_prefix)
        except Exception as exc:
            self._backend = None
            raise RuntimeError(f"Could not connect to {type(self).__name__}") from exc
        self._backend = camera
        self._apply_readout_speed()

    def _apply_readout_speed(self) -> None:
        """Set :attr:`readout_speed`, if given, and keep the speed the camera reports.
        DCAM refuses a new readout speed (DCAMERR_NOTSTABLE) while a frame buffer is
        allocated."""
        if self.readout_speed is not None:
            self._backend.set_attribute_value("readout_speed", self.readout_speed)
        self._keep_readout_speed()

    def _keep_readout_speed(self) -> None:
        speed = self._backend.get_attribute_value(
            "readout_speed", error_on_missing=False
        )
        self._keep(readout_speed=None if speed is None else int(speed))

    def get_readout_speed(self) -> int | None:
        """The DCAM readout speed the camera reads out at; None if it has none."""
        return self._kept.get("readout_speed")

    def _frame_header(self) -> dict:
        speed = self.get_readout_speed()
        return {} if speed is None else {"readout_speed": speed}

    def _disconnect(self) -> None:
        if self._temperature_monitor is not None:
            self._temperature_monitor.stop()
        if self._backend is not None:
            self._backend.close()

    def _read_attribute(self, name: str, **kwargs: Any) -> Any:
        """A DCAM attribute's value, any failure naming the camera and the attribute."""
        try:
            return self._backend.get_attribute_value(name, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"{type(self).__name__} could not read DCAM attribute {name!r}"
            ) from exc

    def _read_control_values(self) -> dict:
        values = read_dcam_controls(self._backend)
        self.roi_origin = (values["roi_x0"], values["roi_y0"])
        self.binning = values["binning"]
        if self._hardware_interval():
            values["frame_rate"] = 1.0 / float(self._read_attribute(FRAME_INTERVAL))
        else:
            values["frame_rate"] = self._paced_rate
        return values

    def set_roi(self, x0: int, width: int, y0: int, height: int):
        with self._lock:
            *_, hbin, vbin = self._backend.get_roi()
            roi = self._backend.set_roi(x0, x0 + width, y0, y0 + height, hbin, vbin)
            return self._keep_roi(roi)

    def set_binning(self, binning: int):
        # Through set_roi: DCAM rejects a bare BINNING write while the frame
        # buffer is attached (DCAMERR_NOTSTABLE), and pylablib's set_roi frees it.
        self._rebin_keeping_roi(binning)

    def _control_limits(self) -> dict[str, dict[str, Any] | None]:
        limits: dict[str, dict[str, Any] | None] = {}
        # pylablib probes the BINNING property for these when it opens the camera,
        # and set_roi rounds any other bin factor down to one of them.
        valid = getattr(self._backend, "_valid_binnings", None)
        if valid:
            limits["binning"] = {"choices": [int(b) for b in valid]}
        interval = self._backend.get_attribute(FRAME_INTERVAL, error_on_missing=False)
        if interval is None or not interval.writable or interval.min <= 0:
            limits["frame_rate"] = {"minimum": 0.01, "maximum": 1000.0}
        else:
            limits["frame_rate"] = {
                "minimum": 1.0 / float(interval.max),
                "maximum": 1.0 / float(interval.min),
            }
        return limits

    def _hardware_interval(self) -> bool:
        interval = self._backend.get_attribute(FRAME_INTERVAL, error_on_missing=False)
        return interval is not None and interval.writable and interval.min > 0

    def set_frame_rate(self, rate: float):
        """Set the frame rate: DCAM's internal frame interval where the camera has
        one, otherwise the rate live mode sends software triggers at (with the
        trigger source on ``"software"``)."""
        if not self._hardware_interval():
            self._paced_rate = float(rate)
            self._keep(frame_rate=self._paced_rate)
            return
        with self._lock, self._backend.pausing_acquisition(clear=True):
            self._backend.set_attribute_value(FRAME_INTERVAL, 1.0 / float(rate))
            interval = self._read_attribute(FRAME_INTERVAL)
            self._keep(frame_rate=1.0 / float(interval))

    def set_trigger_source(self, source: str):
        with self._lock:
            self._backend.set_trigger_mode(source)
            self._keep(**dcam_trigger_controls(self._backend))

    def set_trigger_polarity(self, polarity: str):
        with self._lock:
            set_dcam_trigger_polarity(self._backend, polarity)
            self._keep(**dcam_trigger_controls(self._backend))

    def set_exposure_time(self, exposure: float):
        with self._lock:
            self._keep(exposure=float(self._backend.set_exposure(exposure)))

    def set_exposure_mode(self, mode: str):
        """``"internal"``, ``"edge"`` (a trigger starts an exposure of the set
        time) or ``"level"`` (the trigger pulse's width sets it)."""
        with self._lock:
            set_dcam_exposure_mode(self._backend, mode)
            self._keep(**dcam_trigger_controls(self._backend))

    def set_external_exposure_mode(self):
        self.set_exposure_mode("level")

    def setup_acquisition(self, nframes: int, mode: str = "sequence"):
        self._backend.setup_acquisition(mode, int(nframes))

    def start_acquisition(self):
        self._backend.start_acquisition()

    def stop_acquisition(self):
        self._backend.stop_acquisition()

    def _read_frames(self, nframes: int, start_frame: int):
        self._backend.wait_for_frame(nframes=int(nframes), timeout=self.timeout)
        images, _infos = self._backend.read_multiple_images(
            (int(start_frame), int(start_frame) + int(nframes)), return_info=True
        )
        return images

    def _read_range_timed(self, start: int, stop: int):
        return read_dcam_range_timed(self._backend, start, stop)

    def get_temperature(self) -> float:
        """Sensor temperature in °C."""
        with self._lock:
            return float(self._read_attribute("sensor_temperature"))

    def start_live(self, buffer_frames: int = 1000, poll_s: float = 0.05) -> None:
        was_live = self.is_live()
        super().start_live(buffer_frames, poll_s)
        if not was_live and not self._hardware_interval():
            threading.Thread(
                target=self._pace_software_triggers,
                name=f"{type(self).__name__}-pacer",
                daemon=True,
            ).start()

    def _pace_software_triggers(self) -> None:
        stop = self._live_stop
        while not stop.wait(1.0 / self._paced_rate):
            if self._kept.get("trigger_source") != "software":
                continue
            try:
                self._backend.send_software_trigger()
            except Exception:
                LOGGER.warning(
                    "%s: software trigger failed", type(self).__name__, exc_info=True
                )

    def trigger(self):
        """Send a software trigger to the camera."""
        self._backend.send_software_trigger()
