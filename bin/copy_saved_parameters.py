"""Copy saved parameters to the Python names the pattern experiments use.

``uv run python -m bin.copy_saved_parameters`` lists what would be copied,
with the value each copy would overwrite where its key exists already; with
``--apply`` it writes the copies. The old keys are left as they are, for
the experiments that still run MOTMaster. With ``--caf`` it imports CaF
MOTMaster's ``globalParameters.json`` instead, which is not changed.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pytweezer.experiment.client import ExperimentManagerClient, set_saved_parameters

#: The Rb tweezer sequence's saved parameters, by MOTMaster name and their new name.
#: A MOTMaster name's leading ``t`` marks the tweezer chamber: keys Rb experiments
#: use take ``rb_`` in its place, and CaF or linked experiments' take ``t_``.
RB_SAVED_PARAMETERS = {
    "tMOTLoadRepVCO": "rb_mot_load_rep_vco",
    "tMOTLoadCoolVCO": "rb_mot_load_cool_vco",
    "tMOTLoadRepVVA": "rb_mot_load_rep_vva",
    "tMOTLoadCoolVVA": "rb_mot_load_cool_vva",
    "tMolCoolVCO1": "rb_molasses_cool_vco_1",
    "tMolRepVCO1": "rb_molasses_rep_vco_1",
    "tMolCoolVVA1": "rb_molasses_cool_vva_1",
    "tMolRepVVA1": "rb_molasses_rep_vva_1",
    "tMolCoolVCO2": "rb_molasses_cool_vco_2",
    "tMolRepVCO2": "rb_molasses_rep_vco_2",
    "tMolCoolVVA2": "rb_molasses_cool_vva_2",
    "tMolRepVVA2": "rb_molasses_rep_vva_2",
    "tMOTShimXccValue": "rb_mot_shim_x",
    "tMOTShimYccValue": "rb_mot_shim_y",
    "tMOTShimZccValue": "rb_mot_shim_z",
    "tMolassesShimXccValue": "rb_molasses_shim_x",
    "tMolassesShimYccValue": "rb_molasses_shim_y",
    "tMolassesShimZccValue": "rb_molasses_shim_z",
    "tImgCoolVCO": "rb_image_cool_vco",
    "tImgCoolVVA": "rb_image_cool_vva",
}

#: CaF MOTMaster's global parameters, by name in ``globalParameters.json`` and their key.
CAF_GLOBAL_PARAMETERS = {
    "BMTriggerDuration": "bm_trigger_duration",
    "BXAOM1att": "bx_aom_1_att",
    "BXAOM2att": "bx_aom_2_att",
    "BXAOMAttenuation": "bx_aom_attenuation",
    "BlueMOTDuration": "blue_mot_duration",
    "BlueMOTField": "blue_mot_field",
    "BlueMOTRampDuration": "blue_mot_ramp_duration",
    "CameraTriggerTransverseTime": "camera_trigger_transverse_time",
    "CompressRampDownDuration": "compress_ramp_down_duration",
    "CompressRampDownHoldDuration": "compress_ramp_down_hold_duration",
    "CompressRampDownStartTime": "compress_ramp_down_start_time",
    "Delay": "delay",
    "FlashPulseDuration": "flash_pulse_duration",
    "FlashToQ": "flash_to_q",
    "FreeExpTime": "free_exp_time",
    "FreqCVB1": "freq_cvb_1",
    "FreqCVB2": "freq_cvb_2",
    "FreqCVB3": "freq_cvb_3",
    "FreqCVB4": "freq_cvb_4",
    "HandoverDur": "handover_duration",
    "HeliumShutterDuration": "helium_shutter_duration",
    "HeliumShutterToQ": "helium_shutter_to_q",
    "Lambda1Amp": "lambda_1_amp",
    "Lambda2Amp": "lambda_2_amp",
    "LambdaCooling2Duration": "lambda_cooling_2_duration",
    "LambdaCoolingDuration": "lambda_cooling_duration",
    "LambdaF1minus": "lambda_f1_minus",
    "LambdaF1plus": "lambda_f1_plus",
    "LightoffDDS1": "light_off_dds_1",
    "LightoffDDS2": "light_off_dds_2",
    "LightoffDDS3": "light_off_dds_3",
    "LightoffDDS4": "light_off_dds_4",
    "MOTAmpDDS1": "mot_amp_dds_1",
    "MOTAmpDDS2": "mot_amp_dds_2",
    "MOTAmpDDS3": "mot_amp_dds_3",
    "MOTAmpDDS4": "mot_amp_dds_4",
    "MOTCoilsCompressionValue": "mot_coils_compression",
    "MOTCoilsCurrentValue": "mot_coils_current",
    "MOTCoilsMagtrapValue": "mot_coils_magtrap",
    "MOTCoilsOffValue": "mot_coils_off",
    "MOTCoilsSwitchOff": "mot_coils_switch_off",
    "MOTCoilsSwitchOn": "mot_coils_switch_on",
    "MOTFreqDDS1": "mot_freq_dds_1",
    "MOTFreqDDS2": "mot_freq_dds_2",
    "MOTFreqDDS3": "mot_freq_dds_3",
    "MOTFreqDDS4": "mot_freq_dds_4",
    "MagtrapDuration": "magtrap_duration",
    "MoveTime": "move_time",
    "PMTTriggerDuration": "pmt_trigger_duration",
    "PatternLength": "pattern_length",
    "QSwitchPulseDuration": "q_switch_pulse_duration",
    "RampAmplitudeDDS1": "ramp_amplitude_dds_1",
    "RampAmplitudeDDS2": "ramp_amplitude_dds_2",
    "RampAmplitudeDDS3": "ramp_amplitude_dds_3",
    "RampAmplitudeDDS4": "ramp_amplitude_dds_4",
    "RampEndAmpDDS1": "ramp_end_amp_dds_1",
    "RampEndAmpDDS2": "ramp_end_amp_dds_2",
    "RampEndAmpDDS3": "ramp_end_amp_dds_3",
    "RampEndAmpDDS4": "ramp_end_amp_dds_4",
    "ResonanceDDS1": "resonance_dds_1",
    "ResonanceDDS2": "resonance_dds_2",
    "ResonanceDDS3": "resonance_dds_3",
    "ResonanceDDS4": "resonance_dds_4",
    "SF": "sf",
    "SecondaryTriggerDelay": "secondary_trigger_delay",
    "TCLBlockDuration": "tcl_block_duration",
    "TCLBlockStart": "tcl_block_start",
    "TempTriggerDuration": "temp_trigger_duration",
    "TransportCoilsAtTweezersDur": "transport_coils_at_tweezers_duration",
    "TransportEdgeDur": "transport_edge_duration",
    "TransportHoldDur": "transport_hold_duration",
    "TweezerCoilsHold": "tweezer_coils_hold",
    "TweezerImageDur": "tweezer_image_duration",
    "YagPreFire": "yag_pre_fire",
    "YagPreFire1": "yag_pre_fire_1",
    "dummy": "dummy",
    "slowingCoilsValue": "slowing_coils_current",
    "slowingRepumpAOMOnStart": "slowing_repump_aom_on_start",
    "waitbeforeimage": "wait_before_image",
    "xShimBM": "x_shim_bm",
    "xShimLoadCurrent": "x_shim_load_current",
    "yShimBM": "y_shim_bm",
    "yShimLoadCurrent": "y_shim_load_current",
    "zShimBM": "z_shim_bm",
    "zShimLoadCurrent": "z_shim_load_current",
    # The Rb MOT coils' switch-off, which linked scripts set; bound by
    # MergeCaFTweezerSequenced.t_mot_coil_switch_off.
    "tMOTccSwitch": "t_mot_coil_switch_off",
    "BMOTAmpDDS1": "bmot_amp_dds_1",
    "BMOTAmpDDS2": "bmot_amp_dds_2",
    "BMOTAmpDDS3": "bmot_amp_dds_3",
    "BMOTAmpDDS4": "bmot_amp_dds_4",
    "SlowingChirpDuration": "slowing_chirp_duration",
    "SlowingChirpEndValue": "slowing_chirp_end_value",
    "SlowingChirpStartTime": "slowing_chirp_start_time",
    "SlowingChirpStartValue": "slowing_chirp_start_value",
    "SlowingRepumpAttenuation": "slowing_repump_attenuation",
    "Frame0Trigger": "frame_0_trigger",
    "Frame0TriggerDuration": "frame_0_trigger_duration",
    "FrameTriggerInterval": "frame_trigger_interval",
}

#: Where CaF MOTMaster keeps its global parameters, on the CaF PC.
CAF_GLOBAL_PARAMETERS_FILE = (
    r"C:\ControlPrograms\EDMSuite\MoleculeMOTMasterScripts\globalParameters.json"
)
_GLOBAL_PARAMETER_TYPES = {"System.Int32": int, "System.Double": float}


def copy_saved_parameters(
    mapping: dict[str, str], dry_run: bool = True
) -> dict[str, Any]:
    """Copy each old key's value to its new key, keeping its group and unit.

    A new key that exists is set to the old key's present value.

    Args:
        mapping: ``{old key: new key}``.
        dry_run: Only report what would be copied.

    Returns:
        ``{new key: value}`` for every copy made, or that a real run would make.

    Raises:
        KeyError: If an old key is not saved; nothing is copied then.
    """
    client = ExperimentManagerClient()
    saved = {parameter.key: parameter for parameter in client.saved_parameters()}
    if missing := sorted(set(mapping) - set(saved)):
        raise KeyError(f"no saved parameter {', '.join(map(repr, missing))}")
    copies = {new: saved[old].value for old, new in mapping.items()}
    if dry_run:
        return copies
    by_group = defaultdict(list)
    for old, new in mapping.items():
        by_group[saved[old].group].append((old, new))
    for group, keys in by_group.items():
        set_saved_parameters(
            {new: saved[old].value for old, new in keys},
            "copied to its Python name for the pattern sequencer",
            create=True,
            group=group,
            units={new: saved[old].unit for old, new in keys},
            client=client,
        )
    return copies


def current_values(keys) -> dict[str, Any]:
    """The saved value of each of ``keys`` that exists."""
    saved = {p.key: p.value for p in ExperimentManagerClient().saved_parameters()}
    return {key: saved[key] for key in keys if key in saved}


def read_global_parameters(
    path: Path | str, mapping: dict[str, str]
) -> dict[str, tuple[Any, str]]:
    """MOTMaster's global parameters in ``path`` under their new keys.

    Args:
        path: A MOTMaster ``globalParameters.json``.
        mapping: ``{name in the file: new key}``, naming every parameter in it.

    Returns:
        ``{new key: (value, group)}``, each value an ``int`` or ``float`` as its
        .NET type says and each group the file's, prefixed ``CaF``.

    Raises:
        KeyError: If the file and ``mapping`` do not name the same parameters.
    """
    found = {}
    for group in json.loads(Path(path).read_text())["groups"]:
        for parameter in group["parameters"]:
            value = _GLOBAL_PARAMETER_TYPES[parameter["type"]](parameter["value"])
            found[parameter["name"]] = (value, f"CaF {group['name']}")
    if unmatched := sorted(set(found) ^ set(mapping)):
        raise KeyError(
            f"{', '.join(map(repr, unmatched))} in only one of {path} and the mapping"
        )
    return {new: found[old] for old, new in mapping.items()}


def import_global_parameters(
    path: Path | str, mapping: dict[str, str], dry_run: bool = True
) -> dict[str, Any]:
    """Save MOTMaster's global parameters in ``path`` under their new keys, by group.

    A key that exists is set to the file's value.

    Args:
        path: A MOTMaster ``globalParameters.json``.
        mapping: ``{name in the file: new key}``, naming every parameter in it.
        dry_run: Only report what would be saved.

    Returns:
        ``{new key: value}`` for every parameter saved, or that a real run would save.

    Raises:
        KeyError: If the file and ``mapping`` do not name the same parameters;
            nothing is saved then.
    """
    parameters = read_global_parameters(path, mapping)
    if not dry_run:
        client = ExperimentManagerClient()
        by_group = defaultdict(dict)
        for key, (value, group) in parameters.items():
            by_group[group][key] = value
        for group, values in by_group.items():
            set_saved_parameters(
                values,
                f"imported from MOTMaster's {Path(path).name}",
                create=True,
                group=group,
                client=client,
            )
    return {key: value for key, (value, _) in parameters.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the copies; otherwise only list them",
    )
    parser.add_argument(
        "--caf",
        nargs="?",
        const=CAF_GLOBAL_PARAMETERS_FILE,
        metavar="PATH",
        help="import CaF MOTMaster's globalParameters.json (default "
        f"{CAF_GLOBAL_PARAMETERS_FILE}) instead of copying the Rb saved parameters",
    )
    args = parser.parse_args(argv)
    if args.caf:
        mapping = CAF_GLOBAL_PARAMETERS
        copies = import_global_parameters(args.caf, mapping, dry_run=not args.apply)
    else:
        mapping = RB_SAVED_PARAMETERS
        copies = copy_saved_parameters(mapping, dry_run=not args.apply)
    existing = {} if args.apply else current_values(mapping.values())
    for old, new in mapping.items():
        overwrite = (
            f" (overwrites current value {existing[new]})" if new in existing else ""
        )
        print(f"{old} -> {new} = {copies[new]}{overwrite}")
    print("copied" if args.apply else "dry run: nothing written; add --apply to copy")


if __name__ == "__main__":
    main()
