"""Copy saved parameters to the Python names the pattern experiments use.

``uv run python -m bin.copy_saved_parameters`` lists what would be copied;
with ``--apply`` it writes the copies. The old keys are left as they are, for
the experiments that still run MOTMaster.
"""

import argparse
from collections import defaultdict
from typing import Any

from pytweezer.experiment.client import ExperimentManagerClient, set_saved_parameters

#: The Rb tweezer sequence's saved parameters, by MOTMaster name and their new name.
RB_SAVED_PARAMETERS = {
    "tMOTLoadRepVCO": "mot_load_rep_vco",
    "tMOTLoadCoolVCO": "mot_load_cool_vco",
    "tMOTLoadRepVVA": "mot_load_rep_vva",
    "tMOTLoadCoolVVA": "mot_load_cool_vva",
    "tMolCoolVCO1": "molasses_cool_vco_1",
    "tMolRepVCO1": "molasses_rep_vco_1",
    "tMolCoolVVA1": "molasses_cool_vva_1",
    "tMolRepVVA1": "molasses_rep_vva_1",
    "tMolCoolVCO2": "molasses_cool_vco_2",
    "tMolRepVCO2": "molasses_rep_vco_2",
    "tMolCoolVVA2": "molasses_cool_vva_2",
    "tMolRepVVA2": "molasses_rep_vva_2",
    "tMOTShimXccValue": "mot_shim_x",
    "tMOTShimYccValue": "mot_shim_y",
    "tMOTShimZccValue": "mot_shim_z",
    "tMolassesShimXccValue": "molasses_shim_x",
    "tMolassesShimYccValue": "molasses_shim_y",
    "tMolassesShimZccValue": "molasses_shim_z",
    "tImgCoolVCO": "image_cool_vco",
    "tImgCoolVVA": "image_cool_vva",
}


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the copies; otherwise only list them",
    )
    args = parser.parse_args(argv)
    copies = copy_saved_parameters(RB_SAVED_PARAMETERS, dry_run=not args.apply)
    for old, new in RB_SAVED_PARAMETERS.items():
        print(f"{old} -> {new} = {copies[new]}")
    print("copied" if args.apply else "dry run: nothing written; add --apply to copy")


if __name__ == "__main__":
    main()
