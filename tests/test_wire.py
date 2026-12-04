from dataclasses import dataclass

import numpy as np
import pytest
from sipyco import pyon

from pytweezer.experiment.wire import VersionMismatch, from_wire, to_wire


@dataclass(frozen=True)
class Old:
    a: float


@dataclass(frozen=True)
class New:
    a: float
    b: tuple


def test_dataclasses_round_trip_with_their_contents():
    value = {
        "fit": New(a=1.0, b=(np.arange(3), "x")),
        3: [np.array(["s"], dtype=object)],
    }

    back = from_wire(pyon.decode(pyon.encode(to_wire(value))), {"New": New})

    assert isinstance(back["fit"].b, tuple)
    assert back["fit"].b[1] == "x"
    np.testing.assert_array_equal(back["fit"].b[0], np.arange(3))
    assert back[3][0].dtype == object
    assert back[3][0][0] == "s"


def test_an_unknown_or_changed_type_is_a_version_mismatch():
    with pytest.raises(VersionMismatch):
        from_wire(to_wire(New(a=1.0, b=())), {})
    with pytest.raises(VersionMismatch):
        from_wire(to_wire(New(a=1.0, b=())), {"New": Old})
