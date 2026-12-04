import pytest

from pytweezer.experiments.merge_caf_tweezer import (
    IMAGING_PARAMETERS,
    MergeCaFTweezer,
    MergeCaFTweezerHamCamBackground,
    MergeCaFTweezerThreeShot,
)


@pytest.mark.parametrize(
    "cls", [MergeCaFTweezerHamCamBackground, MergeCaFTweezerThreeShot]
)
def test_the_three_image_experiments_send_the_saved_imaging_light(cls):
    assert cls.motmaster()[1].saved == {name: name for name in IMAGING_PARAMETERS}


def test_the_single_image_experiment_binds_nothing():
    assert MergeCaFTweezer.motmaster()[1].saved == {}
