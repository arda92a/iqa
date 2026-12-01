import math

import pytest

from jeviqa.data.collator import level_index


@pytest.mark.parametrize("mos,idx", [(1.0, 0), (1.79, 0), (1.81, 1), (3.0, 2), (4.19, 3), (4.21, 4), (5.0, 4)])
def test_equal_interval_binning(mos, idx):
    assert level_index(mos, 5, "equal_interval") == idx


def test_round_binning():
    assert [level_index(x, 5, "round") for x in (1.2, 2.6, 4.5, 5.0)] == [0, 2, 3, 4]
    assert not math.isnan(level_index(3.3, 5))
