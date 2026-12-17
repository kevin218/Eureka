from types import SimpleNamespace

import numpy as np
import pytest
from jwst.datamodels import dqflags
from tests.unit.helpers import RecordingLog

from eureka.S1_detector_processing.update_saturation import update_sat


@pytest.mark.parametrize('mode', ['min', 'percentile', 'defined'])
def test_saturation_distinguishes_first_group_from_later_groups(mode):
    saturated = dqflags.group['SATURATED']
    do_not_use = dqflags.group['DO_NOT_USE']
    jump = dqflags.group['JUMP_DET']
    groupdq = np.zeros((2, 3, 2, 3), dtype=np.uint8)
    groupdq[0, :, 0, 0] = saturated
    groupdq[0, 2, 0, 1] = saturated | jump
    groupdq[1, 1, 1, 0] = jump
    groupdq[1, 2, 1, 2] = jump
    model = SimpleNamespace(groupdq=groupdq)
    meta = SimpleNamespace(dq_sat_mode=mode, dq_sat_percentile=100,
                           dq_sat_columns=[[0, 1], [0, 1], [0, 2]],
                           expand_prev_group=False)

    update_sat(model, RecordingLog(), meta)

    expected = np.zeros_like(groupdq)
    expected[..., 0] = saturated | do_not_use
    expected[1, 1, 1, 0] |= jump
    expected[:, 2, :, 1] = saturated
    expected[0, 2, 0, 1] |= jump
    expected[1, 2, 1, 2] = jump
    np.testing.assert_array_equal(groupdq, expected)


def test_saturation_expands_back_one_group():
    saturated = dqflags.group['SATURATED']
    groupdq = np.zeros((2, 3, 2, 1), dtype=np.uint8)
    groupdq[0, 2, 0, 0] = saturated
    meta = SimpleNamespace(dq_sat_mode='min', expand_prev_group=True)

    update_sat(SimpleNamespace(groupdq=groupdq), RecordingLog(), meta)

    np.testing.assert_array_equal(groupdq[:, 0], 0)
    np.testing.assert_array_equal(groupdq[:, 1:], saturated)
