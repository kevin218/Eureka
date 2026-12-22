from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from eureka.lib import manageevent
from eureka.S1_detector_processing import group_level
from eureka.S1_detector_processing.ramp_fitting import Eureka_RampFitStep
from eureka.S1_detector_processing.s1_meta import S1MetaClass
from eureka.S2_calibrations.s2_meta import S2MetaClass
from eureka.S3_data_reduction.s3_meta import S3MetaClass


def test_stage1_mask_does_not_supply_stage3_manmask(tmp_path):
    ecf = tmp_path / 'S1_test.ecf'
    ecf.write_text(f'topdir {tmp_path}\ninputdir Stage0\noutputdir Stage1\n'
                   'manmask_S1 [[4, 20, 19, 21]]\n')
    stage1 = S1MetaClass(folder=str(tmp_path), file=ecf.name)
    stage1.set_defaults()
    path = str(tmp_path / 'S1_Meta_Save')
    manageevent.saveevent(stage1, path)
    stage2 = S2MetaClass(**manageevent.mergeevents(
        S2MetaClass(), manageevent.loadevent(path + '.dat')).__dict__)

    for settings in ({}, {'manmask': [[1, 2, 3, 4]]}):
        stage3 = manageevent.mergeevents(S3MetaClass(**settings), stage2)
        assert stage3.manmask_S1 == [[4, 20, 19, 21]]
        assert getattr(stage3, 'manmask', None) == settings.get('manmask')


def test_ramp_fit_uses_temporary_mask_for_trace_and_both_bg_passes(
        monkeypatch):
    data = np.full((2, 2, 25, 24), 8, dtype=np.float32)
    data[:, :, 10, :] += 50
    data[:, :, 20, 4:21] += 100
    dq = np.zeros_like(data, dtype=np.uint8)
    dq[:, :, 3, 0] = 1
    ramp = SimpleNamespace(
        data=data, groupdq=dq.copy(),
        pixeldq=np.zeros(data.shape[-2:], dtype=np.uint32),
        meta=SimpleNamespace(subarray=SimpleNamespace(),
                             instrument=SimpleNamespace(name='NIRCAM')))
    meta = SimpleNamespace(
        masktrace=True, grouplevel_bg=True, remove_390hz=False,
        mask_groups=False, update_sat_flags=False, refpix_corr=False,
        manmask_S1=[[4, 20, 19, 21]], window_len=3, expand_mask=2,
        ignore_low=None, ignore_hi=None, bg_x1=0, bg_x2=21,
        bg_y1=17, bg_y2=16, bg_deg=0, bg_method='std', p3thresh=3,
        bg_row_by_row=True, ncpu=1, isplots_S1=0, nplots=None, verbose=False,
        intstart=0, suffix='uncal', m=0)
    logger = SimpleNamespace(writelog=lambda *args, **kwargs: None)

    fit_background = group_level.bkg.BGsubtraction
    passes = []

    def check_mask(dataset, meta, *args, **kwargs):
        assert dataset['mask'].values[:, 19:22, 4:21].all()
        assert dataset['mask'].values[:, 3, 0].all()
        passes.append(meta.bg_dir)
        return fit_background(dataset, meta, *args, **kwargs)

    class ReachedRampFit(Exception):
        pass

    def stop_at_ramp_fit(*args):
        raise ReachedRampFit

    step = Eureka_RampFitStep()
    step.s1_meta = meta
    step.s1_log = logger
    monkeypatch.setattr(step, 'prepare_output',
                        lambda *args, **kwargs: nullcontext(ramp))
    monkeypatch.setattr(step, 'get_reference_file', stop_at_ramp_fit)
    monkeypatch.setattr(group_level.bkg, 'BGsubtraction', check_mask)

    with pytest.raises(ReachedRampFit):
        step.process(ramp)

    assert passes == ['CxC', 'RxR'] * 2
    assert ramp.trace_mask[10, 4:21].all()
    assert not ramp.trace_mask[20].any()
    np.testing.assert_allclose(ramp.data[:, :, 20, 4:21], 100, atol=1e-5)
    np.testing.assert_array_equal(ramp.groupdq, dq)
    assert not ramp.pixeldq.any()
