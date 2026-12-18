from types import SimpleNamespace

import pytest

from eureka.S1_detector_processing.s1_meta import (SAVE_STEPS_COMMON,
                                                   SAVE_STEPS_MIRI,
                                                   SAVE_STEPS_NIR, S1MetaClass)
from eureka.S1_detector_processing.s1_process import EurekaS1Pipeline


def _run_pipeline(inst, tmp_path, monkeypatch, **settings):
    """Configure a pipeline from a meta object without running it.

    Parameters
    ----------
    inst : str
        The instrument name.
    tmp_path : pathlib.Path
        The temporary directory to use as topdir.
    monkeypatch : pytest.MonkeyPatch
        The monkeypatch fixture.
    **settings : dict
        Additional meta attributes to set.

    Returns
    -------
    pipeline : EurekaS1Pipeline
        The configured pipeline.
    meta : eureka.S1_detector_processing.s1_meta.S1MetaClass
        The configured metadata.
    """
    meta = S1MetaClass(topdir=str(tmp_path), **settings)
    meta.pmap = '1234'
    meta.inst = inst
    if inst == 'miri':
        meta.set_MIRI_defaults()
    else:
        meta.set_NIR_defaults()
    meta.set_defaults()

    pipeline = EurekaS1Pipeline()
    monkeypatch.setattr(pipeline, 'run', lambda filename: None)
    pipeline.run_eurekaS1('uncal.fits', meta, SimpleNamespace())
    return pipeline, meta


@pytest.mark.parametrize('inst, steps', [
    ('nirspec', SAVE_STEPS_COMMON + SAVE_STEPS_NIR),
    ('miri', SAVE_STEPS_COMMON + SAVE_STEPS_MIRI),
])
def test_save_steps_default_off(inst, steps, tmp_path, monkeypatch):
    """No intermediate files are saved unless requested."""
    pipeline, meta = _run_pipeline(inst, tmp_path, monkeypatch)

    assert meta.save_calibrated_ramp is False
    assert pipeline.save_calibrated_ramp is False
    for name in steps:
        assert getattr(meta, 'save_' + name) is False
        assert getattr(pipeline, name).save_results is False


@pytest.mark.parametrize('inst, requested', [
    ('nirspec', ['dq_init', 'superbias', 'jump']),
    ('miri', ['dq_init', 'rscd', 'lastframe', 'emicorr']),
])
def test_save_steps_requested(inst, requested, tmp_path, monkeypatch):
    """Only the requested steps are set to save their results."""
    settings = {'save_' + name: True for name in requested}
    settings['save_calibrated_ramp'] = True
    pipeline, meta = _run_pipeline(inst, tmp_path, monkeypatch, **settings)

    steps = SAVE_STEPS_COMMON + (SAVE_STEPS_MIRI if inst == 'miri'
                                 else SAVE_STEPS_NIR)
    for name in steps:
        assert getattr(pipeline, name).save_results == (name in requested)
    assert pipeline.save_calibrated_ramp is True
    assert pipeline.output_dir == meta.outputdir
