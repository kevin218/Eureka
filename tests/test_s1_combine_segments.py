import os
import warnings
import weakref

import numpy as np
import pytest
from astropy.io import fits
from stdatamodels.jwst import datamodels
from stdatamodels.jwst.datamodels import read_metadata
from stdatamodels.validate import ValidationWarning

from eureka.S1_detector_processing import combine_segments as cs
from eureka.S1_detector_processing.s1_process import (EurekaS1Pipeline,
                                                      rampfitJWST)

_CONFIGS = {
    'nircam': dict(instrument='NIRCAM', detector='NRCALONG',
                   exp_type='NRC_TSGRISM', subarray='SUBGRISM64',
                   nints=7, zeroframe=True),
    'miri': dict(instrument='MIRI', detector='MIRIMAGE',
                 exp_type='MIR_LRS-SLITLESS', subarray='SLITLESSPRISM',
                 nints=7, refout=True),
    # Superstripe data count integrations in stripe reads (4 x 3 stripes)
    'superstripe': dict(instrument='NIRISS', detector='NIS',
                        exp_type='NIS_SOSS', subarray='SUB60STRIPE_SOSS',
                        nints=12, nstripe=3),
}


def _make_exposure(instrument, detector, exp_type, subarray, nints,
                   ngroups=3, ny=4, nx=5, zeroframe=False, refout=False,
                   nstripe=0, exposure_number=1):
    """Make a small unsegmented _uncal datamodel."""
    shape = (nints, ngroups, ny, nx)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    model = datamodels.Level1bModel(data=data)
    meta = model.meta
    meta.instrument.name = instrument
    meta.instrument.detector = detector
    meta.exposure.type = exp_type
    meta.exposure.readpatt = 'NISRAPID' if instrument == 'NIRISS' else \
        'FASTR1' if instrument == 'MIRI' else 'RAPID'
    meta.exposure.nints = nints
    meta.exposure.ngroups = ngroups
    meta.exposure.nframes = 1
    meta.exposure.groupgap = 0
    meta.exposure.integration_start = 1
    meta.exposure.integration_end = nints
    meta.exposure.segment_number = 1
    meta.exposure.segment_total = 1
    meta.exposure.start_time = 60000.0
    meta.exposure.end_time = 60000.1
    meta.subarray.name = subarray
    meta.subarray.xstart = 1
    meta.subarray.ystart = 1
    meta.subarray.xsize = nx
    meta.subarray.ysize = ny
    meta.subarray.fastaxis = 1
    meta.subarray.slowaxis = 2
    if nstripe:
        meta.subarray.num_superstripe = nstripe
        meta.subarray.superstripe_step = ny
    meta.observation.program_number = '01234'
    meta.observation.observation_number = '001'
    meta.observation.visit_number = '001'
    meta.observation.visit_group = '01'
    meta.observation.sequence_id = '1'
    meta.observation.activity_id = '01'
    meta.observation.exposure_number = f'{exposure_number:05d}'
    meta.target.catalog_name = 'TEST'

    int_times = np.zeros(nints, dtype=model.get_dtype('int_times'))
    int_times['integration_number'] = np.arange(1, nints + 1)
    int_times['int_mid_BJD_TDB'] = 60000 + np.arange(nints) / 1000
    model.int_times = int_times
    # The archive's GROUP table does not have a row for every group
    group = np.zeros(nints * 2, dtype=model.get_dtype('group'))
    group['integration_number'] = np.repeat(np.arange(1, nints + 1), 2)
    group['group_number'] = np.tile([1, ngroups], nints)
    model.group = group
    if zeroframe:
        model.zeroframe = data[:, 0] + 1
    if refout:
        model.refout = data[:, :, :, :2] + 2
    meta.filename = (f'jw01234001001_01101_{exposure_number:05d}-seg001_'
                     f'{detector.lower()}_uncal.fits')
    return model


def _split(model, bounds, outdir):
    """Split an unsegmented exposure the way the JWST archive does."""
    edges = [0, *bounds, model.data.shape[0]]
    filenames = []
    for i in range(len(edges) - 1):
        start, end = edges[i], edges[i + 1]
        segment = model.copy()
        segment.data = model.data[start:end].copy()
        for name in ('zeroframe', 'refout'):
            if name in model.instance:
                setattr(segment, name, getattr(model, name)[start:end].copy())
        for name in ('int_times', 'group'):
            table = np.asarray(getattr(model, name))
            keep = ((table['integration_number'] > start) &
                    (table['integration_number'] <= end))
            setattr(segment, name, table[keep])
        segment.meta.exposure.integration_start = start + 1
        segment.meta.exposure.integration_end = end
        segment.meta.exposure.segment_number = i + 1
        segment.meta.exposure.segment_total = len(edges) - 1
        segment.meta.filename = model.meta.filename.replace(
            '-seg001', f'-seg{i + 1:03d}')
        filename = os.path.join(outdir, segment.meta.filename)
        segment.save(filename)
        segment.close()
        filenames.append(filename)
    return filenames


@pytest.mark.parametrize('kind', list(_CONFIGS))
def test_combined_segments_match_unsegmented_exposure(tmp_path, kind):
    """Recombined segments reproduce the unsegmented exposure on disk."""
    original = _make_exposure(**_CONFIGS[kind])
    os.makedirs(tmp_path / 'original')
    original_path = str(tmp_path / 'original' / original.meta.filename)
    original.save(original_path)
    # The superstripe split deliberately breaks up a set of stripes
    filenames = _split(original, [2, 5], str(tmp_path))

    with warnings.catch_warnings():
        warnings.filterwarnings('error', module=cs.__name__)
        output = cs.save_combined_segments(filenames[::-1],
                                           str(tmp_path / 'combined'))
    assert len(output) == 1
    assert os.path.basename(output[0]) == \
        original.meta.filename.replace('-seg001', '')

    original_meta = read_metadata(original_path, flatten=True)
    combined_meta = read_metadata(output[0], flatten=True)
    differing = {key for key in set(original_meta) | set(combined_meta)
                 if key.startswith(('meta.', 'extra_fits.')) and
                 original_meta.get(key) != combined_meta.get(key)}
    assert differing == {'meta.date', 'meta.filename'}

    with datamodels.Level1bModel(output[0]) as combined:
        for name in ('data', 'zeroframe', 'refout', 'int_times', 'group'):
            assert (name in combined.instance) == \
                (name in original.instance)
            if name in original.instance:
                np.testing.assert_array_equal(
                    np.asarray(getattr(combined, name)),
                    np.asarray(getattr(original, name)))
        assert combined.data.dtype == np.uint16
        with warnings.catch_warnings():
            warnings.simplefilter('error', ValidationWarning)
            combined.validate()

    # The FITS headers must agree with the ASDF metadata read by jwst
    header = fits.getheader(output[0])
    assert header['INTSTART'] == 1
    assert header['INTEND'] == header['NINTS'] == _CONFIGS[kind]['nints']
    assert header['EXSEGNUM'] == header['EXSEGTOT'] == 1
    assert header['FILENAME'] == os.path.basename(output[0])
    assert any('Eureka!' in card for card in header['HISTORY'])
    assert fits.getheader(output[0], 'SCI')['NAXIS4'] == \
        _CONFIGS[kind]['nints']


def test_ramp_model_type_for_superstripe_segments(tmp_path):
    """Combine superstripe segments directly into a SuperstripeRampModel."""
    filenames = _split(_make_exposure(**_CONFIGS['superstripe']), [6],
                       str(tmp_path))
    model_type = cs.ramp_model_type(filenames[0])
    assert model_type is datamodels.SuperstripeRampModel

    with cs.combine_segments(filenames, model_type) as combined:
        assert isinstance(combined, datamodels.SuperstripeRampModel)
        assert combined.data.dtype == np.float32
        assert combined.data.shape[0] == 12
        assert combined.groupdq.shape == combined.data.shape


def test_group_segments_by_exposure_and_detector(tmp_path):
    """Group segments from different exposures and detectors separately."""
    filenames = []
    for exposure_number, detector in [(1, 'NRCA1'), (1, 'NRCALONG'),
                                      (2, 'NRCALONG')]:
        config = dict(_CONFIGS['nircam'], detector=detector)
        model = _make_exposure(exposure_number=exposure_number, **config)
        filenames += _split(model, [3], str(tmp_path))

    groups = cs.group_segments(filenames[::-1])

    assert sorted(len(group) for group in groups) == [2, 2, 2]
    for group in groups:
        metadatas = [read_metadata(f) for f in group]
        assert [m['meta.exposure.segment_number'] for m in metadatas] == [1, 2]
        assert len({(m['meta.observation.exposure_number'],
                     m['meta.instrument.detector']) for m in metadatas}) == 1


def test_contiguous_subset_of_segments(tmp_path):
    """Allow a contiguous subset of segments with a warning."""
    filenames = _split(_make_exposure(**_CONFIGS['nircam']), [2, 5],
                       str(tmp_path))

    with pytest.warns(UserWarning, match='only part of the exposure'):
        combined = cs.combine_segments(filenames[1:])
    with combined:
        assert combined.meta.exposure.integration_start == 3
        assert combined.meta.exposure.integration_end == 7
        assert combined.meta.exposure.segment_number == 2
        assert combined.meta.exposure.segment_total == 3
        assert combined.meta.filename.endswith('-seg002to003_nrcalong_'
                                               'uncal.fits')


def test_noncontiguous_segments_raise(tmp_path):
    """Refuse to combine segments with missing integrations."""
    filenames = _split(_make_exposure(**_CONFIGS['nircam']), [2, 5],
                       str(tmp_path))

    with pytest.raises(ValueError, match='consecutive'):
        cs.combine_segments([filenames[0], filenames[2]])


def test_incomplete_superstripe_sets_raise(tmp_path):
    """Refuse to start or end the combined data partway through stripes."""
    filenames = _split(_make_exposure(**_CONFIGS['superstripe']), [2, 5],
                       str(tmp_path))

    with pytest.raises(ValueError, match='superstripes'):
        with pytest.warns(UserWarning, match='only part of the exposure'):
            cs.combine_segments(filenames[1:])


def test_metadata_mismatches(tmp_path):
    """Raise for incompatible exposures and warn for other differences."""
    model = _make_exposure(**_CONFIGS['nircam'])
    filenames = _split(model, [3], str(tmp_path))

    with datamodels.Level1bModel(filenames[1]) as segment:
        segment.meta.target.catalog_name = 'OTHER'
        segment.save(filenames[1])
    with pytest.warns(UserWarning, match='meta.target.catalog_name'):
        cs.combine_segments(filenames).close()

    with datamodels.Level1bModel(filenames[1]) as segment:
        segment.meta.exposure.readpatt = 'BRIGHT1'
        segment.save(filenames[1])
    with pytest.raises(ValueError, match='meta.exposure.readpatt'):
        with pytest.warns(UserWarning):
            cs.combine_segments(filenames)


def test_pipeline_does_not_copy_eureka_owned_input():
    """Avoid doubling memory by copying combined in-memory segments."""
    model = datamodels.RampModel(data=np.zeros((2, 2, 3, 3),
                                               dtype=np.float32))
    pipeline = EurekaS1Pipeline()

    assert pipeline.prepare_output(model, open_as_ramp=True) is not model
    pipeline._owned_input = model
    assert pipeline.prepare_output(model, open_as_ramp=True) is model


def test_stage1_releases_combined_input_between_exposures(tmp_path,
                                                          monkeypatch):
    """Release each combined ramp before allocating the next one."""
    input_dir = tmp_path / 'Stage0'
    input_dir.mkdir()
    for exposure_number in (1, 2):
        with _make_exposure(exposure_number=exposure_number,
                            **_CONFIGS['miri']) as exposure:
            exposure.meta.instrument.filter = 'P750L'
            _split(exposure, [3], str(input_dir))
    (tmp_path / 'S1_segments.ecf').write_text(
        f'topdir {str(tmp_path)!r}\ninputdir Stage0\noutputdir Stage1\n'
        'pmap 1303\ncombine_segments True\nsave_results False\n')
    monkeypatch.setenv('CRDS_CONTEXT', 'jwst_1303.pmap')

    combine = cs.combine_segments
    previous_inputs = []
    pipelines = []

    def combine_exposure(*args, **kwargs):
        assert all(previous() is None for previous in previous_inputs)
        return combine(*args, **kwargs)

    def run(pipeline, model):
        assert pipeline.prepare_output(model, open_as_ramp=True) is model
        previous_inputs.append(weakref.ref(model))
        pipelines.append(pipeline)

    monkeypatch.setattr(cs, 'combine_segments', combine_exposure)
    monkeypatch.setattr(EurekaS1Pipeline, 'run', run)

    rampfitJWST('segments', ecf_path=str(tmp_path))

    assert len(previous_inputs) == 2
    assert all(previous() is None for previous in previous_inputs)
    assert all(pipeline._owned_input is None for pipeline in pipelines)
