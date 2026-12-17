from types import SimpleNamespace

import pytest

from eureka.S1_detector_processing.s1_meta import S1MetaClass
from eureka.S1_detector_processing.s1_process import EurekaS1Pipeline


@pytest.mark.parametrize('settings', [
    {},
    {'expand_large_events': None, 'expand_factor': None,
     'min_jump_to_flag_neighbors': None, 'sat_required_snowball': None,
     'edge_size': None},
    {'expand_large_events': True, 'expand_factor': 3.0,
     'min_jump_to_flag_neighbors': 30.0, 'sat_required_snowball': False,
     'edge_size': 0},
    {'expand_large_events': False, 'expand_factor': 1.5,
     'min_jump_to_flag_neighbors': 0.0, 'sat_required_snowball': True,
     'edge_size': 12},
])
def test_ecf_jump_overrides(settings, tmp_path, monkeypatch):
    """Forward specified values, including False and zero, from an ECF."""
    ecf = tmp_path / 'S1_test.ecf'
    ecf_text = f'topdir {tmp_path}\ninputdir Stage0\noutputdir Stage1\n'
    ecf_text += ''.join(f'{key} {value!r}\n'
                        for key, value in settings.items())
    ecf.write_text(ecf_text)
    monkeypatch.setenv('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
    meta = S1MetaClass(folder=str(tmp_path), file=ecf.name)
    meta.pmap = '1234'
    meta.inst = 'nirspec'
    meta.set_NIR_defaults()
    meta.set_defaults()

    pipeline = EurekaS1Pipeline()
    parameter_names = ('expand_large_events', 'expand_factor',
                       'min_jump_to_flag_neighbors', 'sat_required_snowball',
                       'edge_size')
    initial = {'expand_large_events': True, 'expand_factor': 2.75,
               'min_jump_to_flag_neighbors': 25.0,
               'sat_required_snowball': True, 'edge_size': 20}
    for name, value in initial.items():
        setattr(pipeline.jump, name, value)
    monkeypatch.setattr(pipeline, 'run', lambda filename: None)

    pipeline.run_eurekaS1('uncal.fits', meta, SimpleNamespace())

    for name in parameter_names:
        value = settings.get(name)
        assert getattr(meta, name) == value
        assert getattr(pipeline.jump, name) == (
            initial[name] if value is None else value)
