"""Resource handling when loading Stage 5 posterior samples."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from tests.unit.helpers import RecordingLog

from eureka.S6_planet_spectra import s6_spectra


def sample_meta(tmp_path, nspecchan=1):
    return SimpleNamespace(sharedp=False, nspecchan=nspecchan,
                           inputdir=str(tmp_path) + os.sep, y_param='rp')


def test_load_s5_saves_releases_files(tmp_path):
    values = np.array([0.1, 0.2, 0.3])
    paths = []
    for ch, param in enumerate(('rp', 'other')):
        path = tmp_path / f'S5_emcee_samples_ch{ch}.h5'
        xr.Dataset({param: ('sample', values)}).to_netcdf(
            path, engine='h5netcdf')
        paths.append(path)

    samples = s6_spectra.load_s5_saves(
        sample_meta(tmp_path, 2), None, ['emcee']
    )

    # Windows refuses this rename if an HDF5 reader still holds the file.
    for path in paths:
        path.rename(path.with_suffix('.closed.h5'))
    np.testing.assert_array_equal(samples[0], values)
    np.testing.assert_array_equal(samples[1], np.full(len(values), np.nan))


def test_load_s5_saves_missing_file(tmp_path):
    samples = s6_spectra.load_s5_saves(
        sample_meta(tmp_path), None, ['emcee'], n_samples=3
    )
    np.testing.assert_array_equal(samples[0], np.full(3, np.nan))


def test_load_s5_saves_closes_on_error(tmp_path, monkeypatch):
    class BrokenDataset:
        variables = {'rp': None}
        closed = False

        def __getitem__(self, key):
            raise RuntimeError('Cannot load samples')

        def close(self):
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    ds = BrokenDataset()
    monkeypatch.setattr(s6_spectra.xrio, 'readXR',
                        lambda *args, **kwargs: ds)
    with pytest.raises(RuntimeError, match='Cannot load samples'):
        s6_spectra.load_s5_saves(sample_meta(tmp_path), None, ['emcee'])
    assert ds.closed


@pytest.fixture
def harmonica_model(monkeypatch):
    class TestHarmonica:
        def set_planet_transmission_string(self, samples):
            self.samples = samples

        def get_planet_transmission_string(self, theta):
            rp, a1 = self.samples[:, :2].T
            return rp[:, None] + a1[:, None] * np.cos(theta)

    monkeypatch.setattr(s6_spectra, 'HarmonicaTransit', TestHarmonica)


@pytest.mark.parametrize('limb, sign', [('morning', 1), ('evening', -1)])
def test_harmonica_spectra_handle_unequal_chains(
        tmp_path, harmonica_model, limb, sign):
    meta = sample_meta(tmp_path, 3)
    meta.y_param = f'{limb}_limb'
    meta.planetNumber = meta.channelNumber = 0
    meta.strings_angle = 60
    meta.strings_stepsize = 1
    datasets = [
        xr.Dataset({'rp': ('sample', [0.1, 0.2])}),
        xr.Dataset({'rp': ('sample', [0.15, 0.2, np.nan, 0.3]),
                    'a1': ('sample', [0.015, 0.02, 0.5, 0.03])}),
    ]
    for channel, dataset in enumerate(datasets):
        dataset.to_netcdf(tmp_path / f'S5_emcee_samples_ch{channel}.h5',
                          engine='h5netcdf')

    s6_spectra.compute_strings(meta, RecordingLog(), ['emcee'], limb)

    theta = np.linspace(-np.pi / 6, np.pi / 6, 100)
    expected_second = np.mean((0.2 + sign * 0.02 * np.cos(theta))**2)
    np.testing.assert_allclose(meta.spectrum_median,
                               [0.025, expected_second, np.nan])
    assert np.isnan(meta.spectrum_err[:, 2]).all()


@pytest.mark.parametrize('fitter', ['lsq', 'lsq_jax', 'optimistix'])
def test_harmonica_shared_point_fit_uses_channel_parameters(
        tmp_path, harmonica_model, fitter):
    meta = sample_meta(tmp_path, 2)
    meta.sharedp = True
    meta.y_param = 'morning_limb'
    meta.planetNumber = meta.channelNumber = 0
    meta.strings_angle = 60
    meta.strings_stepsize = 1
    (tmp_path / f'S5_{fitter}_fitparams_shared.csv').write_text(
        'Parameter,Mean\nrp,0.1\nrp_ch1,0.2\n')

    s6_spectra.compute_strings(meta, RecordingLog(), [fitter], 'morning')

    np.testing.assert_allclose(meta.spectrum_median, [0.01, 0.04])
    assert np.isnan(meta.spectrum_err).all()


@pytest.mark.parametrize('stored, requested', [
    ('Y1_-1_pl1_ch2', 'Y1-1_pl1_ch2'),
    ('Y11_pl1_ch2', 'Y1_1_pl1_ch2'),
])
def test_harmonic_aliases_and_posterior_precedence(
        tmp_path, stored, requested):
    meta = sample_meta(tmp_path)
    meta.y_param = requested
    meta.y_param_basic = requested.split('_pl')[0]
    values = np.array([0.1, 0.2, 0.3])
    xr.Dataset({stored: ('sample', values)}).to_netcdf(
        tmp_path / 'S5_nuts_samples_ch0.h5', engine='h5netcdf')
    (tmp_path / 'S5_nuts_fitparams_ch0.csv').write_text(
        f'Parameter,16th,50th,84th\n{stored},0.1,0.2,0.3\n')
    (tmp_path / 'S5_lsq_fitparams_ch0.csv').write_text(
        f'Parameter,Mean\n{stored},0.9\n')
    methods = ['lsq', 'nuts']
    draws, = s6_spectra.load_s5_saves(meta, RecordingLog(), methods)
    np.testing.assert_array_equal(draws, values)
    s6_spectra.parse_s5_saves(meta, RecordingLog(), methods, 'ch0')
    np.testing.assert_allclose(meta.spectrum_median, [0.2])
    np.testing.assert_allclose(meta.spectrum_err, [[0.1], [0.1]])
    s6_spectra.parse_s5_saves(meta, RecordingLog(), ['lsq'], 'ch0')
    np.testing.assert_allclose(meta.spectrum_median, [0.9])


def test_shared_harmonic_spectrum_uses_wavelength_and_channel_overrides(
        tmp_path):
    meta = sample_meta(tmp_path, 3)
    meta.sharedp = True
    meta.y_param = 'Y1_-1_pl1'
    meta.y_param_basic = 'Y1_-1'
    meta.wl_groups = [2, 0, 0]
    (tmp_path / 'S5_nuts_fitparams_shared.csv').write_text(
        'Parameter,16th,50th,84th\n'
        'Y1_-1_pl1,0.1,0.2,0.3\n'
        'Y1_-1_pl1_ch1,0.2,0.4,0.5\n'
        'Y1-1_pl1_wl2,0.5,0.6,0.8\n'
    )

    s6_spectra.parse_s5_saves(meta, RecordingLog(), ['nuts'])

    np.testing.assert_allclose(meta.spectrum_median, [0.6, 0.4, 0.2])
    np.testing.assert_allclose(meta.spectrum_err,
                               [[0.1, 0.2, 0.1], [0.2, 0.1, 0.1]])


def test_shared_flux_posterior_wavelength_aliases_and_limits(tmp_path):
    from astropy.table import Table
    from scipy.special import ndtr

    from eureka.lib.astropytable import savetable_S6_ul

    meta = sample_meta(tmp_path, 3)
    meta.sharedp = True
    meta.y_param = 'fp'
    meta.wl_groups = [2, 0, 0]
    values = np.linspace(0., 1., 1001)**3 / 1000.
    xr.Dataset({'fp': ('sample', np.zeros_like(values)),
                'fpfs_wl2': ('sample', values),
                'fp_ch1': ('sample', values + .001)}).to_netcdf(
        tmp_path / 'S5_nuts_samples_shared.h5', engine='h5netcdf')
    s6_spectra.compute_fp(meta, RecordingLog(), ['lsq', 'nuts'])
    lo, median, hi = np.percentile(values, [16., 50., 84.])
    np.testing.assert_allclose(meta.spectrum_median,
                               [median, median + .001, 0.])
    np.testing.assert_allclose(meta.spectrum_err[:, 0],
                               [median - lo, hi - median])
    assert meta.upper_limits_3sig[0] == pytest.approx(
        np.quantile(values, ndtr(3.)))
    filename = tmp_path / 'spectrum.ecsv'
    savetable_S6_ul(filename, 'fp', np.arange(3.), np.full(3, .1),
                    meta.spectrum_median, meta.spectrum_err,
                    meta.upper_limits_3sig, meta.upper_limits_bool)
    table = Table.read(filename, format='ascii.ecsv')
    assert table['fp_errorneg'][0] == pytest.approx(median - lo)
    assert table['fp_errorpos'][0] == pytest.approx(hi - median)


def test_harmonica_averages_each_draw_before_calculating_errors(tmp_path):
    meta = sample_meta(tmp_path)
    meta.y_param = 'morning_limb'
    meta.strings_angle = 120
    meta.strings_stepsize = 1
    xr.Dataset({'rprs': ('sample', [.1, .1]),
                'b1': ('sample', [-.03, .03])}).to_netcdf(
        tmp_path / 'S5_nuts_samples_ch0.h5', engine='h5netcdf')
    s6_spectra.compute_strings(meta, RecordingLog(), ['nuts'], 'morning')
    theta = np.linspace(-np.pi/3, np.pi/3, 100)
    np.testing.assert_allclose(meta.spectrum_median,
                               [np.mean((.1 + .03*np.sin(theta))**2)])
    np.testing.assert_allclose(meta.spectrum_err, 0., atol=1e-16)


@pytest.mark.parametrize('model', ['starry', 'quasilambert_pc'])
def test_phase_products_use_fitted_model_and_fixed_parameters(tmp_path, model):
    from tests.test_jax_models import config, jm, orbit

    meta = sample_meta(tmp_path)
    meta.y_param = 'fn'
    meta.run_myfuncs = [model]
    meta.pc_nstep = 720
    meta.pc_stepsize = 1
    drawn = dict(fp=.002, Y1_0=.3) if model == 'starry' else dict(fp=.002)
    fixed = dict(Y2_2=.2) if model == 'starry' else dict(
        quasi_offset=30., quasi_gamma=2.)
    xr.Dataset({name: ('sample', [value, value])
                for name, value in drawn.items()}).to_netcdf(
        tmp_path / 'S5_nuts_samples_ch0.h5', engine='h5netcdf')
    (tmp_path / 'S5_nuts_fixed_ch0.json').write_text(json.dumps(fixed))

    fit_methods = ['nuts']
    angles = np.linspace(-np.pi, np.pi, meta.pc_nstep, endpoint=False)
    pars = orbit(**(drawn | fixed))
    if model == 'starry':
        forward = jm.JaxoplanetStarryModel(**config(pars))
        expected = np.asarray(forward.compute_fp(theta=np.rad2deg(angles)))
        nightside = float(forward.compute_fp(theta=180.))
    else:
        forward = jm.QuasiLambertianPhaseCurve(**config(
            pars, time=.5 + angles / (2. * np.pi)))
        expected = .002 * np.asarray(forward.eval())
        nightside = expected[0]
    log = RecordingLog()
    s6_spectra.compute_fn(meta, log, fit_methods)
    np.testing.assert_allclose(meta.spectrum_median, [nightside], atol=1e-14)
    s6_spectra.compute_pc_amp(meta, log, fit_methods)
    np.testing.assert_allclose(meta.spectrum_median, [np.ptp(expected)])
    s6_spectra.compute_pc_offset(meta, log, fit_methods)
    np.testing.assert_allclose(meta.spectrum_median,
                               [-np.rad2deg(angles[np.argmax(expected)])])
