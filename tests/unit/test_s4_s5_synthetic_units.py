"""Focused tests of Stage 4 and 5 helpers with small synthetic inputs."""
from types import SimpleNamespace

import numpy as np
import pytest
from tests.unit.helpers import RecordingLog

from eureka.lib.readEPF import Parameters
from eureka.S4_generate_lightcurves import drift, generate_LD, s4_genLC
from eureka.S5_lightcurve_fitting import fitters, likelihood, models
from eureka.S5_lightcurve_fitting.lightcurve import LightCurve

LOG = SimpleNamespace(writelog=lambda *args, **kwargs: None)


@pytest.mark.parametrize('bad_value', [np.nan, 1e9])
def test_drift_correction_ignores_and_moves_masked_columns(bad_value):
    """Masked columns should not affect the other columns."""
    x = np.arange(100)
    flux = 1 + 0.1*np.sin(x/7)
    flux[40] = bad_value
    mask = x == 40
    optspec, opterr, optmask = drift.shift_spectrum(
        flux, np.ones(100), mask, 2.)
    np.testing.assert_array_equal(np.flatnonzero(optmask), [38, 98, 99]
                                  if optmask[-1] else [38])
    np.testing.assert_allclose(optspec[:90], 1 + 0.1*np.sin((x[:90]+2)/7),
                               atol=1e-5)
    np.testing.assert_allclose(opterr, 1)


def test_drift_measurement_ignores_masked_hot_column():
    """A masked hot column should not bias the 1D cross-correlation drift."""
    x = np.arange(200)
    shifts = np.array([0.0, 0.3, -0.4])
    spectra = np.array([1e6*(1 - 0.3*np.exp(-0.5*((x - 100 - s)/5)**2))
                        for s in shifts])
    mask = np.zeros(spectra.shape, dtype=bool)
    mask[:, 70] = True
    spectra[:, 70] = 2e6
    meta = SimpleNamespace(
        drift_postclip=None, drift_preclip=0, n_int=3, drift_iref=0,
        sub_continuum=False, sub_mean=True, drift_range=11, drift_hw=5,
        verbose=False, isplots_S4=0, nplots=0)
    measured = drift.spec1D(spectra, meta, LOG, mask=mask)[0]
    np.testing.assert_allclose(measured, shifts, atol=0.02)


def test_limb_darkening_uses_upper_edge_of_each_channel(tmp_path):
    """Gaps between channels should not be included in the average."""
    wave = np.linspace(1, 5, 401)
    np.savetxt(tmp_path/'spam.txt', np.c_[wave, wave])
    meta = SimpleNamespace(wave_low=[1., 2.], wave_hi=[1.2, 2.2], nspecchan=2,
                           spam_file=str(tmp_path/'spam.txt'))
    linear = generate_LD.spam_ld(meta)[0]
    np.testing.assert_allclose(linear[:, 0], [1.1, 2.1])


def test_drift_measurement_does_not_modify_meta():
    """The columns used should be the same for each aperture."""
    x = np.arange(300)
    spectrum = 1e6*(1-0.4*np.exp(-0.5*((x-100)/4)**2))
    meta = SimpleNamespace(
        drift_postclip=100, drift_preclip=0, n_int=3, drift_iref=-1,
        sub_continuum=False, sub_mean=True, drift_range=11, drift_hw=5,
        verbose=False, isplots_S4=0, nplots=0)
    results = [drift.spec1D(np.tile(spectrum, (3, 1)), meta, LOG)[0]
               for _ in range(2)]
    assert meta.drift_postclip == 100
    np.testing.assert_allclose(results[0], 0, atol=1e-3)
    np.testing.assert_array_equal(results[0], results[1])


def _model(name, time, **kwargs):
    """Set up a Stage 5 astrophysical model for one channel."""
    values = dict(rp=0.1, per=3., t0=0., inc=90., a=10., ecc=0., w=90.,
                  fp=1e-3)
    values.update(kwargs)
    params = Parameters(**{k: [v, 'fixed'] for k, v in values.items()})
    return getattr(models, name)(
        parameters=params, time=np.ma.array(time), num_planets=1, log=LOG,
        paramtitles=list(values), compute_ltt=False)


@pytest.mark.parametrize('name', ['BatmanEclipseModel', 'PoetEclipseModel'])
def test_eccentric_eclipse_is_centered_on_t_secondary(name):
    """A fitted eclipse time should also be used for eccentric orbits."""
    time = np.linspace(1., 1.4, 401)
    flux = _model(name, time, inc=89.5, ecc=0.3, w=40.,
                  t_secondary=1.2).eval()
    assert np.mean(time[flux < 5e-4]) == pytest.approx(1.2, abs=2e-3)


@pytest.mark.parametrize('name', ['BatmanEclipseModel', 'PoetEclipseModel'])
def test_eclipse_models_support_edge_on_orbits(name):
    """An inclination of exactly 90 degrees is physical."""
    flux = _model(name, [1., 1.5]).eval()
    np.testing.assert_allclose(flux, [1e-3, 0.], atol=1e-9)


def test_old_fitparams_must_have_the_same_parameters(tmp_path):
    """A single differing parameter should not be accepted."""
    (tmp_path/'S5_lsq_fitparams_ch0.csv').write_text(
        'Parameter,Mean\nrp,0.1\nt0,59000.\n')
    lc = SimpleNamespace(white=False, share=False, channel=0, nchannel=1)
    meta = SimpleNamespace(topdir=str(tmp_path), old_fitparams='.')
    result = fitters.load_old_fitparams(lc, meta, LOG, ['rp', 't0'], 'lsq')
    np.testing.assert_allclose(result, [0.1, 59000.])
    with pytest.raises(AssertionError, match='same fitted parameters'):
        fitters.load_old_fitparams(lc, meta, LOG, ['rp', 'inc'], 'lsq')


def test_narrow_nspecchan_bins_preserve_even_widths():
    """Narrow nspecchan bins should not collapse to zero width by rounding."""
    wave = np.linspace(2.87, 3.72, 1400)
    meta = SimpleNamespace(
        wave_input=None, nspecchan=1000, npixelbins=None, npixelshift=0,
        wave_min=wave[0], wave_max=wave[-1], wave_low=None, wave_hi=None,
        verbose=False)
    meta = s4_genLC.compute_wavelength_bins(meta, wave, LOG)
    widths = meta.wave_hi - meta.wave_low
    counts = np.array([((wave >= lo) & (wave < hi)).sum()
                       for lo, hi in zip(meta.wave_low, meta.wave_hi)])
    assert np.all(widths > 0)
    assert np.all(counts > 0)
    np.testing.assert_allclose(widths, (wave[-1] - wave[0])/1000, rtol=1e-2)


def test_all_emcee_walkers_start_within_every_prior():
    """Walkers outside of a log-uniform prior should be replaced."""
    np.random.seed(0)
    prior1 = np.array([0., np.log(1e-3)])
    prior2 = np.array([1., np.log(1e-2)])
    priortype = np.array(['U', 'LU'])
    pos, nwalkers = fitters.initialize_emcee_walkers(
        SimpleNamespace(run_nwalkers=100, verbose=False), LOG, 2, None,
        np.array([0.5, 1.0005e-3]), prior1, prior2, priortype)
    assert nwalkers == len(pos) > 2
    assert np.all(np.isfinite([
        likelihood.lnprior(p, prior1, prior2, priortype, ['a', 'b'])
        for p in pos]))


def test_scatter_mult_log_uses_channel_specific_errors(monkeypatch):
    """Logged scatter_mult_ch1 ppm should use channel 1 uncertainties."""
    rng = np.random.default_rng(0)
    nint = 20
    time = np.linspace(-0.1, 0.1, nint)
    unc0 = np.full(nint, 1e-4)
    unc1 = np.full(nint, 1e-3)
    flux0 = 1.0 + rng.normal(0, 1e-4, nint)
    flux1 = 1.0 + rng.normal(0, 1e-3, nint)
    longparamlist = [['c0', 'scatter_mult'], ['c0_ch1', 'scatter_mult_ch1']]
    freenames = ['c0', 'c0_ch1', 'scatter_mult', 'scatter_mult_ch1']
    params = Parameters(
        c0=[1.0, 'free', 0.9, 1.1, 'U'],
        c0_ch1=[1.0, 'free', 0.9, 1.1, 'U'],
        scatter_mult=[1.0, 'free', 0.1, 5.0, 'U'],
        scatter_mult_ch1=[1.0, 'free', 0.1, 5.0, 'U'],
    )
    lc = LightCurve(
        time, np.concatenate([flux0, flux1]), channel=0, nchannel=2,
        fitted=2, log=LOG, unc=np.concatenate([unc0, unc1]),
        parameters=params, longparamlist=longparamlist, freenames=freenames,
        share=True, multwhite=False, nints=[nint, nint],
    )
    poly = models.PolynomialModel(
        parameters=params, time=time, nchannel=2, nchannel_fitted=2,
        fitted_channels=[0, 1], multwhite=False, nints=[nint, nint],
        longparamlist=longparamlist, freenames=freenames,
        paramtitles=['c0', 'scatter_mult'],
    )
    comp = models.CompositeModel([poly], parameters=params, time=time,
                                 nchannel=2, nchannel_fitted=2,
                                 fitted_channels=[0, 1], multwhite=False,
                                 nints=[nint, nint],
                                 longparamlist=longparamlist,
                                 freenames=freenames)
    meta = SimpleNamespace(
        nints=[nint, nint], verbose=False, isplots_S5=0,
        lsq_method='Nelder-Mead', lsq_tol=1e-4, lsq_maxiter=500,
        lsq_threshold=None, old_fitparams=None, run_myfuncs=['polynomial'],
        fitted_channels=[0, 1], multwhite=False,
    )
    monkeypatch.setattr(fitters, 'save_fit', lambda *args, **kwargs: None)
    log = RecordingLog()
    fitters.lsqfitter(lc, comp, meta, log)
    ch1_lines = [line for line in log.messages
                 if line.startswith('scatter_mult_ch1:')]
    assert len(ch1_lines) == 1
    ppm = float(ch1_lines[0].split(';')[1].replace('ppm', '').strip())
    assert ppm > 500.0
