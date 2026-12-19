from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import xarray as xr
from astropy.table import Table
from astropy.table import Table as AstropyTable
from tests.unit.helpers import RecordingLog

from eureka.lib.readEPF import Parameters
from eureka.S5_lightcurve_fitting import (fitters, likelihood, models, s5_fit,
                                          s5_meta, utils)
from eureka.S5_lightcurve_fitting.lightcurve import LightCurve
from eureka.S6_planet_spectra import s6_spectra


class _FlatModel(models.Model):
    def __init__(self, parameters=None, freenames=None, values=None):
        super().__init__(parameters=parameters, freenames=freenames)
        self.values = np.ma.array([1.0, 1.0] if values is None else values)
        self.modeltype = 'systematic'

    def eval(self, channel=None, **kwargs):
        return self.values


class _LikelihoodGPModel(models.Model):
    def __init__(self, loglike, **kwargs):
        super().__init__(name='GP', modeltype='GP', **kwargs)
        self.loglike = loglike
        self.received_model_lc = None

    def eval(self, fit, channel=None, **kwargs):
        return np.zeros_like(fit)

    def loglikelihood(self, model_lc):
        self.received_model_lc = np.ma.copy(model_lc)
        return self.loglike


def _params(**values):
    params = Parameters()
    for name, spec in values.items():
        setattr(params, name, spec)
    return params


@pytest.mark.parametrize('law, expected', [
    pytest.param('linear', [[0.1]], id='single-channel-linear'),
    pytest.param('linear', [[0.1], [0.2]], id='multiple-channel-linear'),
    pytest.param('quadratic', [[0.1, 0.2]], id='single-channel-quadratic'),
    pytest.param('quadratic', [[0.1, 0.2], [0.3, 0.4]],
                 id='multiple-channel-quadratic'),
    pytest.param('4-parameter', [[0.1, 0.2, 0.3, 0.4]],
                 id='single-channel-nonlinear'),
])
def test_custom_limb_darkening_file_loads_coefficients_per_channel(
        tmp_path, law, expected):
    """Custom files must preserve channel rows even for one row or column."""
    expected = np.array(expected)
    filename = tmp_path / 'limb_darkening.txt'
    np.savetxt(filename, expected)
    coeffs = s5_fit._load_ld_coeffs(filename)

    nchannel, ncoeffs = expected.shape
    params = _params(limb_dark=(law, 'independent'),
                     **{f'u{n+1}': (0.0, 'fixed') for n in range(ncoeffs)})
    meta = SimpleNamespace(multwhite=False, sharedp=True,
                           wl_groups=[0]*nchannel)
    longparamlist, paramtitles, _, params = s5_fit.make_longparamlist(
        meta, params, nchannel)
    model = models.BatmanTransitModel(
        parameters=params, paramtitles=paramtitles,
        longparamlist=longparamlist, nchannel=nchannel,
        nchannel_fitted=nchannel, fitted_channels=np.arange(nchannel),
        ld_from_S4=False, ld_from_file=True, ld_coeffs=coeffs,
        log=RecordingLog(),
    )

    np.testing.assert_allclose(coeffs, expected)
    for channel in range(nchannel):
        for n in range(ncoeffs):
            index = paramtitles.index(f'u{n+1}')
            param = getattr(model.parameters, longparamlist[channel][index])
            assert param.value == pytest.approx(expected[channel, n])


def test_custom_limb_darkening_file_reports_missing_path(tmp_path):
    filename = tmp_path / 'missing.txt'

    with pytest.raises(Exception, match=f'{filename} could not be found'):
        s5_fit._load_ld_coeffs(filename)


@pytest.mark.parametrize('sampler_class', [
    pytest.param(fitters.NestedSampler, id='static'),
    pytest.param(fitters.DynamicNestedSampler, id='dynamic'),
])
@pytest.mark.parametrize('ndim, expected', [
    (2, ('unif', 'UniformBoundSampler')),
    (15, ('rwalk', 'RWalkSampler')),
    (25, ('rslice', 'RSliceSampler')),
])
def test_dynesty_auto_sampling_name_identifies_resolved_method(
        sampler_class, ndim, expected):
    """Both dynesty 2.x and 3.x must report the resolved auto method."""
    sampler = sampler_class(lambda x: -np.sum(x**2), lambda u: u, ndim,
                            nlive=100, sample='auto',
                            rstate=np.random.default_rng(123))

    name = fitters._get_dynesty_sampling_name(sampler)

    assert name in expected


@pytest.mark.parametrize('method', ['unif', 'rwalk', 'rslice'])
def test_dynesty_sampling_name_preserves_string_method(method):
    """dynesty 2.x static samplers expose the method string directly."""
    sampler = SimpleNamespace(sampling=method)

    assert fitters._get_dynesty_sampling_name(sampler) == method


def _emcee_meta(**kwargs):
    values = dict(spec_hw=5, bg_hw=10, fit_par='params', fit_method=['emcee'],
                  run_myfuncs=[], run_nsteps=10, run_nwalkers=6, run_nburn=2,
                  topdir='.')
    values.update(kwargs)
    meta = SimpleNamespace(**values)
    s5_meta.S5MetaClass.set_defaults(meta)
    return meta


@pytest.mark.parametrize('stretch_scale', [1.5, 2.0, 7.0])
def test_emcee_stretch_scale_configures_sampler_move(
        stretch_scale, monkeypatch):
    meta = _emcee_meta(stretch_scale=stretch_scale)
    meta.ncpu = 1
    meta.isplots_S5 = 0
    monkeypatch.setattr(fitters, 'group_variables',
                        lambda model: ([0, 0], [0, 0], [1, 1], [], []))
    monkeypatch.setattr(fitters, 'initialize_emcee_walkers',
                        lambda *args: (np.zeros((6, 2)), 6))
    monkeypatch.setattr(fitters, 'lnprob', lambda *args: 0)

    class SamplerReached(Exception):
        pass

    def capture_sampler(*args, **kwargs):
        assert isinstance(kwargs['moves'], fitters.emcee.moves.StretchMove)
        assert kwargs['moves'].a == pytest.approx(stretch_scale)
        raise SamplerReached

    monkeypatch.setattr(fitters.emcee, 'EnsembleSampler', capture_sampler)
    with pytest.raises(SamplerReached):
        fitters.emceefitter(SimpleNamespace(freenames=['a', 'b']), None,
                            meta, RecordingLog())


def test_emcee_stretch_scale_defaults_to_two():
    assert _emcee_meta().stretch_scale == 2.0


@pytest.mark.parametrize('stretch_scale', [1.0, 0.5, -2.0, np.nan])
def test_emcee_stretch_scale_rejects_invalid_values(stretch_scale):
    with pytest.raises(ValueError, match='must be greater than 1'):
        _emcee_meta(stretch_scale=stretch_scale)


@pytest.mark.parametrize('fit_method, run_myfuncs', [
    ('[lsq_jax,nuts]', '[starry,poet_pc]'),
    ("['lsq_jax', 'nuts']", "['starry', 'poet_pc']"),
    (['lsq_jax', 'nuts'], ['starry', 'poet_pc']),
])
def test_s5_meta_parses_unquoted_name_lists(fit_method, run_myfuncs):
    """Check that ECF name lists are split into complete names.

    Parameters
    ----------
    fit_method : str or list of str
        The fit_method value read from the ECF.
    run_myfuncs : str or list of str
        The run_myfuncs value read from the ECF.
    """
    meta = _emcee_meta(fit_method=fit_method, run_myfuncs=run_myfuncs)

    assert meta.fit_method == ['lsq_jax', 'nuts']
    assert meta.run_myfuncs == ['starry', 'poet_pc']
    assert 'lsq' not in meta.fit_method


@pytest.mark.parametrize('legacy', [False, True])
def test_emcee_restart_reads_recent_unique_positions_in_bounded_chunks(
        tmp_path, monkeypatch, legacy):
    path = tmp_path / 'S5_emcee_samples_white.h5'
    (tmp_path / 'S5_emcee_fitparams_white.csv').write_text(
        'Parameter\nunused\nx\ny\n')
    x = np.arange(5000, dtype=float)
    x[-1300:] = x[-1300]
    y = 2 * x
    reads = []
    if legacy:
        with h5py.File(path, 'w') as hf:
            hf['samples'] = np.column_stack((np.arange(x.size), x, y))
        original = h5py.Dataset.__getitem__

        def read_legacy(dataset, key):
            if (dataset.name == '/samples' and isinstance(key, tuple) and key
                    and isinstance(key[0], slice)):
                reads.append(key[0])
            return original(dataset, key)

        monkeypatch.setattr(h5py.Dataset, '__getitem__', read_legacy)
    else:
        dataset = xr.Dataset({'y': ('sample', y), 'x': ('sample', x),
                              'unused': ('sample', np.arange(x.size))})
        dataset.to_netcdf(path, engine='h5netcdf')
        original = xr.Dataset.isel

        def read_current(dataset, *args, **kwargs):
            if 'sample' in kwargs:
                reads.append(kwargs['sample'])
            return original(dataset, *args, **kwargs)

        monkeypatch.setattr(xr.Dataset, 'isel', read_current)

    meta = SimpleNamespace(topdir=str(tmp_path), old_chain='', run_nwalkers=4,
                           verbose=False)
    pos, nwalkers = fitters.start_from_oldchain_emcee(
        SimpleNamespace(white=True), meta, RecordingLog(), 2, ['y', 'x'],
        None, None, None, None)

    expected = np.arange(3697, 3701)
    expected_positions = np.column_stack((2 * expected, expected))
    np.testing.assert_array_equal(pos, expected_positions)
    assert nwalkers == 4
    assert pos.flags.owndata
    assert reads[0] == slice(4996, 5000)
    assert all(0 < read.stop - read.start <= 1024 for read in reads)


def test_update_uncertainty_applies_scatter_mult_per_channel():
    """Scatter multipliers should inflate each fitted channel locally."""
    theta = np.array([2.0, 3.0])
    unc = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    freenames = ['scatter_mult', 'scatter_mult_ch1']

    result = likelihood.update_uncertainty(theta, [2, 3], unc, freenames, 2)

    np.testing.assert_allclose(result, [0.2, 0.4, 0.9, 1.2, 1.5])
    np.testing.assert_allclose(unc, [0.1, 0.2, 0.3, 0.4, 0.5])


def test_update_uncertainty_applies_scatter_ppm_per_channel():
    """Scatter-ppm parameters replace uncertainty per fitted channel."""
    theta = np.array([100.0, 250.0])
    unc = np.ones(5)
    freenames = ['scatter_ppm', 'scatter_ppm_ch1']

    result = likelihood.update_uncertainty(theta, [2, 3], unc, freenames, 2)

    np.testing.assert_allclose(result, [100e-6, 100e-6,
                                        250e-6, 250e-6, 250e-6])


def test_lnprior_handles_uniform_log_uniform_normal_and_scatter_bounds():
    """Priors should combine types and enforce positive scatter parameters."""
    theta = np.array([0.5, 10.0, 1.5, 2.0])
    prior1 = np.array([0.0, np.log(1.0), 1.0, 0.0])
    prior2 = np.array([1.0, np.log(100.0), 0.5, 10.0])
    priortype = np.array(['U', 'LU', 'N', 'U'])
    freenames = ['a', 'b', 'c', 'scatter_mult']

    result = likelihood.lnprior(theta, prior1, prior2, priortype, freenames)

    expected_normal = -0.5*(((1.5-1.0)/0.5)**2 + np.log(2*np.pi*0.5**2))
    # The log-uniform density is proportional to 1/theta.
    assert result == pytest.approx(expected_normal - np.log(10.0))
    assert likelihood.lnprior(np.array([1.5, 10, 1.5, 2.0]), prior1, prior2,
                              priortype, freenames) == -np.inf
    assert likelihood.lnprior(np.array([0.5, 0.5, 1.5, 2.0]), prior1, prior2,
                              priortype, freenames) == -np.inf
    assert likelihood.lnprior(np.array([0.5, 10, 1.5, 0.0]), prior1, prior2,
                              priortype, freenames) == -np.inf


def test_lnprior_rejects_unknown_prior_type_and_ptform_transforms():
    """Unknown prior types should fail while valid dynesty transforms agree."""
    with pytest.raises(ValueError, match='PriorType'):
        likelihood.lnprior(np.array([1.0]), np.array([0.0]), np.array([1.0]),
                           np.array(['bad']), ['x'])

    result = likelihood.ptform(np.array([0.25, 0.5, 0.5, 0.5]),
                               np.array([2.0, np.log(1.0), 10.0, 1.0]),
                               np.array([6.0, np.log(100.0), 2.0, 0.5]),
                               np.array(['U', 'LU', 'N', 'LN']))
    np.testing.assert_allclose(result, [3.0, 10.0, 10.0, np.e])


def test_log_priors_match_scipy_densities_and_quantiles():
    """Log-uniform and log-normal priors use natural-log parameters."""
    from scipy import stats

    theta = np.array([0.3, 2.0])
    prior1 = np.array([np.log(0.1), 0.2])
    prior2 = np.array([np.log(10.0), 0.7])
    priortype = np.array(['LU', 'LN'])
    expected = (stats.loguniform(0.1, 10.0).logpdf(theta[0]) +
                np.log(np.log(100.0)) +
                stats.lognorm(0.7, scale=np.exp(0.2)).logpdf(theta[1]))
    assert likelihood.lnprior(theta, prior1, prior2, priortype,
                              ['a', 'b']) == pytest.approx(expected)
    for bad in ([0.3, -2.0], [-0.3, 2.0], [20.0, 2.0]):
        assert likelihood.lnprior(np.array(bad), prior1, prior2, priortype,
                                  ['a', 'b']) == -np.inf

    quantiles = np.array([0.1, 0.8])
    np.testing.assert_allclose(
        likelihood.ptform(quantiles, prior1, prior2, priortype),
        [stats.loguniform(0.1, 10.0).ppf(0.1),
         stats.lognorm(0.7, scale=np.exp(0.2)).ppf(0.8)])


def test_ln_like_and_lnprob_match_manual_gaussian_result():
    """Likelihood should match a hand-computed Gaussian loglike."""
    params = _params(c0=(1.0, 'free', 0.0, 2.0, 'U'))
    component = _FlatModel(parameters=params, freenames=['c0'],
                           values=np.array([1.0, 1.0]))
    model = models.CompositeModel([component], parameters=params)
    model.freenames = ['c0']
    model.time = np.array([0.0, 1.0])
    lc = SimpleNamespace(flux=np.array([1.1, 0.9]), unc=np.array([0.1, 0.2]),
                         nints=[2], nchannel_fitted=1)

    result = likelihood.ln_like(np.array([1.0]), lc, model, ['c0'])

    residuals = lc.flux - np.array([1.0, 1.0])
    expected = -0.5*np.sum((residuals/lc.unc_fit)**2 +
                           np.log(2*np.pi*lc.unc_fit**2))
    assert result == pytest.approx(expected)
    assert likelihood.lnprob(np.array([1.0]), lc, model, np.array([0.0]),
                             np.array([2.0]), np.array(['U']),
                             ['c0']) == pytest.approx(expected)
    assert likelihood.lnprob(np.array([3.0]), lc, model, np.array([0.0]),
                             np.array([2.0]), np.array(['U']),
                             ['c0']) == -np.inf


def test_ln_like_gp_branch_sums_component_loglikelihoods():
    """GP likelihoods should be delegated to and summed over GP components."""
    params = _params(c0=(1.0, 'free', 0.0, 2.0, 'U'))
    systematic = _FlatModel(parameters=params, freenames=['c0'],
                            values=np.array([1.0, 1.0]))
    gp1 = _LikelihoodGPModel(3.0)
    gp2 = _LikelihoodGPModel(-0.5)
    model = models.CompositeModel([systematic, gp1, gp2], parameters=params)
    model.freenames = ['c0']
    model.time = np.array([0.0, 1.0])
    lc = SimpleNamespace(flux=np.array([1.1, 0.9]), unc=np.array([0.1, 0.2]),
                         nints=[2], nchannel_fitted=1)

    result = likelihood.ln_like(np.array([1.0]), lc, model, ['c0'])

    assert result == pytest.approx(2.5)
    np.testing.assert_allclose(gp1.received_model_lc, [1.0, 1.0])
    np.testing.assert_allclose(gp2.received_model_lc, [1.0, 1.0])


def test_compute_reduced_chi_squared_uses_unmasked_points_and_logs():
    """Reduced chi-squared should count only unmasked flux samples."""
    lc = SimpleNamespace(flux=np.ma.array([1.1, 0.9, 2.0],
                                          mask=[False, False, True]),
                         unc_fit=np.array([0.1, 0.2, 0.3]))
    model = SimpleNamespace(eval=lambda incl_GP=False:
                            np.ma.array([1.0, 1.0, 1.0]))
    log = RecordingLog()
    meta = SimpleNamespace(verbose=True)

    result = likelihood.computeRedChiSq(lc, log, model, meta, ['c0'])

    expected = ((0.1/0.1)**2 + (-0.1/0.2)**2)/(2-1)
    assert result == pytest.approx(expected)
    assert 'Reduced Chi-squared' in log.messages[0]


def test_compute_rms_returns_expected_bin_statistics():
    data = np.array([1.0, -1.0, 1.0, -1.0])

    rms, stderr, binsz, rmserr = likelihood.computeRMS(
        data, maxnbins=2, isrmserr=True
    )

    np.testing.assert_array_equal(binsz, [1, 2])
    np.testing.assert_allclose(rms, [1.0, 0.0])
    assert stderr[0] == pytest.approx(np.std(data)/np.sqrt(1)*np.sqrt(4/3))
    np.testing.assert_allclose(rmserr, [1/np.sqrt(8), 0.0])


def test_make_longparamlist_clones_channel_params_and_sorts_freenames():
    """Parameter expansion should clone channel-local fits in order."""
    params = _params(c0=(1.0, 'free'), per=(3.0, 'shared'),
                     inc=(89.0, 'fixed'), limb_dark=('uniform',
                                                     'independent'))
    meta = SimpleNamespace(multwhite=False, sharedp=True, wl_groups=[0, 0])

    longparamlist, paramtitles, freenames, updated = (
        s5_fit.make_longparamlist(meta, params, chanrng=2)
    )

    assert longparamlist == [
        ['time_offset', 'c0', 'per', 'inc', 'limb_dark'],
        ['time_offset', 'c0_ch1', 'per', 'inc_ch1', 'limb_dark'],
    ]
    assert paramtitles == ['time_offset', 'c0', 'per', 'inc', 'limb_dark']
    assert freenames == ['c0', 'c0_ch1', 'per']
    assert updated.c0_ch1.values == ['c0_ch1', 1.0, 'free']
    assert updated.inc_ch1.values == ['inc_ch1', 89.0, 'fixed']


def test_make_longparamlist_prefers_wavelength_groups_and_requires_base():
    """Wavelength-group parameters need a base channel and take precedence."""
    params = _params(c0=(1.0, 'free'), c0_wl2=(2.0, 'free'))
    meta = SimpleNamespace(multwhite=False, sharedp=True, wl_groups=[0, 2])

    longparamlist, _, freenames, _ = s5_fit.make_longparamlist(
        meta, params, chanrng=2
    )

    assert longparamlist == [['time_offset', 'c0'],
                             ['time_offset', 'c0_wl2']]
    assert freenames == ['c0', 'c0_wl2']

    missing_base = _params(depth_wl2=(0.1, 'free'))
    with pytest.raises(AssertionError, match='required for wl=0'):
        s5_fit.make_longparamlist(meta, missing_base, chanrng=2)


def test_group_variables_extracts_priors_and_independent_values():
    """Fitter setup should separate free and independent values."""
    params = _params(c0=(1.0, 'free', 0.0, 2.0, 'U'),
                     per=(3.0, 'fixed'),
                     depth=(0.1, 'shared', -1.0, 1.0, 'N'),
                     limb_dark=('uniform', 'independent'))
    component = _FlatModel(parameters=params, freenames=['c0', 'depth'])
    model = models.CompositeModel([component])
    model.freenames = ['c0', 'depth']

    freepars, prior1, prior2, priortype, indep_vars = (
        fitters.group_variables(model)
    )

    np.testing.assert_allclose(freepars, [1.0, 0.1])
    np.testing.assert_allclose(prior1, [0.0, -1.0])
    np.testing.assert_allclose(prior2, [2.0, 1.0])
    np.testing.assert_array_equal(priortype, ['U', 'N'])
    assert indep_vars['per'] == 3.0
    assert indep_vars['limb_dark'] == 'uniform'


def test_lightcurve_initialization_validates_shapes_and_scatter_mult():
    """LightCurve construction validates shapes and pre-inflates errors."""
    params = _params(scatter_mult=(2.0, 'free'),
                     scatter_mult_ch1=(3.0, 'free'))
    log = RecordingLog()

    lc = LightCurve(time=np.arange(5), flux=np.ones(5), channel=0,
                    nchannel=2, log=log, longparamlist=[[], []],
                    parameters=params,
                    freenames=['scatter_mult', 'scatter_mult_ch1'],
                    unc=np.full(5, 0.1), multwhite=True, nints=[2, 3])

    assert lc.nchannel_fitted == 2
    np.testing.assert_allclose(lc.unc_fit, [0.2, 0.2, 0.3, 0.3, 0.3])

    with pytest.raises(ValueError, match='Time and flux'):
        LightCurve(time=np.arange(2), flux=np.ones(3), channel=0, nchannel=1,
                   log=log, longparamlist=[[]], parameters=Parameters(),
                   freenames=[], unc=np.ones(2))


def test_lightcurve_fit_selects_fitter_and_rejects_unknown(monkeypatch):
    """Fit dispatch should call requested and reject invalid fitters."""
    lc = LightCurve(time=np.arange(2), flux=np.ones(2), channel=0, nchannel=1,
                    log=RecordingLog(), longparamlist=[[]],
                    parameters=Parameters(), freenames=[], unc=np.ones(2))
    model = SimpleNamespace()
    meta = SimpleNamespace()
    fit_result = SimpleNamespace(name='fit-result')

    monkeypatch.setattr(fitters, 'lsqfitter',
                        lambda *args, **kwargs: fit_result)

    lc.fit(model, meta, RecordingLog(), fitter='lsq')
    assert lc.results[0].name == 'fit-result'

    with pytest.raises(ValueError, match='not a valid fitter'):
        lc.fit(model, meta, RecordingLog(), fitter='bogus')


def test_initialize_emcee_walkers_stays_within_uniform_and_log_priors():
    """emcee walkers should start inside uniform and log-uniform bounds."""
    np.random.seed(1234)
    meta = SimpleNamespace(run_nwalkers=12, verbose=False)
    freepars = np.array([0.5, 10.0, 1.0])
    prior1 = np.array([0.0, np.log(1.0), 1.0])
    prior2 = np.array([1.0, np.log(100.0), 0.1])
    priortype = np.array(['U', 'LU', 'N'])

    pos, nwalkers = fitters.initialize_emcee_walkers(
        meta, RecordingLog(), ndim=3, lsq_sol=None, freepars=freepars.copy(),
        prior1=prior1, prior2=prior2, priortype=priortype
    )

    assert nwalkers == 12
    assert pos.shape == (12, 3)
    assert np.all((pos[:, 0] >= 0.0) & (pos[:, 0] <= 1.0))
    assert np.all((np.log(pos[:, 1]) >= np.log(1.0)) &
                  (np.log(pos[:, 1]) <= np.log(100.0)))
    assert np.all(pos[:, 1] > 0)


def test_initialize_emcee_walkers_keeps_log_normal_parameters_positive():
    """Log-normal walkers are perturbed multiplicatively around the start."""
    np.random.seed(1234)
    meta = SimpleNamespace(run_nwalkers=200, verbose=False)
    pos, nwalkers = fitters.initialize_emcee_walkers(
        meta, RecordingLog(), ndim=2, lsq_sol=None,
        freepars=np.array([0.5, 1e-3]), prior1=np.array([0.0, -7.0]),
        prior2=np.array([1.0, 30.0]), priortype=np.array(['U', 'LN']))
    assert nwalkers == 200
    assert np.all(pos[:, 1] > 0)
    with pytest.raises(ValueError, match='positive'):
        fitters.initialize_emcee_walkers(
            meta, RecordingLog(), ndim=1, lsq_sol=None,
            freepars=np.array([-1.0]), prior1=np.array([0.0]),
            prior2=np.array([1.0]), priortype=np.array(['LN']))


@pytest.mark.parametrize('uniform_start, log_uniform_start', [
    pytest.param(-2.0, 2.0, id='both-lower'),
    pytest.param(4.0, 32.0, id='both-upper'),
    pytest.param(-2.0, 32.0, id='uniform-lower-log-upper'),
    pytest.param(4.0, 2.0, id='uniform-upper-log-lower'),
])
@pytest.mark.parametrize('order', [
    pytest.param([0, 1, 2, 3, 4], id='interleaved'),
    pytest.param([4, 2, 0, 3, 1], id='reordered'),
])
def test_initialize_emcee_walkers_moves_boundary_start_to_midpoint(
        monkeypatch, uniform_start, log_uniform_start, order):
    """Recover boundary starts without changing unrelated starting values."""
    rng = np.random.RandomState(4321)
    monkeypatch.setattr(fitters.np.random, 'randn', rng.randn)
    meta = SimpleNamespace(run_nwalkers=12, verbose=False)
    # Interior U/LU values and a normal prior expose parameter-indexing errors.
    freepars = np.array([7.0, uniform_start, log_uniform_start,
                         3.0, 4.0])[order]
    prior1 = np.array([7.0, -2.0, np.log(2.0), -1.0, np.log(1.0)])[order]
    prior2 = np.array([0.2, 4.0, np.log(32.0), 5.0, np.log(8.0)])[order]
    priortype = np.array(['N', 'U', 'LU', 'U', 'LU'])[order]
    initial = freepars.copy()
    unchanged = np.array([True, False, False, True, True])[order]
    # LU stores log bounds but uses their arithmetic midpoint in linear space.
    expected = np.array([7.0, 1.0, 17.0, 3.0, 4.0])[order]

    pos, nwalkers = fitters.initialize_emcee_walkers(
        meta, RecordingLog(), ndim=5, lsq_sol=None, freepars=freepars,
        prior1=prior1, prior2=prior2, priortype=priortype
    )

    assert nwalkers == meta.run_nwalkers
    assert pos.shape == (nwalkers, 5)
    assert np.all(np.isfinite(pos))
    np.testing.assert_allclose(freepars, expected)
    np.testing.assert_array_equal(freepars[unchanged], initial[unchanged])
    uniform = priortype == 'U'
    log_uniform = priortype == 'LU'
    assert np.all(pos[:, uniform] >= prior1[uniform])
    assert np.all(pos[:, uniform] <= prior2[uniform])
    assert np.all(pos[:, log_uniform] > 0)
    assert np.all(np.log(pos[:, log_uniform]) >= prior1[log_uniform])
    assert np.all(np.log(pos[:, log_uniform]) <= prior2[log_uniform])


def test_save_fit_writes_fitparams_and_stage5_table(monkeypatch, tmp_path):
    """Fit saving should write parameters and S5 table arrays."""
    params = _params(c0=(1.0, 'free', 0.0, 2.0, 'U'))
    component = _FlatModel(parameters=params, freenames=['c0'],
                           values=np.array([1.0, 1.0]))
    model = models.CompositeModel([component], parameters=params)
    model.time = np.array([0.0, 1.0])
    lc = SimpleNamespace(white=False, share=False, channel=1, nchannel=10,
                         fitted_channels=np.array([1]),
                         time=np.array([0.0, 1.0]),
                         flux=np.array([1.1, 0.9]),
                         unc_fit=np.array([0.1, 0.2]))
    meta = SimpleNamespace(outputdir=str(tmp_path)+'/', expand=1, spec_hw=3,
                           bg_hw=7, eventlabel='evt',
                           wave_low=np.array([1.0, 2.0]),
                           wave_hi=np.array([1.5, 2.5]),
                           multwhite=True, nints=[2])
    captured = {}

    def fake_savetable(filename, meta_arg, time, wavelength, bin_width,
                       lcdata, lcerr, individual_models, model_lc,
                       residuals):
        captured['filename'] = filename
        captured['time'] = np.array(time)
        captured['wavelength'] = np.array(wavelength)
        captured['bin_width'] = np.array(bin_width)
        captured['lcdata'] = np.array(lcdata)
        captured['lcerr'] = np.array(lcerr)
        captured['individual_models'] = individual_models
        captured['model_lc'] = np.array(model_lc)
        captured['residuals'] = np.array(residuals)

    monkeypatch.setattr(fitters.astropytable, 'savetable_S5',
                        fake_savetable)
    results = AstropyTable({'Parameter': ['c0'], 'Mean': [1.0]})

    fitters.save_fit(meta, lc, model, 'lsq', results, ['c0'])

    fitparams = tmp_path/'S5_lsq_fitparams_ch01.csv'
    assert fitparams.exists()
    assert meta.tab_filename_s5.endswith('S5_evt_ap3_bg7_Table_Save_ch01.txt')
    assert captured['filename'] == meta.tab_filename_s5
    np.testing.assert_allclose(captured['wavelength'], [2.25])
    np.testing.assert_allclose(captured['bin_width'], [0.25])
    np.testing.assert_allclose(captured['model_lc'], [1.0, 1.0])
    np.testing.assert_allclose(captured['residuals'], [0.1, -0.1])


@pytest.mark.parametrize('shared', [False, True])
@pytest.mark.parametrize('fitter', ['lsq_jax', 'optimistix', 'exoplanet'])
def test_stage6_reads_saved_point_estimates(tmp_path, shared, fitter):
    """Round-trip Stage 5 point estimates through Stage 6 spectrum loaders.

    Check the direct parameter and dayside-flux products, including the
    absence of posterior uncertainties and upper limits.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the Stage 5 files.
    shared : bool
        Whether the channels are stored in one shared fit or in separate files.
    fitter : str
        Name used in the saved point-estimate filenames.
    """
    directory = str(tmp_path) + '/'
    time = np.arange(3.)
    expected = np.array([-0.01, 0.02])
    meta = SimpleNamespace(
        inputdir=directory, outputdir=directory, expand=1, spec_hw=3, bg_hw=7,
        eventlabel='evt', wave_low=np.array([1., 2.]), multwhite=False,
        wave_hi=np.array([1.5, 2.5]), nspecchan=2, sharedp=shared,
        y_param_basic='fp', y_param='fp', planetNumber=0, channelNumber=0)
    groups = [[0, 1]] if shared else [[0], [1]]
    for channels in groups:
        names = ['fp', 'fp_ch1'] if shared else ['fp']
        flux = np.ones(len(time) * len(channels))
        component = _FlatModel(values=flux)
        model = models.CompositeModel(
            [component], time=time, nchannel_fitted=len(channels),
            fitted_channels=channels, parameters=_params(per=(2.5, 'fixed')))
        lc = SimpleNamespace(
            white=False, share=shared, channel=channels[0], nchannel=2,
            fitted_channels=channels, time=time, flux=flux, unc_fit=0.1*flux)
        results = Table({'Parameter': names, 'Mean': expected[channels]})
        fitters.save_fit(meta, lc, model, fitter, results, names)

    methods = f'[{fitter}]' if shared else [fitter]
    log = RecordingLog()
    parse = (s6_spectra.parse_s5_saves if shared
             else s6_spectra.parse_unshared_saves)
    meta = parse(meta, log, methods)
    np.testing.assert_allclose(meta.spectrum_median, expected)
    assert np.isnan(meta.spectrum_err).all()
    np.testing.assert_allclose(
        s6_spectra.load_s5_saves(meta, log, methods), expected[:, None])
    meta = s6_spectra.compute_fp(meta, log, methods)
    np.testing.assert_allclose(meta.spectrum_median, expected)
    assert np.isnan(meta.spectrum_err).all()
    assert np.isnan(meta.upper_limits_3sig).all()
    assert not meta.upper_limits_bool.any()
    meta.y_param = 'per'
    np.testing.assert_allclose(
        s6_spectra.load_s5_saves(meta, log, methods), [[2.5], [2.5]])


def test_utils_rebin_spec_preserves_integrated_flux_for_constant_spectrum():
    """Rebinning should preserve flux for a constant spectrum."""
    wave = np.linspace(1.0, 5.0, 5)
    flux = np.ones_like(wave)
    wavnew = np.array([1.5, 2.5, 3.5, 4.5])

    rebinned = utils.rebin_spec((wave, flux), wavnew, oversamp=100)

    np.testing.assert_allclose(rebinned, np.ones(4), rtol=2e-2)


def test_utils_filter_table_numeric_string_and_wildcard_filters():
    """Table filtering should handle numeric ranges and wildcard names."""
    table = Table({'Teff': [1000, 1500, 2000],
                   'name': ['WASP-1', 'HAT-2', 'WASP-3']})

    filtered = utils.filter_table(table, Teff=('>1200', '<=2000'),
                                  name='WASP*')

    assert list(filtered['name']) == ['WASP-3']
    with pytest.raises(KeyError):
        utils.filter_table(table, missing='==1')
    with pytest.raises(ValueError):
        utils.filter_table(table, Teff=['!1000'])


def test_utils_find_closest_returns_indices_or_values_and_outside_none():
    """Grid-neighbor lookup should support indices, values, and misses."""
    axis = np.array([0.0, 1.0, 2.0, 3.0])

    assert [arr.tolist() for arr in utils.find_closest(axis, 1.4, n=1)] == [
        [1, 2]
    ]
    assert [arr.tolist() for arr in utils.find_closest(axis, 1.4, n=1,
                                                       values=True)] == [
        [1.0, 2.0]
    ]
    assert utils.find_closest(axis, 9.0) is None


def test_utils_calc_zoom_color_gen_and_target_url():
    assert utils.calc_zoom(4, np.array([1.0, 2.0, 3.0])) == pytest.approx(2.0)
    colors = utils.color_gen(['#111111', '#222222'])
    assert [next(colors), next(colors), next(colors)] == [
        '#111111', '#222222', '#111111'
    ]
    assert utils.build_target_url('WASP 12 b').endswith('WASP%2012%20b/'
                                                        'properties/')
