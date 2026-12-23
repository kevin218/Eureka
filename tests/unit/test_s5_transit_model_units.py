import warnings
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import pytest
from tests.unit.s5_model_helpers import (_params, _transit_model,
                                         _transit_params)

from eureka.lib.readEPF import Parameters
from eureka.S5_lightcurve_fitting import fitters, models
from eureka.S5_lightcurve_fitting.models.AstroModel import (PlanetParams,
                                                            get_ecl_midpt)
from eureka.S5_lightcurve_fitting.models.BatmanModels import \
    _overlap_on_stellar_disk


def _simultaneous_transit_params():
    """Build parameters for two planets with a common mid-transit time.

    Returns
    -------
    Parameters
        Circular transit setup with planet radii of 0.10 and 0.15 stellar
        radii and impact parameters of 0.1 and 0.6, respectively.
    """
    params = _transit_params()
    params.rp.value = 0.10
    params.rp_pl1 = 0.15, 'free'
    params.inc.value = np.degrees(np.arccos(0.1 / params.a.value))
    params.inc_pl1 = np.degrees(np.arccos(0.6 / params.a.value)), 'free'
    for name in ('a', 'per', 't0', 'ecc', 'w'):
        setattr(params, f'{name}_pl1', (getattr(params, name).value, 'free'))
    return params


def _three_planet_transit_params():
    """Add a smaller planet that follows the second planet's orbit.

    Returns
    -------
    Parameters
        Three-planet setup with planet 2 initially inside planet 1's
        projected silhouette at transit.
    """
    params = _simultaneous_transit_params()
    params.rp_pl2 = 0.08, 'fixed'
    for name in ('a', 'per', 't0', 'ecc', 'w', 'inc'):
        value = getattr(params, f'{name}_pl1').value
        setattr(params, f'{name}_pl2', (value, 'fixed'))
    return params


def _count_overlap_warnings(model):
    """Count silhouette-overlap warnings from one model evaluation.

    Parameters
    ----------
    model : CompositeModel
        Stage 5 model containing a multi-planet Batman transit component.

    Returns
    -------
    int
        Number of emitted warnings about overlapping silhouettes.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.eval()
    return sum('overlapping silhouettes' in str(item.message)
               for item in caught)


def test_batman_transit_model_zero_radius_is_unity():
    params = _params(limb_dark='uniform', rp=0.0, per=2.0, t0=0.0,
                     inc=89.0, a=10.0, ecc=0.0, w=90.0)
    model = models.BatmanTransitModel(parameters=params,
                                      paramtitles=list(params.dict.keys()),
                                      num_planets=1, ld_from_S4=False,
                                      ld_from_file=False)
    model.time = np.array([-0.1, 0.0, 0.1])

    result = model.eval()

    np.testing.assert_allclose(result, np.ones(3))


@pytest.mark.parametrize('model_class', [
    pytest.param(models.BatmanTransitModel, id='batman'),
    pytest.param(models.CatwomanTransitModel, id='catwoman'),
    pytest.param(models.HarmonicaTransitModel, id='harmonica'),
    pytest.param(models.PoetTransitModel, id='poet'),
])
def test_simultaneous_transits_add_blocked_flux(model_class):
    """Verify that planets on disjoint chords add their blocked flux.

    Parameters
    ----------
    model_class : type
        Batman, Catwoman, Harmonica, or POET transit model to exercise on a
        uniform stellar disk.
    """
    params = _simultaneous_transit_params()
    params.u1.value = params.u2.value = 0.0
    time = np.array([-0.12, 0.0, 0.12])
    kwargs = {}
    if model_class is models.CatwomanTransitModel:
        params.rp2 = params.rp.value, 'free'
        params.rp2_pl1 = params.rp_pl1.value, 'free'
        params.phi = 90.0, 'free'
        kwargs = dict(longparamlist=[list(params.dict.keys())],
                      max_err=0.001, fac=0.001)
    model = model_class(parameters=params, paramtitles=list(params.dict),
                        time=time, num_planets=2, **kwargs)

    # At mid-transit both full silhouettes are on the uniform stellar disk.
    np.testing.assert_allclose(model.eval(pid=0), [1, 1 - 0.10**2, 1],
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(model.eval(pid=1), [1, 1 - 0.15**2, 1],
                               atol=1e-7, rtol=0)
    np.testing.assert_allclose(model.eval(), [1, 1 - 0.10**2 - 0.15**2, 1],
                               atol=1e-7, rtol=0)


@pytest.mark.parametrize('epf_values, expected', [
    pytest.param('', 1, id='default-aligned-orbits'),
    pytest.param('dOmega_pl2 180 fixed\n', 0, id='opposite-chords'),
    pytest.param('dOmega_pl1 45 fixed\ndOmega_pl2 45 fixed\n', 1,
                 id='equal-nonzero-offsets'),
    pytest.param('t0_pl2 1.5 fixed\n', 0, id='planet-behind-star'),
])
def test_batman_warns_once_for_any_overlapping_pair(tmp_path, epf_values,
                                                    expected):
    """Check the warning count over repeated evaluations of three planets.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest directory for the generated EPF.
    epf_values : str
        Lines setting relative nodes or changing the third transit epoch.
    expected : int
        Expected number of warnings across all evaluations.
    """
    # Only planets 1 and 2 can overlap. Planet 0 is on a separate chord.
    params = _three_planet_transit_params()
    epf = tmp_path / 'orbits.epf'
    epf.write_text(''.join(f'{name} {value} {ptype}\n'
                           for name, (value, ptype, *_) in params.dict.items())
                   + epf_values)
    params = Parameters(str(tmp_path), epf.name)
    model = models.BatmanTransitModel(parameters=params, num_planets=3,
                                      time=np.array([-0.12, 0., 0.12]))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        separate = [model.eval(pid=pid) for pid in range(3)]
        assert not caught
        np.testing.assert_allclose(model.eval(), sum(separate) - 2)
        model.eval()

    assert len(caught) == expected
    if expected:
        assert 'Planets 1 and 2' in str(caught[0].message)


@pytest.mark.parametrize('first, second, radius, expected', [
    pytest.param(-0.125, 0.125, 0.125, False, id='tangent-silhouettes'),
    pytest.param(1.22+0.27j, 1.22-0.27j, 0.3, False, id='overlap-off-star'),
    pytest.param(1.10+0.27j, 1.10-0.27j, 0.3, True, id='overlap-across-limb'),
])
def test_overlap_counts_only_positive_area_on_stellar_disk(first, second,
                                                          radius, expected):
    """Check the overlap decision at tangency and across the stellar limb.

    Parameters
    ----------
    first, second : complex
        Projected silhouette centers in stellar radii.
    radius : float
        Radius shared by both planets in stellar radii.
    expected : bool
        Whether the pair shares positive area on the unit stellar disk.
    """
    assert _overlap_on_stellar_disk(np.array([first]), radius,
                                   np.array([second]), radius) is expected


def test_parallel_batman_overlap_warns_once_across_workers_and_parent(
        monkeypatch):
    """Check that workers and the parent emit one warning for a whole fit.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture that selects the spawn context for the worker pool and the
        warning flag.
    """
    context = get_context('spawn')
    monkeypatch.setattr(fitters, 'Pool', context.Pool)
    monkeypatch.setattr(fitters, 'Value', context.Value)
    params = _three_planet_transit_params()
    kwargs = dict(parameters=params, num_planets=3,
                  time=np.array([-0.12, 0., 0.12]))
    transit = models.BatmanTransitModel(**kwargs)
    astro = models.AstroModel(components=[transit], **kwargs)
    model = models.CompositeModel([astro], **kwargs)

    with fitters._sampling_pool(SimpleNamespace(ncpu=2), model) as pool:
        # Each task receives a freshly unpickled model.
        counts = pool.map(_count_overlap_warnings, [model] * 8, chunksize=1)
        assert sum(counts) == 1
    assert _count_overlap_warnings(model) == 0


def test_batman_transit_model_invalid_geometry_returns_penalty():
    """Invalid transit geometry should return penalties rather than crash."""
    params = _params(limb_dark='uniform', rp=0.1, per=2.0, t0=0.0,
                     inc=95.0, a=10.0, ecc=0.0, w=90.0)
    model = models.BatmanTransitModel(parameters=params,
                                      paramtitles=list(params.dict.keys()),
                                      num_planets=1, ld_from_S4=False,
                                      ld_from_file=False)
    model.time = np.array([0.0, 0.1])

    result = model.eval()

    np.testing.assert_allclose(result, [1e6, 1e6])


@pytest.mark.parametrize('model_class', [
    pytest.param(models.BatmanTransitModel, id='batman'),
    pytest.param(models.CatwomanTransitModel, id='catwoman'),
    pytest.param(models.HarmonicaTransitModel, id='harmonica'),
])
@pytest.mark.parametrize('orbital_parameters', [
    pytest.param({'ecc': -0.1, 'w': 45.0}, id='negative-eccentricity'),
    pytest.param({'ecc': 1.0, 'w': 45.0}, id='parabolic-orbit'),
    pytest.param({'ecc': 1.2, 'w': 45.0}, id='hyperbolic-orbit'),
    pytest.param({'ecc': np.nan, 'w': 45.0}, id='nan-eccentricity'),
    pytest.param({'ecc': np.inf, 'w': 45.0}, id='infinite-eccentricity'),
    pytest.param({'ecosw': 0.6, 'esinw': 0.8}, id='parabolic-components'),
    pytest.param({'ecosw': 0.8, 'esinw': 0.8}, id='hyperbolic-components'),
    pytest.param({'ecosw': -0.8, 'esinw': -0.8},
                 id='negative-hyperbolic-components'),
])
def test_transit_models_reject_nonelliptical_orbits(
        monkeypatch, model_class, orbital_parameters):
    """Reject invalid eccentricities before invoking any transit backend."""
    time = np.linspace(-0.02, 0.02, 5)
    params = _params(limb_dark='quadratic', u1=0.1, u2=0.2, rp=0.08,
                     per=3.0, t0=0.0, inc=88.5, a=12.0,
                     **orbital_parameters)
    kwargs = {}
    if model_class is models.CatwomanTransitModel:
        params.rp2 = 0.08, 'free'
        params.phi = 90.0, 'free'
        kwargs = dict(longparamlist=[list(params.dict.keys())],
                      max_err=0.001, fac=0.001)
    model = model_class(
        parameters=params, paramtitles=list(params.dict.keys()),
        num_planets=1, ld_from_S4=False, ld_from_file=False, **kwargs
    )
    model.time = time

    def unexpected_backend(*args, **kwargs):
        pytest.fail('Invalid eccentricity reached the transit backend')

    monkeypatch.setattr(model, 'transit_model', unexpected_backend)

    result = model.eval()

    assert not np.any(np.ma.getmaskarray(result))
    np.testing.assert_array_equal(result, np.full(time.shape, 1e6))


def test_batman_eclipse_model_zero_planet_flux_is_zero():
    params = _params(limb_dark='uniform', rp=0.1, fp=0.0, per=2.0, t0=0.0,
                     t_secondary=1.0, inc=89.0, a=10.0, ecc=0.0, w=90.0)
    log = SimpleNamespace(writelog=lambda *args, **kwargs: None)
    model = models.BatmanEclipseModel(parameters=params,
                                      paramtitles=list(params.dict.keys()),
                                      num_planets=1, compute_ltt=False,
                                      log=log)
    model.time = np.array([0.9, 1.0, 1.1])

    result = model.eval()

    np.testing.assert_allclose(result, np.zeros(3))


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.03, 45.0),
    (0.05, 135.0),
])
def test_poet_eclipse_model_matches_batman_for_eccentric_orbits(ecc, w):
    """Benchmark POET eclipse geometry against batman, including small ecc."""
    params = _params(limb_dark='uniform', rp=0.08, fp=0.01, per=3.0,
                     t0=0.0, inc=88.5, a=12.0, ecc=ecc, w=w)
    log = SimpleNamespace(writelog=lambda *args, **kwargs: None)
    ref_model = models.BatmanTransitModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        num_planets=1, ld_from_S4=False, ld_from_file=False
    )
    t_secondary = get_ecl_midpt(PlanetParams(ref_model))
    time = np.linspace(t_secondary-0.12, t_secondary+0.12, 61)
    batman = models.BatmanEclipseModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        num_planets=1, compute_ltt=False, log=log
    )
    poet = models.PoetEclipseModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        longparamlist=[list(params.dict.keys())],
        num_planets=1, compute_ltt=False, log=log
    )
    batman.time = time
    poet.time = time

    np.testing.assert_allclose(poet.eval(), batman.eval(), atol=1e-10, rtol=0)


def test_astro_model_combines_stellar_transit_eclipse_and_phase_components():
    """AstroModel combines components with Eureka flux convention."""
    class Component:
        def __init__(self, name, values):
            self.name = name
            self.values = np.ma.array(values)

        def eval(self, channel=None, pid=None, **kwargs):
            return self.values

    stellar = Component('stellar ramp', [2.0, 3.0])
    transit = Component('transit', [0.9, 0.8])
    eclipse = Component('eclipse', [0.1, 0.2])
    phase = Component('phase curve', [1.5, 2.0])
    model = models.AstroModel([stellar, transit, eclipse, phase],
                              num_planets=1)
    model.time = np.array([0.0, 1.0])

    result = model.eval()

    expected = np.array([2.0, 3.0])*np.array([0.9, 0.8])
    expected += np.array([0.1, 0.2])*np.array([1.5, 2.0])
    np.testing.assert_allclose(result, expected)


def test_gp_model_normalizes_kernel_inputs_and_masks_zero_residual_output():
    """GP inputs should normalize consistently and preserve masked samples."""
    params = _params(A=np.log(4.0), m=np.log(2.0))
    lc = SimpleNamespace(flux=np.ones(4), unc=np.full(4, 0.1),
                         unc_fit=np.full(4, 0.1))
    model = models.GPModel(['Matern32'], ['time'], lc,
                           gp_code_name='celerite', parameters=params,
                           normalize=True)
    model.time = np.ma.array([0.0, 1.0, 2.0, 3.0],
                             mask=[False, False, True, False])

    model.setup_inputs()
    result = model.eval(np.ones(4))

    expected_inputs = (model.time-model.time.mean())/model.time.std()
    np.testing.assert_allclose(model.kernel_inputs[0][0], expected_inputs)
    np.testing.assert_allclose(result[~result.mask], 0.0, atol=1e-12)
    np.testing.assert_array_equal(np.ma.getmaskarray(result),
                                  [False, False, True, False])


def test_gp_model_rejects_unsupported_celerite_kernel_configuration():
    """Unsupported celerite kernels should fail before sampler execution."""
    lc = SimpleNamespace(flux=np.ones(3), unc=np.full(3, 0.1),
                         unc_fit=np.full(3, 0.1))

    with pytest.raises(AssertionError, match='single kernel'):
        models.GPModel(['Matern32', 'Matern32'], ['time'], lc,
                       gp_code_name='celerite')

    with pytest.raises(AssertionError, match='supports only'):
        models.GPModel(['ExpSquared'], ['time'], lc, gp_code_name='celerite')


def test_gp_model_loglikelihood_is_finite_for_simple_celerite_case():
    params = _params(A=np.log(0.01), m=np.log(1.0))
    lc = SimpleNamespace(flux=np.array([1.0, 1.01, 0.99, 1.0]),
                         unc=np.full(4, 0.1), unc_fit=np.full(4, 0.1))
    model = models.GPModel(['Matern32'], ['time'], lc,
                           gp_code_name='celerite', parameters=params)
    model.time = np.array([0.0, 1.0, 2.0, 3.0])

    loglike = model.loglikelihood(np.ones(4))

    assert np.isfinite(loglike)


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.03, 45.0),
    (0.05, 135.0),
    (0.08, -60.0),
])
def test_poet_transit_model_matches_batman_for_eccentric_orbits(ecc, w):
    """Benchmark POET transits against batman geometry conventions."""
    time = np.linspace(-0.12, 0.12, 61)
    params = _transit_params(ecc=ecc, w=w)

    batman_lc = _transit_model(models.BatmanTransitModel, params, time)
    poet_lc = _transit_model(models.PoetTransitModel, params, time)

    np.testing.assert_allclose(poet_lc, batman_lc, atol=1e-10, rtol=0)


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.05, 45.0),
    (0.35, 90.0),
    (0.6, 0.0),
    (0.6, 180.0),
    (0.6, -60.0),
])
@pytest.mark.parametrize('transittype', ['primary', 'secondary'])
def test_poet_full_orbits_exclude_opposite_conjunction(ecc, w, transittype):
    """Reject the opposite conjunction, even outside the quarter phases."""
    params = _params(limb_dark='uniform', rp=0.08, fp=0.01, per=3.0,
                     t0=0.17, inc=88.5, a=12.0, ecc=ecc, w=w)
    kwargs = dict(parameters=params, paramtitles=list(params.dict.keys()),
                  longparamlist=[list(params.dict.keys())], num_planets=1,
                  ld_from_S4=False, ld_from_file=False, compute_ltt=False,
                  log=SimpleNamespace(writelog=lambda *args, **kwargs: None))
    ref_model = models.BatmanTransitModel(**kwargs)
    t_secondary = get_ecl_midpt(PlanetParams(ref_model))
    time = np.unique(np.r_[np.linspace(-3.0, 6.0, 6001),
                           params.t0.value, t_secondary])

    if transittype == 'primary':
        poet = models.PoetTransitModel(**kwargs)
        batman = models.BatmanTransitModel(**kwargs)
    else:
        poet = models.PoetEclipseModel(**kwargs)
        batman = models.BatmanEclipseModel(**kwargs)
    poet.time = batman.time = time
    poet_lc = poet.eval()

    np.testing.assert_allclose(poet_lc, batman.eval(), atol=5e-8, rtol=0)
    if transittype == 'primary':
        assert poet_lc[time == t_secondary] == pytest.approx(1.)
        assert poet_lc[time == params.t0.value] < 1.
    else:
        assert poet_lc[time == params.t0.value] == pytest.approx(0.01)
        assert poet_lc[time == t_secondary] == pytest.approx(0.)


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.03, 45.0),
    (0.05, 135.0),
    (0.08, -60.0),
])
def test_fleck_transit_model_matches_batman_for_spotless_eccentric_orbits(
        ecc, w):
    """A spotless Fleck transit should reduce to the batman light curve."""
    time = np.linspace(-0.12, 0.12, 61)
    params = _transit_params(ecc=ecc, w=w)

    batman_lc = _transit_model(models.BatmanTransitModel, params, time)
    fleck_lc = _transit_model(models.FleckTransitModel, params, time)

    np.testing.assert_allclose(fleck_lc, batman_lc, atol=1e-6, rtol=0)


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.03, 45.0),
    (0.05, 135.0),
    (0.08, -60.0),
])
def test_harmonica_transit_model_matches_batman_for_eccentric_orbits(ecc, w):
    """Harmonica with no map terms should match batman transit geometry."""
    time = np.linspace(-0.12, 0.12, 61)
    params = _transit_params(ecc=ecc, w=w)

    batman_lc = _transit_model(models.BatmanTransitModel, params, time)
    harmonica_lc = _transit_model(models.HarmonicaTransitModel, params, time)

    np.testing.assert_allclose(harmonica_lc, batman_lc, atol=2e-6, rtol=0)


@pytest.mark.parametrize('parameter,value', [
    pytest.param('per', 0.0, id='zero-period'),
    pytest.param('per', -1.0, id='negative-period'),
    pytest.param('inc', 0.0, id='zero-inclination'),
    pytest.param('inc', 95.0, id='inclination-above-90'),
    pytest.param('a', 1.0, id='axis-at-stellar-radius'),
    pytest.param('a', 0.5, id='axis-inside-star'),
    pytest.param('ecosw', -1.1, id='ecosw-below-minus-one'),
    pytest.param('ecosw', 1.1, id='ecosw-above-one'),
    pytest.param('esinw', -1.1, id='esinw-below-minus-one'),
    pytest.param('esinw', 1.1, id='esinw-above-one'),
])
def test_harmonica_invalid_geometry_returns_penalty(
        monkeypatch, parameter, value):
    """Guard each invalid geometry category before calling Harmonica."""
    time = np.linspace(-0.02, 0.02, 5)
    orbital_parameters = {'ecc': 0.0, 'w': 90.0}
    if parameter in ('ecosw', 'esinw'):
        orbital_parameters = {'ecosw': 0.0, 'esinw': 0.0}
    params = _params(limb_dark='quadratic', u1=0.1, u2=0.2, rp=0.08,
                     per=3.0, t0=0.0, inc=88.5, a=12.0,
                     **orbital_parameters)
    getattr(params, parameter).value = value
    model = models.HarmonicaTransitModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        num_planets=1, ld_from_S4=False, ld_from_file=False
    )
    model.time = time

    def unexpected_backend(*args, **kwargs):
        pytest.fail('Invalid geometry reached the Harmonica backend')

    monkeypatch.setattr(model, 'transit_model', unexpected_backend)

    result = model.eval()

    assert not np.any(np.ma.getmaskarray(result))
    np.testing.assert_array_equal(result, np.full(time.shape, 1e6))


@pytest.mark.parametrize('q1', [0.0, -0.1])
def test_harmonica_nonpositive_kipping_q1_returns_penalty(monkeypatch, q1):
    """Nonpositive Kipping q1 should return the standard fitting penalty."""
    time = np.linspace(-0.02, 0.02, 5)
    params = _transit_params()
    params.limb_dark.value = 'kipping2013'
    params.u1.value = q1
    model = models.HarmonicaTransitModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        num_planets=1, ld_from_S4=False, ld_from_file=False
    )
    model.time = time

    def unexpected_backend(*args, **kwargs):
        pytest.fail('Invalid limb darkening reached the Harmonica backend')

    monkeypatch.setattr(model, 'transit_model', unexpected_backend)

    # PlanetParams transforms q1 before the model checks its original value.
    with np.errstate(invalid='ignore'):
        result = model.eval()

    assert not np.any(np.ma.getmaskarray(result))
    np.testing.assert_array_equal(result, np.full(time.shape, 1e6))


def test_harmonica_transmission_coefficients_change_transit_shape():
    """Non-zero Harmonica map coefficients should affect transit shape."""
    time = np.linspace(-0.08, 0.08, 81)
    base_params = _transit_params(ecc=0.0, w=90.0)
    map_params = _transit_params(ecc=0.0, w=90.0)
    map_params.a1 = 0.02, 'free'
    map_params.b1 = -0.01, 'free'
    map_params.a2 = 0.01, 'free'
    map_params.b2 = 0.005, 'free'

    base_lc = _transit_model(models.HarmonicaTransitModel, base_params, time)
    map_lc = _transit_model(models.HarmonicaTransitModel, map_params, time)

    assert np.max(np.abs(map_lc-base_lc)) > 5e-4


def test_fleck_spot_on_transit_chord_changes_lightcurve():
    """Check Fleck spot latitude convention using a non-equatorial chord."""
    time = np.linspace(-0.08, 0.08, 81)
    spotless = _transit_params(ecc=0.0, w=90.0)
    spotless.inc.value = 88.5
    spotted = _transit_params(ecc=0.0, w=90.0)
    spotted.inc.value = 88.5
    chord_lat = -np.degrees(np.arcsin(spotted.a.value *
                                      np.cos(np.deg2rad(spotted.inc.value))))
    spotted.spotcon = 0.5, 'free'
    spotted.spotrad = 0.04, 'free'
    spotted.spotlat = chord_lat, 'free'
    spotted.spotlon = 0.0, 'free'

    spotless_lc = _transit_model(models.FleckTransitModel, spotless, time)
    spotted_lc = _transit_model(models.FleckTransitModel, spotted, time)

    assert np.max(np.abs(spotted_lc-spotless_lc)) > 5e-4
    assert spotted_lc[len(time)//2] > spotless_lc[len(time)//2]


def test_fleck_simultaneous_transits_include_rotating_star_once():
    """Verify the two-planet curve adds each depth to one spotted baseline.

    The stellar flux varies with rotation at mid-transit, and the individual
    and combined light curves share their out-of-transit normalization.
    """
    time = np.linspace(-0.12, 0.12, 61)
    params = _simultaneous_transit_params()
    params.spotcon.value = 0.5
    params.spotrad = 0.12, 'free'
    params.spotlat = -6.0, 'free'
    params.spotlon = 0.0, 'free'
    params.spotrot = 1.5, 'free'
    params.spotnpts.value = len(time)
    model = models.FleckTransitModel(parameters=params,
                                    paramtitles=list(params.dict),
                                    time=time, num_planets=2)

    primary = model.eval(pid=0)
    secondary = model.eval(pid=1)
    combined = model.eval()
    params.rp.value = 0.0
    stellar_flux = model.eval(pid=0)

    # All curves start out of transit and share the same normalization.
    center = len(time) // 2
    assert abs(stellar_flux[center] - 1) > 1e-4
    assert primary[center] < stellar_flux[center]
    assert secondary[center] < stellar_flux[center]
    np.testing.assert_allclose(combined, primary + secondary - stellar_flux,
                               atol=1e-12, rtol=0)


def test_fleck_invalid_spot_geometry_returns_penalty():
    """Invalid spot geometry should produce the standard fitting penalty."""
    time = np.linspace(-0.02, 0.02, 5)
    params = _transit_params(ecc=0.0, w=90.0)
    params.spotcon = 0.5, 'free'
    params.spotrad = 1.5, 'free'
    params.spotlat = 0.0, 'free'
    params.spotlon = 0.0, 'free'

    result = _transit_model(models.FleckTransitModel, params, time)

    np.testing.assert_allclose(result, np.full(time.shape, 1e6))


@pytest.mark.parametrize('ecc,w', [
    (0.0, 90.0),
    (0.03, 45.0),
    (0.05, 135.0),
    (0.08, -60.0),
    (0.35, 45.0),
])
@pytest.mark.parametrize('rp', [
    pytest.param(0.08, id='transit'),
    pytest.param(-0.08, id='inverse-transit'),
])
def test_catwoman_matches_batman_for_equal_radius_magnitudes(ecc, w, rp):
    """Equal radius magnitudes match batman for either primary-radius sign."""
    time = np.linspace(-0.12, 0.12, 121)
    params = _transit_params(ecc=ecc, w=w)
    params.rp.value = rp
    params.rp2 = 0.08, 'free'
    params.phi = 90.0, 'free'
    batman_lc = _transit_model(models.BatmanTransitModel, params, time)
    catwoman_lc = _transit_model(
        models.CatwomanTransitModel, params, time,
        longparamlist=[list(params.dict.keys())],
        max_err=0.001, fac=0.001
    )

    assert np.all(np.isfinite(catwoman_lc))
    np.testing.assert_allclose(catwoman_lc[[0, -1]], [1.0, 1.0])
    if rp < 0:
        assert np.max(catwoman_lc) > 1.0
    else:
        assert np.min(catwoman_lc) < 1.0
    np.testing.assert_allclose(catwoman_lc, batman_lc, atol=1e-7, rtol=0)
    assert params.rp.value == rp


@pytest.mark.parametrize('ecc,w', [(0.0, 90.0), (0.05, 135.0)])
@pytest.mark.parametrize('phi', [-45.0, 45.0])
def test_catwoman_unequal_radii_preserve_inverse_transit_on_repeated_evals(
        ecc, w, phi):
    """A negative primary radius inverts the full asymmetric light curve."""
    time = np.linspace(-0.12, 0.12, 121)
    params = _transit_params(ecc=ecc, w=w)
    params.rp2 = 0.12, 'free'
    params.phi = phi, 'free'
    model = models.CatwomanTransitModel(
        parameters=params, paramtitles=list(params.dict.keys()),
        longparamlist=[list(params.dict.keys())],
        num_planets=1, ld_from_S4=False, ld_from_file=False,
        max_err=0.001, fac=0.001
    )
    model.time = time
    transit = model.eval()

    params.rp.value = -0.08
    inverse = model.eval()

    assert np.all(np.isfinite(inverse))
    assert np.max(inverse) > 1.0
    np.testing.assert_allclose(inverse[[0, -1]], [1.0, 1.0])
    np.testing.assert_allclose(inverse, 2.0-transit, atol=1e-7, rtol=0)
    np.testing.assert_allclose(model.eval(), inverse, atol=1e-12, rtol=0)
    assert params.rp.value == -0.08
    assert params.rp2.value == 0.12

    params.rp.value = 0.08
    np.testing.assert_allclose(model.eval(), transit, atol=1e-12, rtol=0)


@pytest.mark.parametrize('parameter,value', [
    pytest.param('per', 0.0, id='zero-period'),
    pytest.param('per', -1.0, id='negative-period'),
    pytest.param('inc', 0.0, id='zero-inclination'),
    pytest.param('inc', 95.0, id='inclination-above-90'),
    pytest.param('a', 1.0, id='axis-at-stellar-radius'),
    pytest.param('a', 0.5, id='axis-inside-star'),
])
def test_catwoman_invalid_geometry_returns_penalty(
        monkeypatch, parameter, value):
    """Reject invalid sampler proposals before calling the Catwoman backend."""
    time = np.linspace(-0.02, 0.02, 5)
    params = _transit_params()
    params.rp2 = 0.08, 'free'
    params.phi = 90.0, 'free'
    getattr(params, parameter).value = value

    def unexpected_backend(*args, **kwargs):
        pytest.fail('Invalid geometry reached the Catwoman backend')

    monkeypatch.setattr('catwoman.TransitModel', unexpected_backend)

    result = _transit_model(
        models.CatwomanTransitModel, params, time,
        longparamlist=[list(params.dict.keys())],
        max_err=0.001, fac=0.001
    )

    assert not np.any(np.ma.getmaskarray(result))
    np.testing.assert_array_equal(result, np.full(time.shape, 1e6))


def test_catwoman_transit_model_requires_second_radius_parameter():
    """Catwoman-specific geometry requires the second radius parameter."""
    params = _transit_params(ecc=0.0, w=90.0)

    with pytest.raises(AssertionError, match='rp2'):
        _transit_model(
            models.CatwomanTransitModel, params, np.array([0.0]),
            longparamlist=[list(params.dict.keys())],
            max_err=0.001, fac=0.001
        )
