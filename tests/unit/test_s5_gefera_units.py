import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tests.unit.s5_model_helpers import _transit_params

from eureka.lib.util import make_citations
from eureka.S5_lightcurve_fitting import models, s5_fit


@pytest.fixture
def gefera():
    return pytest.importorskip('gefera')


def _two_planet_params():
    params = _transit_params()
    for name in ('a', 'per', 't0', 'ecc', 'w', 'inc'):
        setattr(params, f'{name}_pl1', (getattr(params, name).value, 'fixed'))
    params.rp_pl1 = 0.12, 'fixed'
    return params


def test_gefera_dependency_is_only_needed_when_model_is_selected(monkeypatch):
    monkeypatch.setitem(sys.modules, 'gefera.orbits', None)
    with pytest.raises(ImportError, match='requires Gefera'):
        models.GeferaTransitModel(parameters=_transit_params(), num_planets=1)


def test_gefera_rejects_an_unsupported_model_configuration():
    params = _transit_params()
    with pytest.raises(ValueError, match='one or two planets'):
        models.GeferaTransitModel(parameters=params, num_planets=3)
    params.limb_dark.value = '4-parameter'
    with pytest.raises(ValueError, match='gefera_tr supports uniform'):
        models.GeferaTransitModel(parameters=params, num_planets=2)


@pytest.mark.parametrize('limb_dark', ['uniform', 'linear', 'quadratic',
                                        'kipping2013'])
def test_gefera_single_planet_skips_background_conjunction(gefera, limb_dark):
    params = _transit_params(ecc=0.0, w=90.0)
    params.limb_dark.value = limb_dark
    time = np.ma.array([-0.04, 0.0, 0.04, 1.5, 0.01],
                       mask=[False, False, False, False, True])
    kwargs = dict(parameters=params, num_planets=1, time=time)
    reference = models.BatmanTransitModel(**kwargs).eval()
    result = models.GeferaTransitModel(**kwargs).eval()

    np.testing.assert_allclose(result.compressed(), reference[:4],
                               atol=2e-8, rtol=0)
    assert result[1] < 1
    assert result[3] == 1
    assert result.mask[-1]


@pytest.mark.parametrize('overlap', [True, False])
def test_gefera_matches_eccentric_batman_transits(gefera, overlap):
    params = _two_planet_params()
    params.ecc.value, params.w.value = 0.2, 65.0
    params.ecc_pl1.value, params.w_pl1.value = 0.1, 110.0
    params.t0_pl1.value = 0.002
    params.inc_pl1.value = 88.0 if overlap else 86.0
    params.dOmega_pl1 = 10.0, 'fixed'
    time = np.linspace(-0.08, 0.08, 81)
    kwargs = dict(parameters=params, num_planets=2, time=time)
    batman = models.BatmanTransitModel(**kwargs)
    model = models.GeferaTransitModel(**kwargs)
    result = model.eval()
    additive = model.eval(pid=0) + model.eval(pid=1) - 1

    np.testing.assert_allclose(result, batman.eval(), atol=2e-7, rtol=0)
    assert bool(np.max(result - additive) > 1e-7) is overlap


def test_gefera_skips_overlapping_background_planet(gefera):
    params = _two_planet_params()
    params.t0_pl1.value = params.per.value / 2
    time = np.array([-0.025, 0.0, 0.025])
    model = models.GeferaTransitModel(parameters=params, num_planets=2,
                                      time=time)
    np.testing.assert_allclose(model.eval(), model.eval(pid=0), atol=2e-8,
                               rtol=0)
    np.testing.assert_array_equal(model.eval(pid=1), np.ones(time.shape))
    assert model.eval()[1] < 1


def test_gefera_falls_back_for_collinear_overlap(gefera, monkeypatch):
    params = _two_planet_params()
    params.inc.value = params.inc_pl1.value = 90.0
    params.t0_pl1.value = 0.004
    time = np.array([-0.01, 0.0, 0.01])
    kwargs = dict(parameters=params, num_planets=2, time=time)
    reference = models.BatmanTransitModel(**kwargs).eval()
    combine = models.BatmanTransitModel._combine_transits
    fallback_samples = []

    def record_fallback(self, planets, time):
        fallback_samples.extend(time)
        return combine(self, planets, time)

    monkeypatch.setattr(models.BatmanTransitModel, '_combine_transits',
                        record_fallback)
    result = models.GeferaTransitModel(**kwargs).eval()
    assert 0.0 in fallback_samples
    np.testing.assert_allclose(result, reference, atol=2e-8, rtol=0)


def test_stage5_selects_gefera_and_records_citations(gefera, monkeypatch):
    meta = SimpleNamespace(
        sharedp=False, multwhite=False, nints=[3], wl_groups=[0],
        spotcon_file=None, testing_model=False, use_generate_ld=False,
        ld_file=None, recenter_ld_prior=False, compute_ltt=False,
        num_planets=1, run_myfuncs=['gefera_tr'], fit_method=['lsq'],
        isplots_S5=0, inst='miri')
    params = _transit_params()
    keys, titles, free, params = s5_fit.make_longparamlist(meta, params, 1)
    time = np.array([-0.1, 0.0, 0.1])

    def fit(self, model, meta, log, fitter):
        assert isinstance(model.components[0].transit_model,
                          models.GeferaTransitModel)
        assert model.eval()[1] < 1

    monkeypatch.setattr(s5_fit.lightcurve.LightCurve, 'fit', fit)
    monkeypatch.setattr('eureka.S5_lightcurve_fitting.models.GeferaModel.version',
                        lambda package: '0.1')
    s5_fit.fit_channel(meta, time, np.ma.ones(3), 0, np.full(3, .001),
                       'event', params, Mock(), keys, 'BJD', titles, free, 1,
                       None, xpos=None, ypos=None, xwidth=None, ywidth=None)
    make_citations(meta, 5)

    assert meta.gefera_version == '0.1'
    assert 'mutual_transits' in meta.citations
    assert 'batman' in meta.citations
