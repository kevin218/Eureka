"""Stage 5 regression coverage for pure JAX kernels and their OO adapters."""

import runpy
from copy import deepcopy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density

from eureka.lib.readEPF import Parameters
from eureka.S5_lightcurve_fitting import jax_models as jm
from eureka.S5_lightcurve_fitting import models
from eureka.S5_lightcurve_fitting.jax_models.AstroModel import (
    compute_astroparams, eclipse_midpoint_jax)
from eureka.S5_lightcurve_fitting.jax_models.JaxModel import (
    build_scatter_array_jax, make_numpyro_composite_model)


def parameters(**values):
    pars = Parameters()
    for key, value in values.items():
        setattr(
            pars,
            key,
            (value, "independent" if isinstance(value, str) else "fixed"),
        )
    return pars


def config(pars, **extra):
    result = dict(
        parameters=pars,
        time=np.linspace(-0.05, 0.05, 11),
        nints=[11],
        freenames=[],
        num_planets=1,
        paramtitles=list(pars.dict),
    )
    result.update(extra)
    return result


def orbit(**extra):
    result = dict(
        rp=0.1,
        per=1.0,
        t0=0.0,
        inc=87.0,
        a=8.0,
        ecc=0.0,
        w=90.0,
        Rs=1.0,
        limb_dark="quadratic",
        u1=0.2,
        u2=0.1,
        fp=0.002,
    )
    result.update(extra)
    return parameters(**result)


@pytest.mark.parametrize(
    "flags,expected",
    [
        ("", "--xla_force_host_platform_device_count=4"),
        ("--xla_cpu_multi_thread_eigen=false",
         "--xla_cpu_multi_thread_eigen=false "
         "--xla_force_host_platform_device_count=4"),
        ("--xla_force_host_platform_device_count=2 "
         "--xla_cpu_multi_thread_eigen=false",
         "--xla_force_host_platform_device_count=2 "
         "--xla_cpu_multi_thread_eigen=false"),
        ("/path/to/xla-flags.txt", "/path/to/xla-flags.txt"),
    ],
)
def test_jax_configuration_preserves_flags(monkeypatch, flags, expected):
    import os

    from eureka.S5_lightcurve_fitting import _jax_config

    monkeypatch.setenv("XLA_FLAGS", flags)
    monkeypatch.setattr("multiprocessing.cpu_count", lambda: 4)
    runpy.run_path(_jax_config.__file__)
    assert os.environ["XLA_FLAGS"] == expected


SYSTEMATICS = [
    ("PolynomialModel", dict(c0=1.02, c1=0.02, c2=0.001), "c1"),
    ("ExpRampModel", dict(r0=0.02, r1=2.0), "r0"),
    ("ExpRampModel", dict(r0=0.02, r1=2.0, r2=-0.01, r3=4.0), "r2"),
    (
        "HSTRampModel",
        dict(h0=0.01, h1=2.0, h2=0.01, h3=0.02, h4=0.04, h5=0.001),
        "h0",
    ),
    ("StepModel", dict(step0=0.01, steptime0=0.0), "step0"),
    (
        "DampedOscillatorModel",
        dict(
            osc_amp=0.02,
            osc_amp_decay=0.1,
            osc_per=0.04,
            osc_per_decay=0.1,
            osc_t0=-0.03,
            osc_t1=0.01,
        ),
        "osc_amp",
    ),
    (
        "LorentzianModel",
        dict(lor_amp=0.02, lor_hwhm=0.02, lor_t0=0.001, lor_power=2.0),
        "lor_amp",
    ),
    (
        "LorentzianModel",
        dict(lor_amp=0.02, lor_hwhm_lhs=0.02, lor_hwhm_rhs=0.03, lor_t0=0.001),
        "lor_amp",
    ),
    (
        "LorentzianModel",
        dict(
            lor_amp_lhs=0.02,
            lor_amp_rhs=0.01,
            lor_hwhm_lhs=0.02,
            lor_hwhm_rhs=0.03,
            lor_t0=0.001,
        ),
        "lor_amp_lhs",
    ),
]


def systematic_expectation(name, values, time):
    """Independent NumPy expectations for the fixed regression cases."""
    v = values
    local = time - time[0]
    if name == "PolynomialModel":
        t = time - np.mean(time)
        return np.polynomial.polynomial.polyval(t, [1.02, 0.02, 0.001])
    if name == "ExpRampModel":
        return (
            1.0
            + v["r0"] * np.exp(-v["r1"] * local)
            + v.get("r2", 0.0) * np.exp(-v.get("r3", 0.0) * local)
        )
    if name == "HSTRampModel":
        t = (local - v["h5"]) % v["h4"]
        return 1.0 + 0.01 * np.exp(-2.0 * t) + 0.01 * t + 0.02 * t**2
    if name == "StepModel":
        return 1.0 + v["step0"] * (time >= v["steptime0"])
    if name == "DampedOscillatorModel":
        amp = 0.02 * np.exp(-0.1 * (time + 0.03))
        period = 0.04 * np.exp(-0.1 * (time + 0.03))
        signal = 1.0 + amp * np.sin(2.0 * np.pi * (time - 0.01) / period)
        return np.where(time < -0.03, 1.0, signal)
    if "lor_hwhm" in v:
        distance = np.abs(time - v["lor_t0"]) / v["lor_hwhm"]
        return 1.0 + v["lor_amp"] / (1.0 + distance ** v["lor_power"])
    width = np.where(time <= 0.001, 0.02, 0.03)
    shape = 1.0 / (1.0 + ((time - 0.001) / width) ** 2)
    if "lor_amp" in v:
        return 1.0 + 0.02 * shape
    return np.where(time <= 0.001, 1.0 + 0.02 * shape, 1.01 + 0.01 * shape)


@pytest.mark.parametrize("name,values,free", SYSTEMATICS)
@pytest.mark.parametrize("multwhite", [False, True])
def test_systematic_jit_grad_and_analytic_values(
    name, values, free, multwhite
):
    pars = parameters(**values)
    times = np.linspace(-0.05, 0.05, 11)
    nints = [11, 7] if multwhite else [11, 11]
    time = np.r_[times, np.linspace(0.2, 0.3, 7)] if multwhite else times
    cfg = config(
        pars,
        time=time,
        nints=nints,
        multwhite=multwhite,
        nchannel_fitted=2,
        fitted_channels=[0, 1],
    )
    model = getattr(jm, name)(**cfg)
    times_by_channel = [time[:11], time[11:]] if multwhite else [time, time]
    expected = np.concatenate(
        [systematic_expectation(name, values, t) for t in times_by_channel]
    )
    assert model.nchannel_fitted == 2
    np.testing.assert_allclose(model.eval(), expected, atol=1e-12)
    original_time = np.asarray(model.time).copy()

    def evaluate(x, t):
        return model.eval(param_dict={free: x}, time=t)

    value = values[free]
    np.testing.assert_allclose(
        jax.jit(evaluate)(value, jnp.asarray(time)), model.eval(), atol=1e-12
    )
    grad = jax.grad(lambda x: jnp.sum(evaluate(x, jnp.asarray(time))))(value)
    assert np.isfinite(grad)
    np.testing.assert_array_equal(model.time, original_time)
    # Re-evaluate after tracing with changed data and parameters, detecting
    # leaked tracers and cached compiled constants on the wrapper.
    changed = jax.jit(evaluate)(value * 1.1, jnp.asarray(time + 0.003))
    np.testing.assert_allclose(changed, evaluate(value * 1.1, time + 0.003))
    for ch in (0, 1):
        start, stop = (0, 11) if ch == 0 else (11, sum(nints))
        np.testing.assert_allclose(
            model.eval(channel=ch), np.asarray(model.eval())[start:stop]
        )


def test_polynomial_sparse_and_wavelength_shared():
    pars = parameters(c0=1.0, c2=0.01, c0_ch1=2.0, c0_wl1=3.0)
    model = jm.PolynomialModel(
        **config(
            pars,
            nchannel_fitted=2,
            fitted_channels=[0, 1],
            wl_groups=[0, 1],
            nints=[11, 11],
        )
    )
    expected = np.r_[1.0 + 0.01 * model.time**2, 3.0 + 0.01 * model.time**2]
    np.testing.assert_allclose(model.eval(), expected)
    derivative = jax.grad(lambda v: jnp.sum(model.eval({"c0_wl1": v})))(3.0)
    assert derivative == 11


@pytest.mark.parametrize("channel", [0, 3])
def test_single_channel_scatter_and_shared_fallback(channel):
    unc = jnp.array([1.0, 2.0, 3.0]) * 1e-4

    def fn(p):
        return build_scatter_array_jax(
            unc, jnp.arange(3.0), [3], [channel], 1, False, p
        )

    np.testing.assert_allclose(jax.jit(fn)({"scatter_mult": 2.0}), 2.0 * unc)
    np.testing.assert_allclose(
        fn(
            {
                (
                    "scatter_ppm"
                    if channel == 0
                    else f"scatter_ppm_ch{channel}"
                ): 40.0
            }
        ),
        4e-5,
    )
    np.testing.assert_allclose(fn({}), unc)


@pytest.mark.parametrize("multwhite", [False, True])
def test_multichannel_scatter(multwhite):
    time = jnp.arange(5.0 if multwhite else 3.0)
    unc = jnp.arange(1.0, 6.0 if multwhite else 7.0) * 1e-4
    nints = [3, 2 if multwhite else 3]
    result = build_scatter_array_jax(
        unc,
        time,
        nints,
        [0, 1],
        2,
        multwhite,
        {"scatter_mult": 2.0, "scatter_mult_ch1": 3.0},
    )
    np.testing.assert_allclose(result, np.r_[2.0 * unc[:3], 3.0 * unc[3:]])


def test_numeric_configuration_is_preserved():
    pars = orbit(limb_dark="kipping2013", u1=0.25, u2=0.4)
    model = jm.JaxoplanetModel(**config(pars))
    astro = compute_astroparams(model._prepare_param_dict())
    np.testing.assert_allclose(astro["u"], [0.4, 0.1])
    np.testing.assert_allclose(
        model.eval(), jax.jit(lambda r: model.eval({"rp": r}))(0.1)
    )
    assert np.isfinite(jax.grad(lambda r: jnp.sum(model.eval({"rp": r})))(0.1))


def test_transit_multiple_planets_and_batman_parity():
    pars = orbit(rp_pl1=0.05, per_pl1=2.0, t0_pl1=0.02, a_pl1=12.0)
    cfg = config(pars, num_planets=2)
    transit = jm.JaxoplanetModel(**cfg)
    result = jax.jit(lambda r: transit.eval({"rp_pl1": r}))(0.05)
    assert result.shape == (11,)
    # The two planets' independent transit deficits add in jaxoplanet.
    first = jm.JaxoplanetModel(**config(orbit())).eval()
    second = jm.JaxoplanetModel(
        **config(orbit(rp=0.05, per=2.0, t0=0.02, a=12.0))
    ).eval()
    np.testing.assert_allclose(result, first + second - 1.0, atol=1e-10)
    batman = models.BatmanTransitModel(**config(orbit()))
    np.testing.assert_allclose(first, batman.eval(), atol=2e-7)


@pytest.mark.parametrize(
    "name,key",
    [
        ("SinusoidPhaseCurveModel", "AmpCos1"),
        ("QuasiLambertianPhaseCurve", "quasi_gamma"),
    ],
)
def test_phase_curves_jit_planet_selection(name, key):
    pars = orbit(
        AmpCos1=0.1,
        AmpCos1_pl1=0.2,
        quasi_gamma=2.0,
        quasi_gamma_pl1=3.0,
        rp_pl1=0.05,
        t0_pl1=0.02,
        per_pl1=2.0,
    )
    phase = getattr(jm, name)(**config(pars, num_planets=2))
    np.testing.assert_allclose(
        phase.eval(), phase.eval(pid=0) * phase.eval(pid=1)
    )
    assert np.isfinite(jax.grad(lambda v: jnp.sum(phase.eval({key: v})))(0.1))
    np.testing.assert_allclose(
        jax.jit(lambda v: phase.eval({key: v}))(0.2), phase.eval({key: 0.2})
    )


def composite(gp=False, masked=False):
    time = np.linspace(-0.05, 0.05, 11)
    flux = 1.01 + 0.02 * time
    unc = np.full(11, 0.001)
    if masked:
        time[1] = np.nan
        flux[3] = np.nan
        unc[4] = np.nan
    pars = parameters(c0=1.0, c1=0.02, scatter_mult=1.0)
    pars.c0 = 1.0, "free", 0.8, 1.2, "U"
    components = [jm.PolynomialModel(**config(pars, time=time))]
    if gp:
        pars.A = -12.0, "free", -20.0, -5.0, "U"
        pars.m = -2.0, "free", -5.0, 0.0, "U"
        if gp == "SHO":
            pars.Q = 0.5, "free", 0.1, 3.0, "U"
        lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
        kernel = "SHO" if gp == "SHO" else "Matern32"
        components.append(
            jm.GPModel([kernel], ["time"], lc, **config(pars, time=time))
        )
    model = jm.CompositeJaxModel(
        components, **config(pars, time=time), flux=flux, lc_unc=unc
    )
    model.freenames = ["c0", "A", "m"] if gp else ["c0"]
    if gp == "SHO":
        model.freenames.append("Q")
    return model, time, flux, unc


@pytest.mark.parametrize("gp", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_numpyro_likelihood_jit_grad_is_pure(gp, masked):
    model, time, flux, unc = composite(gp, masked)
    before = deepcopy(model)
    numpyro_model = make_numpyro_composite_model(model, time, flux, unc)
    sampled = {"c0": 1.01}
    if gp:
        sampled.update(A=-12.0, m=-2.0)

    def density(values):
        return log_density(numpyro_model, (time, flux, unc), {}, values)[0]

    result = jax.jit(density)(sampled)
    assert np.isfinite(result)
    assert all(np.isfinite(v) for v in jax.grad(density)(sampled).values())
    np.testing.assert_array_equal(model.time, before.time)
    np.testing.assert_allclose(model.eval(), before.eval(), equal_nan=True)
    assert not hasattr(model, "scatter_array")
    assert model.parameters.c0.value == before.parameters.c0.value
    # A second transformation must not encounter tracers saved by the first.
    assert np.isfinite(jax.jit(density)({**sampled, "c0": 1.02}))
    if gp:
        assert density({**sampled, "A": -10.0}) != result


def test_mixed_object_oriented_composite():
    pars = orbit(c0=1.01, c1=0.02)
    cfg = config(pars)
    transit = models.BatmanTransitModel(**cfg)
    trend = jm.PolynomialModel(**cfg)
    mixed = models.CompositeModel([transit, trend], **cfg)
    np.testing.assert_allclose(
        mixed.eval(), transit.eval() * np.asarray(trend.eval())
    )
    new_time = np.linspace(-0.04, 0.04, 9)
    expected = models.BatmanTransitModel(**config(pars, time=new_time)).eval()
    expected *= np.asarray(trend.eval(time=new_time))
    np.testing.assert_allclose(mixed.interp(new_time, [9]), expected)
    assert len(mixed.time) == 11


@pytest.mark.parametrize(
    "name",
    [
        "JaxoplanetModel",
        "JaxoplanetStarryModel",
        "FleckTransitModel",
        "HarmonicaTransitModel",
    ],
)
def test_orbital_wrappers_jit_grad_and_astro_composition(name):
    pars = orbit(
        spotrot=1e12,
        spotstari=90.0,
        spotrad=0.05,
        spotlat=20.0,
        spotlon=10.0,
        spotcon=0.5,
    )
    cfg = config(pars, ydeg=2)
    model = getattr(jm, name)(**cfg)

    def evaluate(r):
        return model.eval({"rp": r})

    expected = model.eval()
    np.testing.assert_allclose(jax.jit(evaluate)(0.1), expected, atol=1e-10)
    assert np.isfinite(jax.grad(lambda r: jnp.sum(evaluate(r)))(0.1))
    astro = jm.AstroModel([model], **cfg)
    np.testing.assert_allclose(
        jax.jit(lambda r: astro.eval({"rp": r}))(0.1), expected, atol=1e-10
    )


@pytest.mark.parametrize("name", ["JaxoplanetModel", "JaxoplanetStarryModel"])
def test_negative_radius_inverts_stellar_deficit(name):
    """Check that negative radii invert only the stellar flux deficit.

    Parameters
    ----------
    name : str
        Name of the jaxoplanet-based model to evaluate.
    """
    pars = orbit(spotrot=1e12, spotstari=90.0, spotrad=0.05, spotlat=20.0,
                 spotlon=10.0, spotcon=0.5, Y1_0=0.2)
    time = np.linspace(-0.05, 0.05, 41)
    model = getattr(jm, name)(**config(pars, ydeg=2, time=time))

    def evaluate(rp):
        return np.asarray(model.eval({"rp": rp}))

    assert not np.allclose(evaluate(-0.1), evaluate(0.1))
    # The emission and unocculted star cancel, leaving no dependence on rp.
    np.testing.assert_allclose(evaluate(0.1) + evaluate(-0.1),
                               evaluate(0.05) + evaluate(-0.05), atol=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        "JaxoplanetModel",
        "JaxoplanetStarryModel",
        "FleckTransitModel",
        "HarmonicaTransitModel",
        "SinusoidPhaseCurveModel",
        "QuasiLambertianPhaseCurve",
    ],
)
def test_circular_eccentricity_vector_gradients(name):
    """Check eccentricity-vector derivatives at the circular point.

    Parameters
    ----------
    name : str
        Name of the JAX orbital model to evaluate.
    """
    pars = parameters(
        rp=0.1,
        per=1.0,
        t0=0.0,
        inc=87.0,
        a=8.0,
        ecosw=0.0,
        esinw=0.0,
        Rs=1.0,
        limb_dark="quadratic",
        u1=0.2,
        u2=0.1,
        fp=0.002,
        spotrot=1e12,
        spotstari=90.0,
        spotrad=0.05,
        spotlat=20.0,
        spotlon=10.0,
        spotcon=0.5,
        AmpCos1=0.3,
        AmpSin1=0.1,
        quasi_gamma=2.0,
        quasi_offset=10.0,
    )
    time = np.concatenate([np.linspace(-0.05, 0.05, 30),
                           np.linspace(0.45, 0.55, 30)])
    model = getattr(jm, name)(**config(pars, ydeg=2, time=time))

    def evaluate(vector):
        return jnp.sum(model.eval({"ecosw": vector[0], "esinw": vector[1]}))

    gradient = np.asarray(jax.jit(jax.grad(evaluate))(jnp.zeros(2)))
    assert np.all(np.isfinite(gradient))
    # The model is smooth in (ecosw, esinw), so central differences across
    # the circular point give the expected derivatives.
    step = 1e-7
    expected = [
        (evaluate(step * axis) - evaluate(-step * axis)) / (2. * step)
        for axis in jnp.eye(2)
    ]
    np.testing.assert_allclose(gradient, expected, rtol=1e-4, atol=5e-5)


@pytest.mark.parametrize("nspots", [0, 1, 2])
@pytest.mark.parametrize("ecc,w", [(0., 90.), (0.05, 135.)])
def test_fleck_unit_contrast_matches_unspotted_transit(nspots, ecc, w):
    """One spectral channel must retain its time axis and flux scale.

    Parameters
    ----------
    nspots : int
        Number of spots with no contrast.
    ecc : float
        Orbital eccentricity of the planet.
    w : float
        Argument of periastron in degrees.
    """
    spots = {}
    if nspots >= 1:
        spots.update(spotrad=0.05, spotlat=20.0, spotlon=10.0, spotcon=1.0)
    if nspots == 2:
        spots.update(spotrad1=0.03, spotlat1=-30.0, spotlon1=45.0,
                     spotcon1=1.0)
    pars = orbit(spotrot=1e12, spotstari=90.0, ecc=ecc, w=w, **spots)
    cfg = config(pars)
    model = jm.FleckTransitModel(**cfg)
    expected = models.BatmanTransitModel(**cfg).eval()

    actual = jax.jit(lambda rp: model.eval({"rp": rp}))(0.1)

    assert actual.shape == cfg["time"].shape
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("multwhite", [False, True])
@pytest.mark.parametrize("spotted", [False, True])
def test_fleck_masked_reference_matches_likelihood(multwhite, spotted):
    spots = (dict(spotrad=0.05, spotlat=20., spotlon=10., spotcon=0.8)
             if spotted else {})
    pars = orbit(**spots)
    pars.rp = 0.1, "free", 0.05, 0.15, "U"
    time = np.linspace(-0.08, 0.06, 15)
    time[0] = np.nan
    nints = [len(time)]
    channels = [0]
    if multwhite:
        time = np.r_[time, time[:10]]
        nints.append(10)
        channels.append(1)
    cfg = config(pars, time=time, nints=nints, multwhite=multwhite,
                 nchannel_fitted=len(channels), fitted_channels=channels,
                 freenames=["rp"])
    transit = jm.FleckTransitModel(**cfg)
    astro = jm.AstroModel([transit], **cfg)
    model = jm.CompositeJaxModel([astro], **cfg)
    flux = np.ones_like(time)
    unc = np.full_like(time, 0.001)
    function = make_numpyro_composite_model(model, time, flux, unc)
    good = np.isfinite(time)

    def predicted(rp):
        _, trace = log_density(function, (time, flux, unc), {}, {"rp": rp})
        return trace["obs"]["fn"].base_dist.loc

    saved = np.asarray(model.eval())
    inferred = np.asarray(jax.jit(predicted)(0.1))
    np.testing.assert_allclose(inferred[good], saved[good], atol=1e-10)


@pytest.mark.parametrize('from_stage4', [False, True])
def test_fleck_loads_and_recenters_observation_coefficients(
        tmp_path, from_stage4):
    """Check the Fleck EPF values and normal prior means for two channels.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the spot-contrast file.
    from_stage4 : bool
        Whether to supply the limb-darkening coefficients in Stage 4 format
        or as the array read from a custom coefficient file.
    """
    contrasts = tmp_path / 'spot_contrasts.txt'
    np.savetxt(contrasts, [0.3, 0.4])
    limb_darkening = np.array([[0.42, 0.28], [0.31, 0.11]])
    pars = orbit(spotcon=0.99)
    pars.u1 = 0.2, 'free', 0.2, 0.1, 'N'
    pars.u2 = 0.1, 'fixed'
    pars.spotcon = 0.99, 'free', 0.99, 0.1, 'N'
    for name in ['u1', 'u2', 'spotcon']:
        setattr(pars, f'{name}_ch1', pars.dict[name].copy())
    titles = ['u1', 'u2', 'spotcon']
    assert models.FleckTransitModel is jm.FleckTransitModel
    models.FleckTransitModel(**config(
        pars, paramtitles=titles,
        longparamlist=[titles, [f'{name}_ch1' for name in titles]],
        nchannel_fitted=2, fitted_channels=[0, 1], nints=[11, 11],
        ld_from_S4='exotic-ld' if from_stage4 else None,
        ld_from_file=None if from_stage4 else 'custom_ld.txt',
        ld_coeffs=[None, limb_darkening] if from_stage4 else limb_darkening,
        spotcon_file=str(contrasts), recenter_ld_prior=True,
        recenter_spotcon_prior=True))

    for suffix, ld, contrast in zip(
            ['', '_ch1'], limb_darkening, [0.3, 0.4]):
        u1 = getattr(pars, 'u1' + suffix)
        u2 = getattr(pars, 'u2' + suffix)
        spotcon = getattr(pars, 'spotcon' + suffix)
        assert u1.value == u1.priorpar1 == ld[0]
        assert u2.value == ld[1]
        assert spotcon.value == spotcon.priorpar1 == contrast


@pytest.mark.parametrize('model_class', [jm.JaxoplanetModel,
                                        jm.JaxoplanetStarryModel,
                                        jm.HarmonicaTransitModel])
@pytest.mark.parametrize('from_stage4', [False, True])
def test_transit_wrappers_apply_channel_limb_darkening(model_class,
                                                       from_stage4):
    """Verify that transit wrappers apply the selected channel's coefficients.

    Parameters
    ----------
    model_class : type
        Transit wrapper to configure.
    from_stage4 : bool
        Whether the coefficients come from Stage 4 or a custom file.
    """
    coefficients = np.array([[0.42, 0.28], [0.31, 0.11]])
    pars = orbit()
    titles = np.array(list(pars.dict))
    pars.u1_ch1 = 0.2, 'free', 0.2, 0.1, 'N'
    pars.u2_ch1 = 0.1, 'fixed'
    names = [f'{name}_ch1' if name in ('u1', 'u2') else name
             for name in titles]

    model = model_class(**config(
        pars, paramtitles=titles, longparamlist=[names], fitted_channels=[1],
        ld_from_S4='exotic-ld' if from_stage4 else None,
        ld_from_file=None if from_stage4 else 'custom_ld.txt',
        ld_coeffs=[None, coefficients] if from_stage4 else coefficients,
        recenter_ld_prior=True))

    assert model.coeffs == ['u1', 'u2']
    assert pars.u1_ch1.value == pars.u1_ch1.priorpar1 == coefficients[1, 0]
    assert pars.u2_ch1.value == coefficients[1, 1]
    assert pars.u1.value == 0.2
    assert pars.u2.value == 0.1


@pytest.mark.parametrize("law", ["uniform", "linear"])
@pytest.mark.parametrize("name,extra", [
    ("JaxoplanetModel", {}),
    ("FleckTransitModel", {}),
    ("FleckTransitModel", dict(spotrad=0.05, spotlat=20.0, spotlon=10.0,
                               spotcon=1.0, spotrot=1e12, spotstari=90.0)),
    ("HarmonicaTransitModel", {}),
    ("JaxoplanetStarryModel", dict(fp=0.0)),
])
def test_transits_ignore_inactive_limb_darkening(law, name, extra):
    """Check Batman parity when the EPF retains unused coefficients.

    Parameters
    ----------
    law : str
        Declared limb-darkening law.
    name : str
        JAX transit wrapper to evaluate.
    extra : dict
        Additional parameters, such as a unit-contrast spot.
    """
    # u1 and u2 stay in the EPF; only the law's leading terms are active.
    cfg = config(orbit(limb_dark=law, u1=0.4, u2=0.3, **extra),
                 time=np.linspace(-0.05, 0.05, 41))
    expected = models.BatmanTransitModel(**cfg).eval()
    actual = getattr(jm, name)(**cfg).eval()
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize('channels,coefficients,recenter', [
    ([0, 1], [[0.3, 0.4, 0.5], [0.6, 0.7, 0.8]], True),
    ([0], [[0.3, 0.4, 0.5]], True),
    ([1], [[0.3], [0.6]], False),
])
def test_starry_loads_spot_contrasts(tmp_path, channels, coefficients,
                                    recenter):
    """Check that Starry maps each file value to its fitted EPF parameter.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the contrast file.
    channels : list of int
        Channel indices included in the test fit.
    coefficients : list of list of float
        File rows with either individual spot contrasts or one common
        contrast.
    recenter : bool
        Whether the normal prior means should follow the file values.
    """
    from eureka.S5_lightcurve_fitting.s5_fit import make_longparamlist

    path = tmp_path / 'spot_contrasts.txt'
    np.savetxt(path, coefficients)
    pars = orbit(spotrad=0.1, spotrad10=0.2, spotrad2=0.3)
    pars.spotcon = 0.95, 'free', 0.95, 0.1, 'N'
    pars.spotcon10 = 0.95, 'fixed'
    pars.spotcon2 = 0.95, 'free', 0.95, 0.1, 'N'
    if len(channels) > 1:
        pars.spotcon2_wl3 = 0.95, 'free', 0.95, 0.1, 'N'
    wl_groups = [0, 3] if len(channels) > 1 else [0]
    meta = SimpleNamespace(multwhite=False, sharedp=len(channels) > 1,
                           wl_groups=wl_groups)
    longnames, titles, _, pars = make_longparamlist(meta, pars, len(channels))
    jm.JaxoplanetStarryModel(**config(
        pars, paramtitles=titles, longparamlist=longnames,
        fitted_channels=channels, nchannel_fitted=len(channels),
        wl_groups=wl_groups, spotcon_file=path, ydeg=2,
        recenter_spotcon_prior=recenter))

    names = ['spotcon', 'spotcon2', 'spotcon10']
    for position, channel in enumerate(channels):
        channel_keys = dict(zip(titles, longnames[position]))
        expected = np.broadcast_to(coefficients[channel], (len(names),))
        for name, value in zip(names, expected):
            parameter = getattr(pars, channel_keys[name])
            assert parameter.value == value
            if parameter.prior == 'N':
                assert parameter.priorpar1 == (value if recenter else 0.95)
                assert parameter.priorpar2 == 0.1


def test_starry_rejects_spot_column_without_epf_parameter(tmp_path):
    """Reject a per-spot column without changing other contrast parameters.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the contrast file.
    """
    path = tmp_path / 'spot_contrasts.txt'
    np.savetxt(path, [[0.3, 0.4]])
    pars = orbit(spotrad=0.1, spotrad1=0.2, spotcon=0.95)
    with pytest.raises(ValueError, match='spotcon1.*missing from the EPF'):
        jm.JaxoplanetStarryModel(**config(pars, spotcon_file=path))
    assert pars.spotcon.value == 0.95


@pytest.mark.parametrize('components, message', [
    ('[starry,poet_pc]', "starry.*'poet_pc'"),
    ('[starry,jaxoplanet]', 'Select one transit model'),
])
def test_stage5_rejects_incompatible_starry_components(tmp_path, components,
                                                       message):
    """Reject incompatible or duplicated physical components.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary Stage 5 output directory.
    """
    from eureka.S5_lightcurve_fitting import s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    pars = orbit(cos1_amp=0.1, cos1_off=0.)
    time = np.linspace(-0.05, 0.05, 11)
    log = SimpleNamespace(writelog=lambda *args, **kwargs: None)
    meta = S5MetaClass(
        spec_hw=1, bg_hw=2, fit_par='', fit_method='[lsq]',
        eventlabel='synthetic', run_myfuncs=components,
        sharedp=False, whitep=False, nints=[len(time)], isplots_S5=0,
        ydeg=2, topdir=str(tmp_path))
    meta.set_defaults()
    longnames, titles, names, pars = s5_fit.make_longparamlist(meta, pars, 1)
    with pytest.raises(ValueError, match=message):
        s5_fit.fit_channel(
            meta, np.ma.asarray(time), np.ma.ones(len(time)), 0,
            np.ma.asarray(np.full(len(time), 0.001)), 'synthetic', pars, log,
            longnames, 'BJD', titles, names, 1, None, None, None, None, None)


@pytest.mark.parametrize('white,expected', [(False, 0.35), (True, 0.55)])
def test_stage5_dispatches_starry_spot_file(tmp_path, monkeypatch, white,
                                          expected):
    """Check which spot contrast file reaches the Starry transit model.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the spectral and white-light contrast files.
    monkeypatch : pytest.MonkeyPatch
        Fixture that intercepts fitting after Stage 5 builds the model.
    white : bool
        Whether the channel entry point is running a white-light fit.
    expected : float
        Contrast from the file selected for this fit.
    """
    from eureka.S5_lightcurve_fitting import jax_lightcurve, s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    spectral = tmp_path / 'spectral.txt'
    white_light = tmp_path / 'white.txt'
    np.savetxt(spectral, [0.35])
    np.savetxt(white_light, [0.55])
    pars = orbit(spotrad=0.12, spotlat=20., spotlon=10., spotcon=0.95)
    time = np.linspace(-0.05, 0.05, 11)
    log = SimpleNamespace(writelog=lambda *args, **kwargs: None)
    meta = S5MetaClass(
        spec_hw=1, bg_hw=2, fit_par='', fit_method=['lsq'],
        eventlabel='synthetic', run_myfuncs=['starry'], sharedp=False,
        whitep=white, nints=[len(time)], isplots_S5=0, ydeg=2,
        topdir=str(tmp_path),
        spotcon_file=str(spectral), spotcon_file_white=str(white_light))
    meta.set_defaults()
    longnames, titles, names, pars = s5_fit.make_longparamlist(meta, pars, 1)
    fits = []

    def record_fit(lc, model, meta, log, fitter):
        """Record the configured fit and expose it to white-light handling.

        Parameters
        ----------
        lc : LightCurve
            Light curve whose results list receives the model.
        model : CompositeModel
            Model assembled by the channel entry point.
        meta : S5MetaClass
            Stage 5 fit metadata supplied by the caller.
        log : Logedit
            Stage 5 log supplied by the caller.
        fitter : str
            Name of the requested fitting method.
        """
        fits.append(model)
        lc.results.append(model)

    monkeypatch.setattr(jax_lightcurve.LightCurve, 'fit', record_fit)
    s5_fit.fit_channel(
        meta, np.ma.asarray(time), np.ma.ones(len(time)), 0,
        np.ma.asarray(np.full(len(time), 0.001)), 'synthetic', pars, log,
        longnames, 'BJD', titles, names, 1, None, None, None, None, None,
        white=white)

    assert len(fits) == 1
    starry = fits[0].components[0].components[0]
    assert isinstance(starry, jm.JaxoplanetStarryModel)
    assert starry.parameters.spotcon.value == expected


def test_fleck_spot_plot_preserves_signed_latitude(tmp_path):
    """Render the same spot geometry used by the fitted light curve."""
    import matplotlib.pyplot as plt

    from eureka.S5_lightcurve_fitting import plots_s5

    pars = orbit(spotrot=1e12, spotstari=90.0, spotrad=0.05,
                 spotlat=20.0, spotlon=10.0, spotcon=0.5)
    model = jm.FleckTransitModel(**config(pars))
    (tmp_path / "figs").mkdir()
    meta = SimpleNamespace(outputdir=str(tmp_path) + "/", hide_plots=True)
    lc = SimpleNamespace(fitted_channels=[0], white=True)

    try:
        plots_s5.plot_fleck_star(lc, model, meta, "test")
        ax = plt.figure(5307).axes[0]
        assert len(ax.patches) == 2  # Stellar disk and one projected spot.
        expected = [np.cos(np.deg2rad(20)) * np.sin(np.deg2rad(10)),
                    np.sin(np.deg2rad(20))]
        np.testing.assert_allclose(ax.patches[1].center, expected, atol=1e-12)
        assert len(ax.lines) == 2
        assert list((tmp_path / "figs").glob(
            "fig5307_white_fleck_star_test.*"))
    finally:
        plt.close(5307)


def test_starry_zero_flux_is_differentiable_and_maps_affect_lightcurve():
    pars = orbit(fp=0.0, Y10=0.1, Y11=0.2, **{"Y1-1": -0.1})
    cfg = config(pars, time=np.linspace(0.2, 0.8, 21), ydeg=1)
    model = jm.JaxoplanetStarryModel(**cfg)
    evaluate = jax.jit(lambda fp: model.eval({"fp": fp}))
    assert np.all(np.isfinite(evaluate(0.0)))
    assert np.isfinite(jax.grad(lambda fp: jnp.sum(evaluate(fp)))(0.0))
    assert np.any(np.asarray(evaluate(0.002)) != 1.0)
    pieces = model.eval({"fp": 0.002}, piecewise=True)[0]
    np.testing.assert_allclose(evaluate(0.002), sum(pieces))


def test_starry_compute_fp_on_nested_model():
    pars = orbit(fp=0.002, Y10=0.1, Y11=0.2, ecc=0.2, w=40.,
                 t_secondary=0.61)
    angles = np.array([-90., 0., 90., 180.])
    time = pars.t_secondary.value + angles / 360. * pars.per.value
    cfg = config(pars, time=time, ydeg=1, nints=[len(time)])
    starry = jm.JaxoplanetStarryModel(**cfg)
    astro = jm.AstroModel([starry], **cfg)
    model = jm.CompositeJaxModel([astro], **cfg)
    flux = model.compute_fp(theta=angles)
    np.testing.assert_allclose(flux[1], pars.fp.value, atol=1e-12)
    np.testing.assert_allclose(model.compute_fp(), pars.fp.value, atol=1e-12)
    # The exposed planet away from eclipse agrees with the fitted light curve.
    visible = np.array([0, 2, 3])
    planet = starry.eval(piecewise=True)[0][1]
    np.testing.assert_allclose(flux[visible], planet[visible], atol=1e-12)
    assert np.ptp(flux) > 0.


def test_starry_compute_fp_channel_and_planet_selection():
    pars = orbit(fp=0.002, fp_ch1=0.004, fp_pl1=0.003, fp_pl1_ch1=0.005)
    cfg = config(pars, nchannel_fitted=2, fitted_channels=[0, 1],
                 num_planets=2)
    starry = jm.JaxoplanetStarryModel(**cfg)
    model = jm.CompositeJaxModel([starry], **cfg)
    np.testing.assert_allclose(model.compute_fp(), [0.002, 0.004])
    np.testing.assert_allclose(model.compute_fp(pid=1), [0.003, 0.005])
    np.testing.assert_allclose(model.compute_fp(channel=1, pid=1), 0.005)
    with pytest.raises(ValueError, match="Planet index"):
        model.compute_fp(pid=2)


@pytest.mark.parametrize("ecc,w", [(0.0, 90.0), (0.2, 40.0)])
def test_starry_t_secondary_delays_planet_emission(ecc, w):
    """Check that ``t_secondary`` moves the eclipse but not the transit.

    Parameters
    ----------
    ecc : float
        Orbital eccentricity.
    w : float
        Argument of periastron in degrees.
    """
    time = np.linspace(-0.1, 0.8, 181)
    base = dict(ecc=ecc, w=w, Y10=0.2)

    def pieces(time, **extra):
        pars = orbit(**base, **extra)
        model = jm.JaxoplanetStarryModel(**config(pars, time=time, ydeg=1))
        return model, [np.asarray(row)
                       for row in model.eval(piecewise=True)[0]]

    model, reference = pieces(time)
    predicted = float(eclipse_midpoint_jax(
        compute_astroparams(model._prepare_param_dict())))
    _, matched = pieces(time, t_secondary=predicted)
    for row, expected in zip(matched, reference):
        np.testing.assert_allclose(row, expected, atol=1e-12)

    delay = 0.08
    model, delayed = pieces(time, t_secondary=predicted + delay)
    np.testing.assert_allclose(delayed[0], reference[0], atol=1e-12)
    _, shifted = pieces(time - delay)
    np.testing.assert_allclose(delayed[1], shifted[1], atol=1e-12)
    assert np.max(np.abs(delayed[1] - reference[1])) > 1e-4

    evaluate = jax.jit(lambda t2: jnp.sum(model.eval({"t_secondary": t2})))
    assert np.isfinite(jax.grad(evaluate)(predicted + delay))


@pytest.mark.parametrize('name,values', [
    ('SinusoidPhaseCurveModel', {'AmpCos1': 0.1}),
    ('QuasiLambertianPhaseCurve', {'quasi_gamma': 3.}),
])
def test_astrophysical_phase_only_without_eclipse_depth(name, values):
    """Check the compiled phase-only model against the legacy normalization.

    An omitted eclipse depth preserves the phase signal. An explicit zero
    suppresses the planet's contribution.

    Parameters
    ----------
    name : str
        Name of the JAX phase-curve component to evaluate.
    values : dict
        Phase-curve parameters that produce a nonconstant signal.
    """
    pars = orbit(fp=None, **values)
    cfg = config(pars, time=np.linspace(0., 1., 11))
    component = getattr(jm, name)(**cfg)
    model = jm.AstroModel([component], **cfg)
    legacy = models.AstroModel([component], **cfg)
    actual = jax.jit(model.eval)()
    assert np.ptp(actual) > 0.
    np.testing.assert_allclose(actual, legacy.eval())
    np.testing.assert_allclose(model.eval(param_dict={'fp': 0.}), 1.)


def test_astrophysical_phasecurve_two_planets():
    pars = orbit(
        fp_pl1=0.003,
        rp_pl1=0.05,
        per_pl1=2.0,
        t0_pl1=0.02,
        AmpCos1=0.1,
        AmpCos1_pl1=0.2,
    )
    cfg = config(pars, num_planets=2)
    phase = jm.SinusoidPhaseCurveModel(**cfg)
    astro = jm.AstroModel([phase], **cfg)
    expected = 1.0 + 0.002 * phase.eval(pid=0) + 0.003 * phase.eval(pid=1)
    np.testing.assert_allclose(astro.eval(), expected)
    np.testing.assert_allclose(
        jax.jit(lambda a: astro.eval({"AmpCos1": a}))(0.1), expected
    )


@pytest.mark.parametrize(
    "name", ["PolynomialModel", "ExpRampModel", "CentroidModel"]
)
def test_nonzero_channel_and_explicit_data(name):
    pars = parameters(
        c0=1.0,
        c1=0.01,
        r0=0.01,
        r1=2.0,
        xpos=0.01,
        c0_ch3=1.1,
        r0_ch3=0.02,
        xpos_ch3=0.02,
    )
    data = np.linspace(0.0, 0.1, 11)
    cfg = config(pars, fitted_channels=[3], centroid=data, axis="xpos")
    model = getattr(jm, name)(**cfg)
    assert model.nchannel_fitted == 1
    np.testing.assert_allclose(model.eval(), model.eval(channel=3))
    assert np.isfinite(
        jax.grad(lambda v: jnp.sum(model.eval({"c0_ch3": v})))(1.1)
    )


@pytest.mark.parametrize(
    "fitter,gp",
    [(fitter, gp) for fitter in ("lsq_jax", "optimistix", "nuts")
     for gp in (False, True, "SHO")]
    + [("jaxns", "SHO")],
)
def test_fitters_save_and_reuse_model(tmp_path, fitter, gp):
    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import jax_fitters, jax_lightcurve

    if fitter == "jaxns":
        pytest.importorskip("jaxns.core")
    model, time, flux, unc = composite(gp=gp)
    names = ["c0", "Q"] if gp == "SHO" else ["c0"]
    model.freenames = names
    model.parameters.A = -12.0, "fixed"
    model.parameters.m = -2.0, "fixed"
    if fitter == "jaxns":
        model.parameters.Q = 0.5, "free", 0.5, 0.75, "N"
    log = Logedit(str(tmp_path / "fit.log"))
    lc = jax_lightcurve.LightCurve(
        time,
        flux,
        0,
        1,
        log,
        [list(model.parameters.dict)],
        model.parameters,
        names,
        unc=unc,
        nints=[11],
    )
    meta = SimpleNamespace(
        old_fitparams=None,
        verbose=False,
        isplots_S5=0,
        run_myfuncs=["polynomial"],
        lsq_method="BFGS",
        lsq_tol=1e-8,
        lsq_maxiter=100,
        optimistix_method="BFGS",
        optimistix_rtol=1e-8,
        optimistix_atol=1e-8,
        optimistix_max_steps=256,
        pixelsampling=False,
        nints=[11],
        outputdir=str(tmp_path) + "/",
        eventlabel="synthetic",
        expand=1,
        spec_hw=1,
        bg_hw=2,
        wave_low=np.array([1.0]),
        wave_hi=np.array([2.0]),
        multwhite=False,
        nuts_init_fitter=("optimistix" if fitter == "nuts" and not gp else
                          None),
        ncpu=1,
        chains=1,
        dense_mass=False,
        nuts_regularize_mass_matrix=not gp,
        run_nburn=100,
        run_nsteps=100,
        run_nwalkers=4,
        jaxns_nlive=60,
        jaxns_max_samples=None,
        jaxns_num_samples=500,
        jaxns_remaining_evidence=0.01,
        jaxns_seed=1,
    )
    function = getattr(jax_fitters, fitter + "fitter")
    result = function(lc, model, meta, log)
    np.testing.assert_allclose(result.fit_params[0], 1.01, atol=0.002)
    assert np.isfinite(result.chi2red)
    assert list(tmp_path.glob(f"S5_{fitter}_fitparams*.csv"))
    assert list(tmp_path.glob("S5_*Table_Save*.txt"))
    if fitter == "nuts":
        assert list(tmp_path.glob("S5_nuts_samples*.h5"))
        if not gp:
            assert list(tmp_path.glob("S5_nuts_optimistix_fitparams*.csv"))
        log_text = (tmp_path / "fit.log").read_text()
        assert "Leapfrog steps per posterior draw" in log_text
        assert f"nuts_regularize_mass_matrix={not gp}" in log_text
    if fitter == "jaxns":
        import xarray as xr

        with xr.open_dataset(tmp_path / "S5_jaxns_samples_ch0.h5") as dataset:
            assert np.all(dataset["Q"].values > 0)
        assert "JAXNS log evidence" in (tmp_path / "fit.log").read_text()
    # This failed in the old implementation after optimizer/sampler tracing.
    assert np.all(np.isfinite(result.eval(incl_GP=True)))
    assert result.physeval(interp=True)[0].shape == flux.shape
    # A later fitter updates the original model and its components.
    fitted_flux = np.asarray(result.eval())
    fitted_c0 = result.parameters.c0.value
    model.update([1.05, *result.fit_params[1:]])
    assert result.parameters.c0.value == fitted_c0
    np.testing.assert_allclose(result.eval(), fitted_flux)


@pytest.mark.parametrize("fitter", ["lsq_jax", "optimistix"])
def test_map_does_not_save_after_reaching_iteration_limit(tmp_path, fitter):
    """Check that an iteration-limit failure preserves the initial fit state.

    The optimizer should raise an error and leave the fit products unwritten.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the fit log and any attempted fit products.
    fitter : str
        MAP fitter under test.
    """
    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import jax_fitters

    model, time, flux, unc = composite()
    model.parameters.c0 = 0.99, 'free', 0.8, 1.2, 'U'
    lc = SimpleNamespace(
        time=time, flux=flux, unc=unc, freenames=['c0'], nints=[len(time)],
        nchannel_fitted=1)
    meta = SimpleNamespace(
        old_fitparams=None, verbose=False, isplots_S5=0,
        run_myfuncs=['polynomial'], lsq_method='BFGS', lsq_tol=1e-8,
        lsq_maxiter=0, optimistix_method='BFGS', optimistix_rtol=1e-8,
        optimistix_atol=1e-8, optimistix_max_steps=0,
        outputdir=str(tmp_path) + '/')
    log = Logedit(str(tmp_path / 'fit.log'))

    with pytest.raises(RuntimeError, match=f'{fitter} failed.*BFGS:'):
        getattr(jax_fitters, fitter + "fitter")(lc, model, meta, log)
    assert not list(tmp_path.glob('S5_*'))
    assert model.parameters.c0.value == 0.99


def test_nuts_init_fitter_rejects_non_optimizers(tmp_path):
    """Check that NUTS can only be initialized by a JAX MAP optimizer.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory used as the Stage 5 top directory.
    """
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    meta = S5MetaClass(
        spec_hw=1, bg_hw=2, fit_par='', eventlabel='synthetic',
        fit_method=['nuts'], run_myfuncs=['polynomial'],
        topdir=str(tmp_path), run_nsteps=10, run_nburn=10,
        nuts_init_fitter='nuts')
    with pytest.raises(ValueError, match='nuts_init_fitter'):
        meta.set_defaults()


def test_nuts_trace_plot_splits_posterior_into_saved_figures(tmp_path):
    """Exercise ArviZ conversion and plotting with the supported API."""
    import arviz as az

    from eureka.S5_lightcurve_fitting import plots_s5

    rng = np.random.default_rng(17)
    freenames = ["c0", "c1", "c2"]
    trace = az.from_dict(
        posterior={name: rng.normal(size=(2, 32)) for name in freenames})
    (tmp_path / "figs").mkdir()
    meta = SimpleNamespace(outputdir=str(tmp_path) + "/", hide_plots=True)
    lc = SimpleNamespace(white=True)

    with az.rc_context({"plot.max_subplots": 4}):
        plots_s5.plot_trace(trace, None, lc, freenames, meta)

    figures = list((tmp_path / "figs").glob(
        "fig5305_white_trace_nutsfigure*of2.*"))
    assert len(figures) == 2
    assert all(path.stat().st_size > 0 for path in figures)


@pytest.mark.parametrize("ecc", [0.0, 0.2])
@pytest.mark.parametrize(
    "name", ["SinusoidPhaseCurveModel", "QuasiLambertianPhaseCurve"]
)
def test_phasecurve_keplerian_expectations_for_eccentric_orbits(name, ecc):
    pars = orbit(
        ecc=ecc,
        w=45.0,
        AmpCos1=0.1,
        AmpSin1=0.02,
        AmpCos2=0.01,
        AmpSin2=-0.02,
        quasi_gamma=2.5,
        quasi_offset=10.0,
    )
    cfg = config(
        pars, time=np.linspace(-0.05, 0.95, 31), force_positivity=True
    )
    model = getattr(jm, name)(**cfg)
    from eureka.S5_lightcurve_fitting.models.AstroModel import (PlanetParams,
                                                                get_ecl_midpt,
                                                                true_anomaly)

    astro = PlanetParams(model)
    if ecc == 0.0:
        phi = 2.0 * np.pi * (cfg["time"] - get_ecl_midpt(astro)) / astro.per
    else:
        phi = true_anomaly(astro, cfg["time"]) + np.pi / 4.0 + np.pi / 2.0
    if name == "SinusoidPhaseCurveModel":
        expected = (
            1.0
            + 0.1 * (np.cos(phi) - 1.0)
            + 0.02 * np.sin(phi)
            + 0.01 * (np.cos(2.0 * phi) - 1.0)
            - 0.02 * np.sin(2.0 * phi)
        )
    else:
        expected = np.abs(np.cos((phi + np.deg2rad(10.0)) / 2.0)) ** 2.5
    np.testing.assert_allclose(model.eval(), expected, atol=2e-9)


def test_wavelength_alias_does_not_change_global_fallback():
    pars = parameters(c0=1.0, c0_wl1=3.0)
    model = jm.PolynomialModel(
        **config(
            pars,
            nchannel_fitted=2,
            fitted_channels=[0, 1],
            wl_groups=[1, 0],
            nints=[11, 11],
        )
    )
    np.testing.assert_allclose(
        model.eval(), np.r_[np.full(11, 3.0), np.ones(11)]
    )


@pytest.mark.parametrize('wl_groups, radii', [([1, 0], [0.2, 0.15]),
                                             ([0, 1], [0.1, 0.2])])
def test_transit_resolves_wavelength_alias_before_channel_or_global_radius(
        wl_groups, radii):
    from eureka.S5_lightcurve_fitting.s5_fit import make_longparamlist

    pars = orbit(rp_ch1=0.15, rprs_wl1=0.2)
    meta = SimpleNamespace(multwhite=False, sharedp=True, wl_groups=wl_groups,
                           run_myfuncs=['jaxoplanet'])
    _, _, _, pars = make_longparamlist(meta, pars, 2)
    cfg = config(pars, nchannel_fitted=2, fitted_channels=[0, 1],
                 wl_groups=wl_groups, nints=[11, 11])
    transit = jm.JaxoplanetModel(**cfg)
    astro = jm.AstroModel([transit], **cfg)
    model = jm.CompositeJaxModel([astro], **cfg)
    expected = np.concatenate([
        np.asarray(jm.JaxoplanetModel(**config(orbit(rp=rp))).eval())
        for rp in radii
    ])
    np.testing.assert_allclose(model.eval(), expected)


def test_stage5_does_not_clone_an_orbit_parameter_over_a_channel_alias():
    from eureka.S5_lightcurve_fitting.s5_fit import make_longparamlist

    pars = orbit(rprs_ch1=0.2)
    meta = SimpleNamespace(multwhite=False, sharedp=True, wl_groups=[0, 0],
                           run_myfuncs=['jaxoplanet'])
    parameter_lists, _, _, pars = make_longparamlist(meta, pars, 2)
    assert 'rp' in parameter_lists[0]
    assert 'rprs_ch1' in parameter_lists[1]
    assert 'rp_ch1' not in pars.dict


def test_static_configuration_not_sampled_when_unused():
    model, time, flux, unc = composite()
    model.parameters.unused = 0.5, "free", 0.0, 1.0, "U"
    function = make_numpyro_composite_model(model)
    _, trace = log_density(function, (time, flux, unc), {}, {"c0": 1.01})
    assert "unused" not in trace


def test_log_uniform_bounds_use_natural_log_units():
    model, time, flux, unc = composite()
    model.parameters.c0 = 1.0, "free", np.log(0.8), np.log(1.2), "LU"
    function = make_numpyro_composite_model(model)
    _, trace = log_density(function, (time, flux, unc), {}, {"c0": 1.0})
    distribution = trace["c0"]["fn"]
    np.testing.assert_allclose(distribution.low, 0.8)
    np.testing.assert_allclose(distribution.high, 1.2)


@pytest.mark.parametrize("prior,outside", [
    ((1.0, "free", 0.8, 1.2, "U"), 1.3),
    ((1.0, "free", np.log(0.8), np.log(1.2), "LU"), 1.3),
    ((1.0, "free", 0.0, 0.1, "LN"), -0.5),
    ((1.0, "free", 1.0, 0.05, "N"), -0.5),
])
def test_jax_lnprob_uses_fitted_prior_density(prior, outside):
    """Check the JAX fit diagnostic against the NumPyro log density.

    Parameters
    ----------
    prior : tuple
        EPF entry for ``c0``; normal ``c0`` priors are truncated at zero.
    outside : float
        A ``c0`` value outside the prior support.
    """
    from eureka.S5_lightcurve_fitting.jax_fitters import numpyro_lnprob

    model, time, flux, unc = composite()
    model.parameters.c0 = prior
    function = make_numpyro_composite_model(model, time, flux, unc)
    lc = SimpleNamespace(time=time, flux=flux, unc=unc)
    expected = log_density(function, (time, flux, unc), {}, {"c0": 1.01})[0]
    assert numpyro_lnprob(function, lc, ["c0"], [1.01]) == pytest.approx(
        float(expected))
    assert numpyro_lnprob(function, lc, ["c0"], [outside]) == -np.inf


@pytest.mark.parametrize("fitter", ["lsq_jax", "optimistix"])
def test_map_accepts_log_normal_prior(tmp_path, fitter):
    """Check that a log-normal prior is scored correctly by the MAP fitters.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the fit log and fit products.
    fitter : str
        MAP fitter under test.
    """
    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import jax_fitters, jax_lightcurve

    model, time, flux, unc = composite()
    model.parameters.c0 = 1.0, "free", 0.0, 0.1, "LN"
    log = Logedit(str(tmp_path / "fit.log"))
    lc = jax_lightcurve.LightCurve(
        time, flux, 0, 1, log, [list(model.parameters.dict)],
        model.parameters, ["c0"], unc=unc, nints=[11])
    meta = SimpleNamespace(
        old_fitparams=None, verbose=True, isplots_S5=0,
        run_myfuncs=["polynomial"], lsq_method="BFGS", lsq_tol=1e-8,
        lsq_maxiter=100, optimistix_method="BFGS", optimistix_rtol=1e-8,
        optimistix_atol=1e-8, optimistix_max_steps=256,
        pixelsampling=False, nints=[11],
        outputdir=str(tmp_path) + "/", eventlabel="synthetic", expand=1,
        spec_hw=1, bg_hw=2, wave_low=np.array([1.0]),
        wave_hi=np.array([2.0]), multwhite=False)
    result = getattr(jax_fitters, fitter + "fitter")(lc, model, meta, log)
    np.testing.assert_allclose(result.fit_params[0], 1.01, atol=0.002)
    log_text = (tmp_path / "fit.log").read_text()
    for label in ("Starting lnprob", "Ending lnprob"):
        value = log_text.split(f"{label}: ")[1].split()[0]
        assert np.isfinite(float(value))


@pytest.mark.parametrize("gp", [False, True])
def test_numpy_and_numpyro_likelihood_agree_with_missing_data(gp):
    from eureka.S5_lightcurve_fitting.likelihood import ln_like

    model, time, flux, unc = composite(gp, masked=True)
    names = model.freenames
    values = {key: getattr(model.parameters, key).value for key in names}
    function = make_numpyro_composite_model(model, time, flux, unc)
    _, trace = log_density(function, (time, flux, unc), {}, values)
    observed_log_prob = sum(
        jnp.sum(site["fn"].log_prob(site["value"]))
        for site in trace.values()
        if site["type"] == "sample" and site["is_observed"]
    )
    lc = SimpleNamespace(
        time=time,
        flux=flux,
        unc=unc,
        unc_fit=unc,
        nints=[11],
        multwhite=False,
        nchannel_fitted=1,
    )
    expected = ln_like(list(values.values()), lc, model, names)
    np.testing.assert_allclose(observed_log_prob, expected, atol=1e-10)


@pytest.mark.parametrize("normalize", [False, True])
def test_scalable_matern32_matches_dense_gp(normalize):
    """Keep the same GP and restore prediction order after sorting times."""
    import tinygp
    from tinygp.solvers import QuasisepSolver

    time = np.array([0.04, 0.01, np.nan, 0., 0.025, 0.01, 0.09])
    flux = np.array([1.002, 0.998, 1., 1.001, np.nan, 0.999, 1.003])
    unc = np.linspace(0.0005, 0.0015, len(time))
    fit = jnp.ones(len(time))
    pars = parameters(A=-12., m=-2.)
    lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
    model = jm.GPModel(
        ["Matern32"], ["time"], lc, normalize=normalize,
        **config(pars, time=time, nints=[len(time)]))
    good = np.isfinite(time) & np.isfinite(flux)
    x = time[good]
    if normalize:
        x = (x - x.mean()) / x.std()
    residual = flux[good] - 1.

    def dense_gp(theta):
        log_amp, log_metric = theta
        kernel = jnp.exp(log_amp) * tinygp.kernels.Matern32(
            scale=jnp.exp(2. * log_metric))
        return tinygp.GaussianProcess(kernel, x, diag=unc[good]**2)

    def actual(theta):
        return model.loglikelihood(
            fit, param_dict={"A": theta[0], "m": theta[1]})

    theta = jnp.array([-12., -2.])
    gp, _ = model._channel_gp(0, {"A": theta[0], "m": theta[1]}, time, unc)
    assert isinstance(gp.solver, QuasisepSolver)
    expected = jax.value_and_grad(
        lambda p: dense_gp(p).log_probability(residual))(theta)
    result = jax.jit(jax.value_and_grad(actual))(theta)
    np.testing.assert_allclose(result[0], expected[0], atol=1e-10)
    np.testing.assert_allclose(result[1], expected[1], atol=1e-10)

    prediction = jax.jit(model.eval)(fit)
    np.testing.assert_allclose(
        prediction[good], dense_gp(theta).predict(residual), atol=1e-10)
    assert np.all(np.isnan(prediction[~good]))


@pytest.mark.parametrize("quality", [0.35, 0.5, 0.707, 3.0])
@pytest.mark.parametrize("normalize", [False, True])
def test_sho_backends_match_dense_reference(quality, normalize):
    """Exercise unsorted times, duplicate coordinates, masks and long lags."""
    from scipy.linalg import expm
    from tinygp.solvers import QuasisepSolver

    time = np.array([0.04, 0.01, np.nan, 0., 0.025, 0.01, 200.])
    flux = np.array([1.002, 0.998, 1., 1.001, np.nan, 0.999, 1.003])
    unc = np.linspace(0.0005, 0.0015, len(time))
    fit = np.ones(len(time))
    good = np.isfinite(time) & np.isfinite(flux)
    lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
    pars = parameters(A=-12., m=-2., Q=quality)
    cfg = config(pars, time=time, nints=[len(time)], normalize=normalize)
    x = time[good]
    if normalize:
        x = (x - x.mean()) / x.std()
    omega = np.sqrt(3.) * np.exp(2.)
    drift = np.array([[0., 1.], [-omega**2, -omega / quality]])
    lags = np.abs(x[:, None] - x)
    covariance = np.exp(-12.) * np.array([
        expm(drift * lag)[0, 0] for lag in lags.ravel()
    ]).reshape(lags.shape)
    noisy_cov = covariance + np.diag(unc[good]**2)
    residual = flux[good] - fit[good]
    alpha = np.linalg.solve(noisy_cov, residual)
    expected_logp = -0.5 * (residual @ alpha
                            + np.linalg.slogdet(noisy_cov)[1]
                            + len(x) * np.log(2. * np.pi))
    expected_mu = covariance @ alpha

    functional = jm.GPModel(["SHO"], ["time"], lc, **cfg)
    gp, _ = functional._channel_gp(0, functional._prepare_param_dict(),
                                   time, unc)
    assert isinstance(gp.solver, QuasisepSolver)
    celerite = models.GPModel(["SHO"], ["time"], lc, **cfg)
    tiny = models.GPModel(["SHO"], ["time"], lc, gp_code_name="tinygp", **cfg)
    for model in [functional, tiny, celerite]:
        # celerite2 approximates the repeated root at critical damping.
        tol = 5e-5 if model is celerite and quality == 0.5 else 1e-10
        np.testing.assert_allclose(model.loglikelihood(fit), expected_logp,
                                   rtol=0., atol=tol)
        pred = np.ma.filled(model.eval(fit), np.nan)
        np.testing.assert_allclose(pred[good], expected_mu, rtol=tol,
                                   atol=tol * 0.001)
        assert np.all(np.isnan(pred[~good]))


def test_sho_rejects_invalid_quality():
    model, time, flux, unc = composite(gp="SHO")
    pars = {"c0": 1.003, "A": -12., "m": -2., "Q": -0.1}
    # Test the GP support factor with a prior whose support includes Q < 0.
    model.parameters.Q = 0.5, "free", 0.5, 1.0, "N"
    numpyro_model = make_numpyro_composite_model(model, time, flux, unc)
    density = jax.jit(lambda p: log_density(
        numpyro_model, (time, flux, unc), {}, p)[0])
    assert np.isneginf(density(pars))
    assert np.isfinite(density({**pars, "Q": 0.5}))


@pytest.mark.parametrize(
    "fitter,transit",
    [
        ("lsq", "jaxoplanet"),
        ("lsq_jax", "jaxoplanet"),
        ("optimistix", "jaxoplanet"),
        ("nuts", "jaxoplanet"),
        ("jaxns", "jaxoplanet"),
        ("lsq", "batman_tr"),
    ],
)
def test_stage5_fit_channel_dispatch_and_plot(tmp_path, fitter, transit):
    from astropy.table import Table

    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    if fitter == "jaxns":
        pytest.importorskip("jaxns.core")
    pars = orbit(c0=1.0, c1=0.02)
    pars.c0 = 1.0, "free", 0.9, 1.1, "U"
    if fitter == "jaxns":
        pars.c0 = 1.0, "free", 1.0, 0.02, "N"
    time = np.linspace(-0.05, 0.05, 21)
    truth = jm.JaxoplanetModel(**config(pars, time=time)).eval()
    flux = np.ma.asarray(np.asarray(truth) * (1.01 + 0.02 * time))
    unc = np.ma.asarray(np.full(len(time), 0.001))
    meta = S5MetaClass(
        spec_hw=1,
        bg_hw=2,
        fit_par="",
        fit_method=[fitter],
        eventlabel="synthetic",
        run_myfuncs=[transit, "polynomial"],
        topdir=str(tmp_path),
        inputdir="",
        outputdir=str(tmp_path) + "/",
        sharedp=False,
        whitep=False,
        nints=[len(time)],
        wave_low=np.array([1.0]),
        wave_hi=np.array([2.0]),
        wave=np.array([1.5]),
        isplots_S5=1,
        hide_plots=True,
        verbose=False,
        ncpu=1,
        chains=1,
        run_nburn=100,
        run_nsteps=100,
        lsq_method="BFGS",
        jaxns_nlive=64,
        jaxns_num_samples=600,
        jaxns_remaining_evidence=0.01,
    )
    meta.set_defaults()
    (tmp_path / "figs").mkdir()
    log = Logedit(str(tmp_path / "stage5.log"))
    longnames, titles, names, pars = s5_fit.make_longparamlist(meta, pars, 1)
    s5_fit.fit_channel(
        meta,
        np.ma.asarray(time),
        flux,
        0,
        unc,
        "synthetic",
        pars,
        log,
        longnames,
        "BJD",
        titles,
        names,
        1,
        None,
        None,
        None,
        None,
        None,
    )
    filename = next(tmp_path.glob(f"S5_{fitter}_fitparams*.csv"))
    result = Table.read(filename)
    np.testing.assert_allclose(result["Mean"][0], 1.01, atol=0.002)
    assert list((tmp_path / "figs").glob("fig5101*"))
    if fitter == "jaxns":
        import xarray as xr
        from scipy.stats import norm

        from eureka.S6_planet_spectra import s6_spectra

        # The transit is fixed, so the model is linear in c0. Its normal
        # prior is cut off at zero, 50 standard deviations from the mean.
        sigma = np.sum((np.asarray(truth) / np.asarray(unc)) ** 2) ** -0.5
        marginalized_sigma = np.hypot(sigma, 0.02)
        exact_logz = (norm.logpdf(0, scale=unc).sum()
                      + np.log(np.sqrt(2 * np.pi) * sigma)
                      + norm.logpdf(1.01, loc=1.0, scale=marginalized_sigma))
        with xr.open_dataset(tmp_path / "S5_jaxns_samples_ch0.h5") as dataset:
            logz = dataset.attrs["log_evidence"]
            logz_unc = dataset.attrs["log_evidence_uncertainty"]
            assert abs(logz - exact_logz) < max(0.5, 4 * logz_unc)

        s6_meta = SimpleNamespace(inputdir=meta.outputdir, nspecchan=1,
                                  sharedp=False, y_param="c0",
                                  y_param_basic="c0")
        draws, = s6_spectra.load_s5_saves(s6_meta, log, meta.fit_method)
        s6_spectra.parse_unshared_saves(s6_meta, log, meta.fit_method)
        assert draws.shape == (meta.jaxns_num_samples,)
        np.testing.assert_allclose(s6_meta.spectrum_median, np.median(draws))
        assert np.all(s6_meta.spectrum_err > 0)


@pytest.mark.parametrize("fitter", ["lsq_jax", "lsq"])
@pytest.mark.parametrize("nbin_plot", [None, 10])
def test_phase_variation_plots_skip_masked_exposures(tmp_path, nbin_plot,
                                                     fitter):
    """Check that masked exposures do not break phase-variation figures.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary Stage 5 output directory.
    nbin_plot : int or None
        Number of bins used by the phase-variation figures.
    fitter : str
        Stage 5 fitter used for the JAX models.
    """
    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    pars = orbit(c0=1.0, AmpCos1=0.3)
    pars.c0 = 1.0, "free", 0.9, 1.1, "U"
    time = np.linspace(0.3, 0.7, 41)
    mask = np.zeros(len(time), dtype=bool)
    mask[[0, 5]] = True
    flux = np.ma.array(np.ones_like(time), mask=mask)
    flux.data[mask] = np.nan
    unc = np.ma.array(np.full(len(time), 0.001), mask=mask)
    meta = S5MetaClass(
        spec_hw=1,
        bg_hw=2,
        fit_par="",
        fit_method=[fitter],
        eventlabel="synthetic",
        run_myfuncs=["jaxoplanet", "sinusoid_pc", "polynomial"],
        topdir=str(tmp_path),
        inputdir="",
        outputdir=str(tmp_path) + "/",
        sharedp=False,
        whitep=False,
        nints=[len(time)],
        wave_low=np.array([1.0]),
        wave_hi=np.array([2.0]),
        wave=np.array([1.5]),
        isplots_S5=3,
        nbin_plot=nbin_plot,
        hide_plots=True,
        verbose=False,
        ncpu=1,
        # A gradient-free method avoids platform-dependent BFGS precision
        # loss at the optimum of this noise-free, one-parameter fit.
        lsq_method="Powell",
    )
    meta.set_defaults()
    (tmp_path / "figs").mkdir()
    log = Logedit(str(tmp_path / "stage5.log"))
    longnames, titles, names, pars = s5_fit.make_longparamlist(meta, pars, 1)
    s5_fit.fit_channel(
        meta, np.ma.array(time, mask=mask), flux, 0, unc, "synthetic", pars,
        log, longnames, "BJD", titles, names, 1, None, None, None, None,
        None)
    assert list((tmp_path / "figs").glob("fig5104*"))
    assert list((tmp_path / "figs").glob("fig5304*"))


def test_jax_template_pair_loads_and_fits(tmp_path):
    """Check that the JAX demo ECF/EPF pair runs both JAX fitters.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary Stage 5 output directory.
    """
    from pathlib import Path

    from astropy.table import Table

    from eureka.lib.logedit import Logedit
    from eureka.lib.readEPF import Parameters
    from eureka.S5_lightcurve_fitting import s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    demos = str(Path(__file__).resolve().parents[1] / "demos" / "JWST")
    time = np.linspace(57394.524 - 0.12, 57394.524 + 0.12, 81)
    meta = S5MetaClass(
        folder=demos, file="S5_jax_template.ecf", eventlabel="synthetic",
        topdir=str(tmp_path), inputdir="", outputdir=str(tmp_path) + "/",
        isplots_S5=0, verbose=False, run_nburn=50, run_nsteps=50, chains=1,
        spec_hw=1, bg_hw=2, sharedp=False, whitep=False, nints=[len(time)],
        wave_low=np.array([1.0]), wave_hi=np.array([2.0]),
        wave=np.array([1.5]))
    meta.set_defaults()
    fitters = ("lsq_jax", "nuts")
    assert all(fitter in meta.fit_method for fitter in fitters)
    params = Parameters(demos, meta.fit_par)

    truth = np.asarray(jm.JaxoplanetModel(**config(params, time=time)).eval())
    rng = np.random.default_rng(0)
    flux = np.ma.asarray(1.015 * truth + rng.normal(0., 2e-4, len(time)))
    unc = np.ma.asarray(np.full(len(time), 2e-4))
    log = Logedit(str(tmp_path / "stage5.log"))
    longnames, titles, names, params = s5_fit.make_longparamlist(
        meta, params, 1)
    s5_fit.fit_channel(
        meta, np.ma.asarray(time), flux, 0, unc, "synthetic", params, log,
        longnames, "BMJD_TDB", titles, names, 1, None, None, None, None,
        None)
    for fitter in fitters:
        result = Table.read(next(tmp_path.glob(f"S5_{fitter}_fitparams*")))
        rp = result["Mean"][list(result["Parameter"]).index("rp")]
        np.testing.assert_allclose(rp, 0.148, atol=0.005)


@pytest.mark.parametrize("multwhite", [False, True])
def test_common_mode_jit_and_analytic_values(tmp_path, multwhite):
    from astropy.table import Table

    from eureka.lib.logedit import Logedit

    time = np.linspace(0.0, 0.1, 11)
    if multwhite:
        time = np.r_[time, np.linspace(0.2, 0.3, 7)]
    common = np.sin(time)
    path = tmp_path / "common.ecsv"
    Table({"common": common}).write(path, format="ascii.ecsv")
    meta = SimpleNamespace(
        common_mode_file=str(path), common_mode_name="common", verbose=False
    )
    log = Logedit(str(tmp_path / "common.log"))
    pars = parameters(cm1=0.02, cm2=0.01, cm1_ch1=0.03)
    cfg = config(
        pars,
        time=time,
        multwhite=multwhite,
        nchannel_fitted=2,
        fitted_channels=[0, 1],
        nints=[11, 7 if multwhite else 11],
    )
    model = jm.CommonModeModel(meta, log, **cfg)
    centered = common - common.mean()
    x0, x1 = (
        (centered[:11], centered[11:]) if multwhite else (centered, centered)
    )
    expected = np.r_[
        1.0 + 0.02 * x0 + 0.01 * x0**2, 1.0 + 0.03 * x1 + 0.01 * x1**2
    ]
    np.testing.assert_allclose(model.eval(), expected)
    np.testing.assert_allclose(
        jax.jit(lambda v: model.eval(param_dict={"cm1": v}))(0.02),
        expected,
    )
    derivative = jax.grad(
        lambda v: jnp.sum(model.eval(param_dict={"cm1": v}))
    )(0.02)
    assert np.isfinite(derivative)


@pytest.mark.parametrize("jax_first", [True, False])
def test_mixed_model_multiplication(jax_first):
    pars = orbit(c0=1.01, c1=0.02)
    time = np.linspace(-0.05, 0.05, 11)
    cfg = config(pars)
    trend = jm.PolynomialModel(**cfg)
    transit = models.BatmanTransitModel(**cfg)
    expected = np.asarray(trend.eval()) * np.asarray(transit.eval())
    mixed = trend * transit if jax_first else transit * trend
    assert isinstance(mixed, models.CompositeModel)
    assert not isinstance(mixed, jm.CompositeJaxModel)
    mixed.time = time
    np.testing.assert_allclose(mixed.eval(), expected)


@pytest.mark.parametrize("gp", [False, True, "SHO"])
@pytest.mark.parametrize("multwhite", [False, True])
def test_multichannel_numpyro_and_gp_predictions(gp, multwhite):
    model, _, _, _ = composite(gp=gp)
    pars = model.parameters
    pars.c0_ch1 = 1.02, "free", 0.8, 1.2, "U"
    pars.scatter_mult = 1.2, "fixed"
    pars.scatter_mult_ch1 = 1.5, "fixed"
    if gp == "SHO":
        pars.Q_wl4 = 0.8, "free", 0.1, 3.0, "U"
    t = np.linspace(-0.05, 0.05, 11)
    nints = [11, 7 if multwhite else 11]
    time = np.r_[t, np.linspace(0.2, 0.3, 7)] if multwhite else t
    flux = np.r_[
        1.01 + 0.02 * t,
        1.02 + 0.02 * (np.linspace(0.2, 0.3, 7) if multwhite else t),
    ]
    unc = np.full(len(flux), 0.001)
    cfg = config(
        pars,
        time=time,
        nints=nints,
        multwhite=multwhite,
        nchannel_fitted=2,
        fitted_channels=[0, 1],
        wl_groups=[0, 4],
    )
    components = [jm.PolynomialModel(**cfg)]
    if gp:
        lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
        kernel = "SHO" if gp == "SHO" else "Matern32"
        components.append(jm.GPModel([kernel], ["time"], lc, **cfg))
    model = jm.CompositeJaxModel(components, **cfg, flux=flux, lc_unc=unc)
    names = ["c0", "c0_ch1", "A", "m"] if gp else ["c0", "c0_ch1"]
    if gp == "SHO":
        names += ["Q", "Q_wl4"]
    model.freenames = names
    values = {key: getattr(pars, key).value for key in names}
    function = make_numpyro_composite_model(model, time, flux, unc)

    def density(parameters):
        return log_density(function, (time, flux, unc), {}, parameters)[0]

    result, gradient = jax.jit(jax.value_and_grad(density))(values)
    assert np.isfinite(result)
    assert all(np.isfinite(v) for v in gradient.values())
    if gp == "SHO":
        assert abs(gradient["Q"]) > 1e-10
        assert abs(gradient["Q_wl4"]) > 1e-10
    prediction = model.eval(incl_GP=True)
    assert prediction.shape == flux.shape
    np.testing.assert_allclose(
        model.eval(channel=1, incl_GP=True), prediction[nints[0]:]
    )


@pytest.mark.parametrize("gp", [False, True])
def test_masked_scatter_gradient_and_first_trace_purity(gp):
    model, time, flux, unc = composite(gp=gp, masked=True)
    model.parameters.scatter_mult = 1.0, "free", 0.5, 2.0, "U"
    model.freenames = model.freenames + ["scatter_mult"]
    values = {
        name: getattr(model.parameters, name).value for name in model.freenames
    }
    function = make_numpyro_composite_model(model, time, flux, unc)

    def density(parameters):
        return log_density(function, (time, flux, unc), {}, parameters)[0]

    with jax.checking_leaks():
        result = jax.jit(jax.value_and_grad(density))(values)
    assert np.isfinite(result[0])
    assert all(np.isfinite(v) for v in result[1].values())


@pytest.mark.parametrize("option", ["pixelsampling", "compute_ltt"])
def test_starry_unsupported_options_raise(option):
    with pytest.raises(NotImplementedError):
        jm.JaxoplanetStarryModel(**config(orbit(), **{option: True}))


def test_starry_starspot_plot(tmp_path):
    from eureka.S5_lightcurve_fitting.plots_s5 import plot_starry_star

    pars = orbit(spotrad=0.1, spotlat=20.0, spotlon=10.0, spotcon=0.5)
    star = jm.JaxoplanetStarryModel(**config(pars, ydeg=2))
    astro = jm.AstroModel([star], **config(pars))
    model = jm.CompositeJaxModel([astro], **config(pars))
    lc = SimpleNamespace(fitted_channels=[0], white=False, nchannel=1)
    meta = SimpleNamespace(outputdir=str(tmp_path) + "/", hide_plots=True)
    (tmp_path / "figs").mkdir()
    plot_starry_star(lc, model, meta, "lsq_jax")
    assert list((tmp_path / "figs").glob("fig5308*"))


def test_sparse_ramp_and_high_step_indices():
    pars = parameters(r0_wl1=0.02, r3=0.1, step12=0.01, steptime12=0.03)
    cfg = config(pars, wl_groups=[1])
    ramp = jm.ExpRampModel(**cfg)
    np.testing.assert_allclose(ramp.eval(), 1.02)
    step = jm.StepModel(**cfg)
    expected = 1.0 + 0.01 * (step.time >= 0.03)
    np.testing.assert_allclose(step.eval(), expected)


def test_planet_parameterizations_override_global_defaults():
    pars = orbit(ecosw_pl1=0.2, esinw_pl1=0.1, b_pl1=0.4,
                 rprs_pl1=0.05, ars_pl1=9.0, fpfs_pl1=0.003,
                 rprs_pl1_wl2=0.07, rprs_ch1=0.12)
    model = jm.JaxModel(**config(pars, nchannel_fitted=2,
                                 fitted_channels=[0, 1], wl_groups=[0, 2]))
    params = model._prepare_param_dict()
    first = compute_astroparams(params, channel=1, wl=2)
    second = compute_astroparams(params, channel=1, pid=1, wl=2)
    np.testing.assert_allclose(first['rp'], 0.12)
    np.testing.assert_allclose(second['rp'], 0.07)
    np.testing.assert_allclose(second['a'], 9.0)
    cosi = (0.4 / 9.) * (1. + 0.1) / (1. - 0.2**2 - 0.1**2)
    np.testing.assert_allclose(second['inc'], np.rad2deg(np.arccos(cosi)))
    np.testing.assert_allclose(second['ecc'], np.hypot(0.2, 0.1))
    np.testing.assert_allclose([second['ecosw'], second['esinw']], [0.2, 0.1])
    np.testing.assert_allclose(second['fp'], 0.003)


def test_starry_harmonics_accept_documented_and_legacy_names():
    time = np.linspace(0.15, 0.85, 11)
    pars = orbit(Y10=0.1, Y1_0_pl1_ch1=0.3, Y11_pl1_wl2=0.2,
                 **{'Y1_-1_pl1_ch1': 0.15})
    cfg = config(pars, time=time, ydeg=1, num_planets=2, nchannel_fitted=2,
                 fitted_channels=[0, 1], wl_groups=[0, 2])
    star = jm.JaxoplanetStarryModel(**cfg)
    params = star._prepare_param_dict()
    astro = compute_astroparams(params, channel=1, pid=1)
    np.testing.assert_allclose([astro['Y1_0'], astro['Y1_1'], astro['Y1_-1']],
                               [0.3, 0.2, 0.15])
    # Changing the fitted harmonic must change the planetary light curve.

    def evaluate(value):
        return star.eval({'Y1_0_pl1_ch1': value}, channel=1)

    assert not np.allclose(evaluate(0.0), evaluate(0.3))
    legacy = jm.JaxoplanetStarryModel(**config(orbit(Y10=0.3), time=time))
    documented = jm.JaxoplanetStarryModel(**config(orbit(Y1_0=0.3), time=time))
    np.testing.assert_allclose(legacy.eval(), documented.eval())


@pytest.mark.parametrize('ydeg', [None, 0])
def test_starry_requires_positive_degree_for_spots(ydeg):
    with pytest.raises(ValueError, match='ydeg > 0'):
        jm.JaxoplanetStarryModel(**config(orbit(spotrad=0.1), ydeg=ydeg))


@pytest.mark.parametrize('gp', [False, True])
def test_absolute_scatter_retains_missing_original_uncertainties(gp):
    model, time, flux, unc = composite(gp, masked=True)
    unc[:] = np.nan
    model.parameters.scatter_ppm = 1000., 'free', 100., 2000., 'U'
    values = {key: getattr(model.parameters, key).value
              for key in model.freenames}
    values['scatter_ppm'] = 1000.
    function = make_numpyro_composite_model(model, time, flux, unc)
    good = np.isfinite(time) & np.isfinite(flux)
    _, trace = log_density(function, (time, flux, unc), {}, values)
    if gp:
        np.testing.assert_equal(trace['obs_0']['value'].size, good.sum())
    else:
        np.testing.assert_array_equal(trace['obs']['fn']._mask, good)
    density = jax.jit(lambda p: log_density(
        function, (time, flux, unc), {}, p)[0])
    assert np.isfinite(density(values))
    assert density({**values, 'c0': 1.01}) > density(values)


@pytest.mark.parametrize('name', ['osc_per_decay', 'osc_per_decay_ch1',
                                  'osc_per_decay_pl1_wl2'])
def test_oscillator_decay_normal_prior_allows_negative_values(name):
    pars = parameters()
    setattr(pars, name, (-0.5, 'free', -0.5, 1., 'N'))
    model = jm.JaxModel(**config(pars))
    prior = model._prior_distribution(getattr(pars, name), name)
    assert np.isfinite(prior.log_prob(-0.5))


@pytest.mark.parametrize('kernel', ['Matern32', 'ExpSquared'])
@pytest.mark.parametrize('multwhite', [False, True])
def test_ordinary_tinygp_default_uncertainties_are_channel_specific(
        kernel, multwhite):
    time = np.array([0.2, 0., 0.1])
    if multwhite:
        time = np.r_[time, [0.3, 0.1, 0.2, 0.]]
    nints = [3, 4 if multwhite else 3]
    unc = np.arange(1., sum(nints) + 1) * 0.001
    lc = SimpleNamespace(flux=np.ones(len(unc)), unc=unc, unc_fit=unc)
    cfg = config(parameters(A=-12., m=-2.), time=time, nints=nints,
                 nchannel_fitted=2, fitted_channels=[0, 1],
                 multwhite=multwhite)
    model = models.GPModel([kernel], ['time'], lc,
                           gp_code_name='tinygp', **cfg)
    good = np.arange(nints[1]) != 1
    implicit = model.setup_GP(1, good=good)
    explicit = model.setup_GP(1, unc[nints[0]:][good], good)
    np.testing.assert_allclose(implicit.variance, explicit.variance)
    fit = np.ones(len(unc))
    fit[-1] = np.nan
    assert model.loglikelihood(fit) == -np.inf


@pytest.mark.parametrize('gp', [False, True])
def test_absolute_scatter_mask_is_channel_specific(gp):
    time = np.linspace(-0.05, 0.05, 5)
    flux = np.ones(10)
    unc = np.r_[0.001, np.nan, 0.001, 0.001, 0.001, np.full(5, np.nan)]
    pars = parameters(c0=1., scatter_mult=1., A=-12., m=-2.)
    pars.scatter_ppm_wl2 = 1000., 'free', 100., 2000., 'U'
    cfg = config(pars, time=time, nints=[5, 5], nchannel_fitted=2,
                 fitted_channels=[0, 1], wl_groups=[0, 2])
    components = [jm.PolynomialModel(**cfg)]
    if gp:
        lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
        components.append(jm.GPModel(['Matern32'], ['time'], lc, **cfg))
    model = jm.CompositeJaxModel(components, **cfg, flux=flux, lc_unc=unc)
    function = make_numpyro_composite_model(model, time, flux, unc)
    for ppm in (1000., 1500.):
        _, trace = log_density(function, (time, flux, unc), {},
                               {'scatter_ppm_wl2': ppm})
        if gp:
            assert trace['obs_0']['value'].size == 4
            assert trace['obs_1']['value'].size == 5
        else:
            np.testing.assert_array_equal(trace['obs']['fn']._mask,
                                          np.r_[np.isfinite(unc[:5]),
                                                np.ones(5, dtype=bool)])


def test_mixed_stage5_transit_uses_wavelength_groups(tmp_path, monkeypatch):
    from eureka.lib.logedit import Logedit
    from eureka.S5_lightcurve_fitting import jax_lightcurve, s5_fit
    from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

    time = np.linspace(-0.05, 0.05, 11)
    pars = orbit(rp_wl1=0.2)
    meta = S5MetaClass(
        spec_hw=1, bg_hw=2, fit_par='', fit_method=['lsq'],
        eventlabel='synthetic', run_myfuncs=['jaxoplanet', 'batman_ecl'],
        topdir=str(tmp_path), inputdir='', outputdir=str(tmp_path) + '/',
        sharedp=True, whitep=False, nints=[len(time)] * 2,
        wave_low=np.array([1., 2.]), wave_hi=np.array([2., 3.]),
        wave=np.array([1.5, 2.5]), isplots_S5=0, hide_plots=True)
    meta.set_defaults()
    meta.wl_groups = [0, 1]
    checked = []

    def check_fit(self, model, meta, log, fitter):
        transit = next(c for c in model.components[-1].components
                       if isinstance(c, jm.JaxoplanetModel))
        expected = jm.JaxoplanetModel(**config(orbit(rp=0.2), time=time))
        np.testing.assert_allclose(transit.eval(channel=1), expected.eval())
        checked.append(True)

    monkeypatch.setattr(jax_lightcurve.LightCurve, 'fit', check_fit)
    log = Logedit(str(tmp_path / 'stage5.log'))
    longnames, titles, names, pars = s5_fit.make_longparamlist(meta, pars, 2)
    flux = np.ma.asarray(np.ones(2 * len(time)))
    unc = np.ma.asarray(np.full(flux.shape, 0.001))
    s5_fit.fit_channel(meta, np.ma.asarray(time), flux, 0, unc, 'synthetic',
                       pars, log, longnames, 'BJD', titles, names, 2,
                       None, None, None, None, None)
    assert checked == [True]


def test_scoped_orbit_alias_does_not_shift_calibration_keys(tmp_path):
    from eureka.S5_lightcurve_fitting.s5_fit import make_longparamlist

    pars = parameters(rp=0.1, rprs_wl1=0.15, u1=0.2, u2=0.1, t0=0.,
                      per=1., a=8., inc=87., Rs=1., limb_dark='quadratic',
                      spotrad=0.1, spotcon=0.8, spotlat=12.)
    meta = SimpleNamespace(multwhite=False, sharedp=True, wl_groups=[0, 1],
                           run_myfuncs=['starry'])
    names, titles, free, pars = make_longparamlist(meta, pars, 2)
    contrasts = tmp_path / 'contrasts.txt'
    np.savetxt(contrasts, [0.61, 0.73])
    jm.JaxoplanetStarryModel(**config(
        pars, nchannel_fitted=2, fitted_channels=[0, 1], wl_groups=[0, 1],
        nints=[11, 11], paramtitles=titles, longparamlist=names,
        freenames=free,
        ld_from_file='ld.csv', ld_coeffs=np.array([[.31, .19], [.28, .14]]),
        ydeg=1, spotcon_file=contrasts))
    assert pars.t0.value == 0.
    assert pars.u1.value == 0.31
    assert pars.u2.value == 0.19
    assert pars.spotlat.value == 12.
    assert pars.spotcon.value == 0.61
    assert pars.spotcon_ch1.value == 0.73


@pytest.mark.parametrize('b', [0.4, 1.02])
def test_eccentric_impact_parameter_matches_explicit_inclination(b):
    cosi = b / 8. * (1. + .4) / (1. - .4**2)
    inc = np.rad2deg(np.arccos(cosi))
    common = dict(ecc=.4, w=90., a=8., rp=.1, t0=0., per=1., Rs=1.,
                  limb_dark='uniform')
    time = np.linspace(-.04, .04, 103)
    cfg_b = config(parameters(b=b, **common), time=time)
    model_b = jm.JaxoplanetModel(**cfg_b)
    cfg_inc = config(orbit(inc=inc, **common), time=time)
    model_inc = jm.JaxoplanetModel(**cfg_inc)
    np.testing.assert_allclose(model_b.eval(), model_inc.eval(), atol=1e-12)
    astro = compute_astroparams(model_inc._prepare_param_dict())
    np.testing.assert_allclose(astro['b'], b, atol=1e-14)


@pytest.mark.parametrize('ecc', [0., 1e-8, .25])
def test_phase_curve_uses_fitted_eclipse_at_any_eccentricity(ecc):
    pars = orbit(ecc=ecc, w=35., t_secondary=.6, AmpSin1=.15)
    model = jm.SinusoidPhaseCurveModel(**config(pars, time=np.array([.6])))
    np.testing.assert_allclose(model.eval(), [1.], atol=1e-12)


@pytest.mark.parametrize('gp', [False, True])
def test_phase_positivity_rejects_unphysical_draw(gp):
    time = np.linspace(-.13, .13, 31)
    flux = np.full(time.shape, 1.002)
    unc = np.full_like(time, .0001)
    pars = orbit(A=-15., m=-2.)
    pars.AmpCos1 = .1, 'free', 0., 1., 'U'
    cfg = config(pars, time=time, nints=[len(time)], freenames=['AmpCos1'],
                 force_positivity=True)
    phase = jm.SinusoidPhaseCurveModel(**cfg)
    components = [jm.AstroModel([phase], **cfg)]
    if gp:
        lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc)
        components.append(jm.GPModel(['Matern32'], ['time'], lc, **cfg))
    model = jm.CompositeJaxModel(components, **cfg, flux=flux, lc_unc=unc)
    density = make_numpyro_composite_model(model)
    data = (time, flux, unc)
    # This proposal returned a flat curve of one under the former penalty.
    old_grid = np.linspace(0., 2. * np.pi, 1000)
    invalid = (1. + 1e-6) / (1. - np.min(np.cos(old_grid)))
    assert np.isfinite(log_density(density, data, {}, {'AmpCos1': 0.})[0])
    assert np.isfinite(log_density(density, data, {}, {'AmpCos1': .5})[0])
    assert log_density(density, data, {}, {'AmpCos1': invalid})[0] == -np.inf
    # This narrower negative interval falls between samples of the old grid.
    near_boundary = log_density(density, data, {}, {'AmpCos1': .500000001})[0]
    assert near_boundary == -np.inf


def test_ordinary_tinygp_uses_fixed_and_group_scatter():
    from eureka.S5_lightcurve_fitting.likelihood import ln_like

    time = np.linspace(0., .1, 6)
    unc = np.full(12, .001)
    flux = np.r_[np.ones(6), 1. + .002 * np.array([1, -1] * 3)]
    pars = parameters(A=-15., m=-2., c0=1., scatter_mult=2.)
    pars.scatter_mult_wl2 = 1., 'free', .1, 10., 'U'
    cfg = config(pars, time=time, nints=[6, 6], fitted_channels=[0, 1],
                 nchannel_fitted=2, freenames=['scatter_mult_wl2'],
                 wl_groups=[0, 2])
    lc = SimpleNamespace(flux=flux, unc=unc, unc_fit=unc.copy(), time=time,
                         nints=[6, 6], nchannel_fitted=2)
    gp = models.GPModel(['Matern32'], ['time'], lc, gp_code_name='tinygp',
                        **cfg)
    model = models.CompositeModel([jm.PolynomialModel(**cfg), gp], **cfg)
    values = [ln_like([mult], lc, model, cfg['freenames'])
              for mult in (1., 4.)]
    assert values[0] != pytest.approx(values[1])
    np.testing.assert_allclose(lc.unc_fit, np.repeat([.002, .004], 6))
    np.testing.assert_allclose(gp.unc_fit, lc.unc_fit)
