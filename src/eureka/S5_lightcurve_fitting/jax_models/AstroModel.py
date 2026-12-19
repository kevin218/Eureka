import inspect
import re
from typing import Any, Dict, List, Optional

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxoplanet.core.kepler import kepler

from ...lib.split_channels import split
from ...lib.util import canonicalize_harmonic_parameters
from ..limb_darkening_fit import ld_profile
# Importing these here to give access to other differentiable models
from ..models.AstroModel import get_ecl_midpt, true_anomaly  # NOQA: F401, E501
from .JaxModel import ASTRO_PARAMETER_GROUPS, JaxModel

# Offset applied to esinw only when ecosw = esinw = 0.
CIRCULAR_ESINW_SHIFT = 1e-10


def compute_astroparams(
    param_dict: Dict[str, Any],
    channel: int = 0,
    pid: int = 0,
    require_radius: bool = True,
    *,
    default_fp: float = 0.,
    wl: int = 0,
) -> Dict[str, Any]:
    """Compute derived astrophysical parameters for a planet and channel.

    Parameters
    ----------
    param_dict : dict
        Dictionary of model parameters. Keys may include global, per-planet,
        per-channel, or per-planet-per-channel names, e.g.:
        ``per``, ``per_pl1``, ``per_pl1_ch2``.
    channel : int; optional
        Channel index to select channel-specific parameters. Defaults to 0.
    pid : int; optional
        Planet ID index to select planet-specific parameters. Defaults to 0.
    require_radius : bool; optional
        Require a radius for transit models. Phase-only models set False.
    default_fp : float; optional
        Flux scale to use when neither ``fp`` nor ``fpfs`` is specified.
    wl : int; optional
        Wavelength group for resolving alternate orbital parameterizations.

    Returns
    -------
    astro : dict
        Dictionary of derived and harmonized astrophysical parameters.
        Contains core orbital parameters, limb-darkening coefficients,
        Harmonica shape coefficients, and optional phase-curve / spot
        parameters where defined.
    """
    param_dict = canonicalize_harmonic_parameters(param_dict)
    astro: Dict[str, Any] = {}

    pid_suffix = f"_pl{pid}" if pid != 0 else ""
    ch_suffix = f"_ch{channel}" if channel != 0 else ""

    suffixes = (pid_suffix + ch_suffix, pid_suffix, ch_suffix, '')
    wl_suffix = f'_wl{wl}' if wl else ch_suffix
    group_suffixes = (pid_suffix + wl_suffix, pid_suffix + ch_suffix,
                      pid_suffix, wl_suffix, ch_suffix, '')

    def get_param(base_name: str, default: float = None, *,
                  candidates=suffixes) -> Any:
        """Return the most specific matching parameter from param_dict."""
        for suffix in candidates:
            key = base_name + suffix
            if key in param_dict:
                return param_dict[key]
        return default

    def get_group(*names):
        """Resolve competing parameterizations at the same specificity."""
        for suffix in group_suffixes:
            values = {name: param_dict.get(name + suffix) for name in names}
            if any(value is not None for value in values.values()):
                return values
        return dict.fromkeys(names)

    # Core orbital and eclipse parameters
    for name in ('t0', 'per', 'w', 't_secondary'):
        astro[name] = get_param(name)
    for names in ASTRO_PARAMETER_GROUPS:
        astro.update(get_group(*names))

    # Limb-darkening
    for i in range(1, 5):
        astro[f"u{i}"] = get_param(f"u{i}")

    # Resolve aliases before deriving inclination or Fourier coefficients.
    if astro['a'] is None:
        astro['a'] = astro['ars']
    if astro['rp'] is None:
        astro['rp'] = astro['rprs']

    # Harmonica shape coefficients: a1, b1, a2, b2, ..., aN, bN
    ab_keys = [
        k for k in param_dict
        if re.fullmatch(r"[ab][0-9]+(_pl[0-9]+)?(_ch[0-9]+)?", k)
    ]
    ab_keys = {k.split('_')[0] for k in ab_keys}
    ab_keys = sorted(
        ab_keys,
        key=lambda s: (int(re.findall(r"[0-9]+", s)[0]), s[0]),
    )

    ab_coeffs: List[Any] = []
    if astro["rp"] is not None:
        ab_coeffs.append(astro["rp"])
    if ab_keys:
        max_order = max(int(k[1:]) for k in ab_keys)
        ab_coeffs.extend(get_param(f'{prefix}{i}', default=0.)
                         for i in range(1, max_order + 1)
                         for prefix in ('a', 'b'))
    astro["ab"] = jnp.array(ab_coeffs) if ab_coeffs else jnp.array([])

    # POET phase curve parameters
    for k in ["cos1_amp", "cos1_off", "cos2_amp", "cos2_off"]:
        astro[k] = get_param(k, default=0.)

    # Sinusoidal phase curve parameters
    for k in ["AmpCos1", "AmpSin1", "AmpCos2", "AmpSin2"]:
        astro[k] = get_param(k, default=0.)

    # Quasi-Lambertian parameters
    astro["quasi_gamma"] = get_param("quasi_gamma", default=0.)
    astro["quasi_offset"] = get_param("quasi_offset", default=0.)

    # Identify which spot indices exist in param_dict for this planet/channel.
    # We let `get_param` handle _ch# suffixes, so here we only look at the
    # base names without _ch/_pl.
    spot_indices: List[int] = []
    for key in param_dict.keys():
        # Match spotrad, spotrad1, spotrad2, ... (ignore any _ch/_pl in key)
        m = re.match(r"^(spotrad)([0-9]*)(?:_pl[0-9]+)?(?:_ch[0-9]+)?$", key)
        if m is None:
            continue
        idx_str = m.group(2)
        idx = 0 if idx_str == "" else int(idx_str)
        if idx not in spot_indices:
            spot_indices.append(idx)
    spot_indices.sort()
    astro["nspots"] = len(spot_indices)

    for sidx in spot_indices:
        suffix = "" if sidx == 0 else str(sidx)
        astro[f"spotrad{suffix}"] = get_param(f"spotrad{suffix}", default=0.)
        astro[f"spotlat{suffix}"] = get_param(f"spotlat{suffix}", default=0.)
        astro[f"spotlon{suffix}"] = get_param(f"spotlon{suffix}", default=0.)
        astro[f"spotcon{suffix}"] = get_param(f"spotcon{suffix}", default=1.)

    # Global star-spot geometry (with defaults)
    astro["spotstari"] = get_param("spotstari", default=90.)
    astro["spotstarobl"] = get_param("spotstarobl", default=0.)
    astro["spotrot"] = get_param("spotrot", default=1e12)
    astro["spotnpts"] = get_param("spotnpts")

    # Additional pixel map and Ylm harmonics, including legacy compact names.
    for key in param_dict:
        root = re.sub(r'(?:_(?:pl|ch|wl)\d+)+$', '', key)
        if root.startswith('pixel') or re.fullmatch(r'Y\d+_-?\d+', root):
            value = get_param(root)
            if value is not None:
                astro[root] = value

    # Eccentricity / argument-of-periastron conversions. A vector component
    # may inherit the other component from a less specific parameter.
    if astro['ecc'] is None:
        for name in ('ecosw', 'esinw'):
            if astro[name] is None:
                astro[name] = get_param(name, candidates=group_suffixes)
    if (
        astro.get("ecc") is None
        and astro.get("ecosw") is not None
        and astro.get("esinw") is not None
    ):
        ecosw = astro["ecosw"]
        esinw = astro["esinw"]
        # The norm and arctan2 have undefined derivatives at the circular
        # point. There, shift esinw by a negligible amount so the downstream
        # (ecc, w) parameterization stays differentiable. The shift is
        # additive, so derivatives with respect to both vector components
        # match the circular-limit values of the orbital model.
        circular = (ecosw**2 + esinw**2) == 0.
        esinw = esinw + jnp.where(circular, CIRCULAR_ESINW_SHIFT, 0.)
        astro["ecc"] = jnp.sqrt(ecosw**2 + esinw**2)
        astro["w"] = jnp.arctan2(esinw, ecosw) * 180. / jnp.pi
        astro["circular"] = circular
    elif astro.get("ecc") is not None:
        if astro['w'] is None:
            astro['w'] = 90.
        ecc = astro["ecc"]
        w_rad = astro["w"] * jnp.pi / 180.
        astro["ecosw"] = ecc * jnp.cos(w_rad)
        astro["esinw"] = ecc * jnp.sin(w_rad)
        astro["circular"] = ecc == 0.
    elif astro.get("ecc") is None:
        # Default to circular orbit
        astro["ecc"] = 0.
        astro["w"] = 90.
        astro["ecosw"] = 0.
        astro["esinw"] = 0.
        astro["circular"] = True

    # Impact parameter / inclination conversion
    if (
        astro.get("b") is None
        and astro.get("a") is not None
        and astro.get("inc") is not None
    ):
        astro["b"] = astro["a"] * jnp.cos(astro["inc"] * jnp.pi / 180.)
    elif (
        astro.get("inc") is None
        and astro.get("a") is not None
        and astro.get("b") is not None
    ):
        astro["inc"] = (
            jnp.arccos(astro["b"] / astro["a"]) * 180. / jnp.pi
        )
    elif (
        astro.get("inc") is None and
        (astro.get("b") is None or astro.get("a") is None)
    ):
        raise AssertionError(
            'Either "inc" or "b" and "a" must be defined in parameters.'
        )

    # Harmonize radius and a/Rs variants
    if astro.get("rprs") is None and astro.get("rp") is not None:
        astro["rprs"] = astro["rp"]
    elif astro.get("rp") is None and astro.get("rprs") is not None:
        astro["rp"] = astro["rprs"]
    elif (require_radius and astro.get("rp") is None
          and astro.get("rprs") is None):
        raise AssertionError(
            'At least one of "rp" or "rprs" must be defined in parameters.'
        )

    if astro.get("rprs2") is None and astro.get("rp2") is not None:
        astro["rprs2"] = astro["rp2"]
    if astro.get("rp2") is None and astro.get("rprs2") is not None:
        astro["rp2"] = astro["rprs2"]

    if astro.get("ars") is None and astro.get("a") is not None:
        astro["ars"] = astro["a"]
    elif astro.get("a") is None and astro.get("ars") is not None:
        astro["a"] = astro["ars"]
    elif astro.get("a") is None and astro.get("ars") is None:
        raise AssertionError(
            'At least one of "a" or "ars" must be defined in parameters.'
        )

    if astro.get("fpfs") is None and astro.get("fp") is not None:
        astro["fpfs"] = astro["fp"]
    elif astro.get("fp") is None and astro.get("fpfs") is not None:
        astro["fp"] = astro["fpfs"]
    elif astro.get("fp") is None and astro.get("fpfs") is None:
        astro["fp"] = astro["fpfs"] = default_fp

    # Stellar radius
    astro["Rs"] = get_param("Rs")

    # spotrot fallback
    astro["fleck_fast"] = astro['spotrot'] == 1e12

    # Derived angle versions
    astro["inc_rad"] = astro["inc"] * jnp.pi / 180.
    astro["w_rad"] = astro["w"] * jnp.pi / 180.

    if param_dict.get("limb_dark") == "kipping2013":
        # Handle Kipping2013 transformation if needed
        q1 = astro["u1"]
        q2 = astro["u2"]
        astro["u1"] = 2. * jnp.sqrt(q1) * q2
        astro["u2"] = jnp.sqrt(q1) * (1. - 2. * q2)
        astro["u"] = jnp.array([astro["u1"], astro["u2"]])
    else:
        # Only the coefficients used by the declared law are active; EPFs
        # often retain u1/u2 for laws such as uniform or linear.
        ld_law = param_dict.get("limb_dark", "uniform")
        ncoeffs = len(inspect.signature(ld_profile(ld_law)).parameters) - 1
        for i in range(ncoeffs + 1, 5):
            astro[f"u{i}"] = None
        u_coeffs = [
            astro.get(f"u{i}")
            for i in range(1, ncoeffs + 1)
            if astro.get(f"u{i}") is not None
        ]
        astro["u"] = jnp.array(u_coeffs)

    return astro


def orbital_phase_jax(astro, time):
    """Phase relative to eclipse, including eccentric Keplerian motion."""
    ecc = astro['ecc']
    omega = astro['w_rad']
    f_transit = jnp.pi / 2. - omega
    e_transit = 2. * jnp.arctan2(
        jnp.sqrt(1. - ecc) * jnp.sin(f_transit / 2.),
        jnp.sqrt(1. + ecc) * jnp.cos(f_transit / 2.))
    m_transit = e_transit - ecc * jnp.sin(e_transit)
    mean_anomaly = m_transit + 2. * jnp.pi * \
        (time - astro['t0']) / astro['per']
    sin_f, cos_f = kepler(mean_anomaly, ecc)
    eccentric_phase = jnp.arctan2(sin_f, cos_f) + omega + jnp.pi / 2.
    t_secondary = astro.get('t_secondary')
    if t_secondary is None:
        # For circular orbits this matches the linear phase modulo 2 pi and
        # keeps eccentricity-vector derivatives at the circular point.
        return eccentric_phase
    circular_phase = 2. * jnp.pi * (time - t_secondary) / astro['per']
    return jnp.where(astro.get('circular', ecc == 0.), circular_phase,
                     eccentric_phase)


def eclipse_midpoint_jax(astro, use_t_secondary=True):
    """Return the first secondary conjunction after the reference transit.

    Parameters
    ----------
    astro : dict
        Output of :func:`compute_astroparams`.
    use_t_secondary : bool; optional
        If True (default), return ``t_secondary`` when it is defined.
        If False, always return the conjunction predicted by the orbit.

    Returns
    -------
    float or jnp.ndarray
        The time of secondary eclipse.
    """
    if use_t_secondary and astro.get('t_secondary') is not None:
        return astro['t_secondary']
    ecc = astro['ecc']
    omega = astro['w_rad']

    def mean_anomaly(anomaly):
        eccentric_anomaly = 2. * jnp.arctan2(
            jnp.sqrt(1. - ecc) * jnp.sin(anomaly / 2.),
            jnp.sqrt(1. + ecc) * jnp.cos(anomaly / 2.))
        return eccentric_anomaly - ecc * jnp.sin(eccentric_anomaly)

    transit = mean_anomaly(jnp.pi / 2. - omega)
    eclipse = mean_anomaly(3. * jnp.pi / 2. - omega)
    phase = jnp.mod(eclipse - transit, 2. * jnp.pi) / (2. * jnp.pi)
    return astro['t0'] + astro['per'] * phase


def evaluate_astrophysical_model_jax(
    time_global: ArrayLike,
    nints: List[int],
    multwhite: bool,
    fitted_channels: List[int],
    num_planets: int,
    param_dict: Dict[str, float],
    stellar_models: List[Any],
    jaxoplanet_model: Optional[Any],
    starry_model: Optional[Any],
    phasevariation_models: List[Any],
    wl_groups: Optional[Dict[int, int]] = None,
    **eval_kwargs: Any,
) -> ArrayLike:
    """Evaluate the full astrophysical model in a JAX-pure style.

    This function mirrors the logic in :meth:`AstroModel.eval` but does not
    depend on object state. All required inputs are supplied explicitly,
    making it suitable for use inside a future ``jax_eval_composite`` or
    NumPyro log-prob function.

    Parameters
    ----------
    time_global : array-like
        The full time array for the observation.
    nints : list[int]
        Number of integrations per channel.
    multwhite : bool
        Whether this is a multwhite fit.
    fitted_channels : list[int]
        List of channel indices to evaluate.
    num_planets : int
        Number of planetary components in the model.
    param_dict : dict
        Dictionary of parameter values (typically from a prior sample or
        a flat parameter array decoded into a dict).
    stellar_models : list
        List of stellar/throughput models with an ``eval(param_dict, ...)``
        method.
    jaxoplanet_model : object or None
        Jaxoplanet-based transit/eclipse model with ``eval`` or ``None``.
    starry_model : object or None
        Starry-based model with ``eval`` or ``None``.
    phasevariation_models : list
        List of phase-curve / variability models with ``eval``.
    **eval_kwargs : dict
        Extra keyword arguments forwarded to the component ``eval`` calls.

    wl_groups : dict, optional
        Wavelength group keyed by fitted channel.

    Returns
    -------
    jnp.ndarray
        The combined astrophysical model flux across all evaluated channels.
    """
    time_global = jnp.array(time_global)
    eval_kwargs = dict(eval_kwargs, time=time_global, nints=nints)
    nchan = len(fitted_channels)

    # Total length across selected channels
    if multwhite:
        total_len = sum(nints[chan] for chan in fitted_channels)
    else:
        total_len = time_global.size * nchan

    lcfinal = jnp.zeros(total_len)
    offset = 0

    wl_groups = wl_groups or {}
    for chan in fitted_channels:
        wl = wl_groups.get(chan, 0)
        # Per-channel time array
        if multwhite:
            time = split([time_global], nints, chan)[0]
        else:
            time = time_global

        # Stellar contribution
        star_flux = jnp.ones_like(time)
        for component in stellar_models:
            star_flux *= component.eval(
                param_dict=param_dict, channel=chan, **eval_kwargs
            )

        if jaxoplanet_model is not None:
            star_flux *= jaxoplanet_model.eval(
                param_dict=param_dict, channel=chan, **eval_kwargs
            )

        eclipses = None
        if starry_model is not None:
            result = starry_model.eval(
                param_dict=param_dict, channel=chan, piecewise=True,
                **eval_kwargs
            )[0]
            transits = result.pop(0)
            eclipses = result
            star_flux *= transits

        # Planet contributions
        planet_fluxes = jnp.zeros_like(time)
        for pid in range(num_planets):
            if starry_model is not None and eclipses is not None:
                planet_flux = eclipses[pid]
            elif len(phasevariation_models) > 0:
                # A phase-only model uses unity if no flux scale is supplied.
                planet_flux = compute_astroparams(
                    param_dict, chan, pid, require_radius=False,
                    default_fp=1., wl=wl)['fp']
            else:
                planet_flux = 0.

            for model in phasevariation_models:
                planet_flux *= model.eval(
                    param_dict=param_dict, pid=pid, channel=chan, **eval_kwargs
                )

            planet_fluxes += planet_flux

        piece = star_flux + planet_fluxes
        lcfinal = lcfinal.at[offset:offset + len(piece)].set(piece)
        offset += len(piece)

    return lcfinal


class AstroModel(JaxModel):
    """A model that combines all astrophysical components."""

    def __init__(self, components: List[Any], **kwargs: Any) -> None:
        """Initialize the astrophysical model.

        Parameters
        ----------
        components : list
            A list of
            ``eureka.S5_lightcurve_fitting.models.Model`` instances that
            together comprise the astrophysical model.
        **kwargs : dict
            Additional parameters to pass to ``Model.__init__()``.
        """
        super().__init__(components=components, **kwargs)
        self.name = 'astrophysical model'
        self.modeltype = 'physical'

    @property
    def components(self) -> List[Any]:
        """Return the list of component models."""
        return self._components

    @components.setter
    def components(self, components: List[Any]) -> None:
        """Assign and classify component models."""
        self._components = components
        self.jaxoplanet_model: Optional[Any] = None
        self.starry_model: Optional[Any] = None
        self.phasevariation_models: List[Any] = []
        self.stellar_models: List[Any] = []
        for component in self._components:
            name = component.name.lower()
            if 'jaxoplanet' in name:
                self.jaxoplanet_model = component
            elif 'starry' in name:
                self.starry_model = component
            elif 'phase curve' in name:
                self.phasevariation_models.append(component)
            else:
                self.stellar_models.append(component)

    def eval(
        self,
        param_dict: Optional[Dict[str, float]] = None,
        channel: Optional[int] = None,
        **kwargs: Any,
    ) -> ArrayLike:
        """Evaluate the full astrophysical model.

        This evaluates all stellar and planetary components (e.g., transits,
        eclipses, phase curves) for one or more channels, combining their
        flux contributions additively.

        Parameters
        ----------
        param_dict : dict; optional
            If None, uses values from ``self.parameters`` (i.e., fitted mode).
        channel : int; optional
            If provided, evaluate only for the given channel.
        **kwargs : dict
            May contain the time array if not already set and any keyword
            arguments required by sub-components.

        Returns
        -------
        jnp.ndarray
            The combined astrophysical model flux across all evaluated
            channels.
        """
        param_dict = self._prepare_param_dict(param_dict)

        if channel is None:
            fitted_channels = self.fitted_channels
        else:
            fitted_channels = [channel]

        return evaluate_astrophysical_model_jax(
            time_global=kwargs.get('time', self.time),
            nints=kwargs.pop('nints', self.nints),
            multwhite=self.multwhite,
            fitted_channels=fitted_channels,
            wl_groups=dict(zip(self.fitted_channels, self.wl_groups)),
            num_planets=self.num_planets,
            param_dict=param_dict,
            stellar_models=self.stellar_models,
            jaxoplanet_model=self.jaxoplanet_model,
            starry_model=self.starry_model,
            phasevariation_models=self.phasevariation_models,
            **kwargs,
        )
