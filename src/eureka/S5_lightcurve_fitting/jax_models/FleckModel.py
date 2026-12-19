import inspect
from typing import Any, Dict, List, Optional, Tuple

import fleck.jax as fleck
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxoplanet.light_curves import limb_dark_light_curve
from jaxoplanet.orbits.keplerian import Body, Central, OrbitalBody

from ...lib.split_channels import split
from ..limb_darkening_fit import configure_limb_darkening
from ..utils import load_spot_contrasts
from .AstroModel import compute_astroparams
from .JaxModel import JaxModel

# The NumPy 2 branch uses spectra and colatitudes; newer Fleck versions
# accept contrasts directly and use signed latitudes.
_FLECK_HAS_CONTRAST = 'contrast' in inspect.signature(
    fleck.ActiveStar).parameters


def _get_channel_param(
    param_dict: Dict[str, Any],
    base_name: str,
    channel: int,
) -> Any:
    """Get a possibly channel-specific parameter from ``param_dict``.

    Tries ``f'{base_name}_ch{channel}'`` first, then falls back to
    ``base_name``. Returns ``None`` if neither is present.
    """
    if channel != 0:
        ch_key = f'{base_name}_ch{channel}'
        if ch_key in param_dict:
            return param_dict[ch_key]
    if base_name in param_dict:
        return param_dict[base_name]
    return None


def _build_spot_arrays(
    param_dict: Dict[str, Any],
    spot_bases: List[str],
    channel: int,
) -> Tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike]:
    """Collect spot parameters into per-channel arrays.

    Parameters
    ----------
    param_dict : dict
        Flat parameter dictionary.
    spot_bases : list of str
        Base names for spots (e.g. ``['spotrad', 'spotrad1', ...]``),
        without channel suffixes.
    channel : int
        Channel index.

    Returns
    -------
    spotrad_arr, spotlat_arr, spotlon_arr, spotcon_arr : jnp.ndarray
        Arrays of spot radius (in units of stellar radius), latitude (deg),
        longitude (deg), and contrast, respectively.

    Notes
    -----
    fleck requires that all spots share the same contrast. This helper
    therefore enforces a single contrast per channel by taking the first
    non-None contrast it finds (``spotcon[_ch#]``) and repeating it for all
    spots. Any per-spot differences in contrast are ignored.
    """
    spot_rads: List[ArrayLike] = []
    spot_lats: List[ArrayLike] = []
    spot_lons: List[ArrayLike] = []

    # Global contrast value for all spots in this channel
    global_con = _get_channel_param(param_dict, 'spotcon', channel)

    for base in spot_bases:
        # base is 'spotrad', 'spotrad1', 'spotrad2', ...
        suffix = base[len('spotrad'):]
        rad = _get_channel_param(param_dict, f'spotrad{suffix}', channel)
        lat = _get_channel_param(param_dict, f'spotlat{suffix}', channel)
        lon = _get_channel_param(param_dict, f'spotlon{suffix}', channel)

        if rad is None or lat is None or lon is None:
            continue
        spot_rads.append(jnp.asarray(rad))
        spot_lats.append(jnp.asarray(lat))
        spot_lons.append(jnp.asarray(lon))

    if len(spot_rads) == 0:
        # Empty arrays select the unspotted transit below.
        zero = jnp.array([])
        return zero, zero, zero, zero

    spotrad_arr = jnp.stack(spot_rads)
    spotlat_arr = jnp.stack(spot_lats)
    spotlon_arr = jnp.stack(spot_lons)
    # Repeat the same contrast value for every spot, as required by fleck.
    if global_con is None:
        global_con = 1.
    spotcon_arr = jnp.full(spotrad_arr.shape, global_con)

    return spotrad_arr, spotlat_arr, spotlon_arr, spotcon_arr


def build_fleck_star(time, spotrad, spotlat, spotlon, spotcon,
                     spotstari, spotrot):
    """Construct a Fleck star with Eureka's angle and contrast conventions."""
    # Keep Eureka's signed latitudes and spot/photosphere flux ratios
    # consistent across the two Fleck interfaces.
    spotlat_rad = jnp.asarray(spotlat) * jnp.pi / 180.
    if _FLECK_HAS_CONTRAST:
        spot_kwargs = dict(lat=spotlat_rad, contrast=spotcon)
    else:
        # Older Fleck squeezes the wavelength axis for a single band,
        # which then broadcasts time against time. Two identical bands
        # retain that axis; take the first band from the result below.
        spot_kwargs = dict(
            lat=jnp.pi / 2. - spotlat_rad,
            spectrum=spotcon[:, None] * jnp.ones((1, 2)),
            phot=jnp.ones(2),
            wavelength=jnp.ones(2),
        )

    return fleck.ActiveStar(
        times=time,
        lon=jnp.asarray(spotlon) * jnp.pi / 180.,
        rad=spotrad,
        inclination=spotstari * jnp.pi / 180.,
        P_rot=spotrot,
        **spot_kwargs,
    )


def evaluate_fleck_transit_model_jax(
    time_global: ArrayLike,
    nints: List[int],
    multwhite: bool,
    fitted_channels: List[int],
    num_planets: int,
    param_dict: Dict[str, Any],
    spot_bases: List[str],
    *,
    pid: Optional[int] = None,
    valid_time: Optional[ArrayLike] = None,
    wl_groups: Optional[Dict[int, int]] = None,
) -> ArrayLike:
    """Evaluate the fleck-based starspot + transit model in a JAX-pure way.

    This mirrors :meth:`FleckTransitModel.eval` but takes all required inputs
    explicitly, making it suitable for use inside a composite JAX model or
    NumPyro log-prob function.

    Parameters
    ----------
    time_global : array-like
        Full time array for the observation.
    nints : list[int]
        Number of integrations per channel.
    multwhite : bool
        Whether this is a multwhite fit.
    fitted_channels : list[int]
        Channel indices to evaluate.
    num_planets : int
        Number of planets in the system.
    param_dict : dict
        Flat parameter dictionary (decoded from the free parameter vector).
    spot_bases : list of str
        Base names for starspot radii (e.g. ``['spotrad', 'spotrad1', ...]``).
    pid : int, optional
        Index of the planet to evaluate. Defaults to all planets.
    valid_time : array-like, optional
        Validity of the original timestamps if invalid entries have been
        replaced with finite values for inference.

    wl_groups : dict, optional
        Wavelength group keyed by fitted channel.

    Returns
    -------
    jnp.ndarray
        The model light curve concatenated across all selected channels.
    """
    time_global = jnp.array(time_global)
    if valid_time is None:
        valid_time = jnp.isfinite(time_global)
    else:
        valid_time = jnp.asarray(valid_time, dtype=bool)
    light_curves: List[ArrayLike] = []
    planet_ids = range(num_planets) if pid is None else (pid,)

    wl_groups = wl_groups or {}
    for chan in fitted_channels:
        wl = wl_groups.get(chan, 0)
        # Per-channel time array
        if multwhite:
            time_chan, valid_chan = split([time_global, valid_time],
                                          nints, chan)
        else:
            time_chan = time_global
            valid_chan = valid_time

        time_chan = jnp.array(time_chan)
        lc_chan = jnp.ones(time_chan.shape[0])

        # Starspots for this channel
        spotrad, spotlat, spotlon, spotcon = _build_spot_arrays(
            param_dict=param_dict,
            spot_bases=spot_bases,
            channel=chan,
        )
        valid_spots = ((spotrad <= 1.) & (jnp.abs(spotlat) <= 90.)
                       & (jnp.abs(spotlon) <= 180.))

        star = None
        if spotrad.size:
            astro_star = compute_astroparams(param_dict, channel=chan, wl=wl)
            star = build_fleck_star(
                time_chan, jnp.where(valid_spots, spotrad, 0.1),
                jnp.where(valid_spots, spotlat, 0.),
                jnp.where(valid_spots, spotlon, 0.), spotcon,
                astro_star['spotstari'], astro_star['spotrot'])

        for planet_id in planet_ids:
            astro = compute_astroparams(param_dict, channel=chan,
                                        pid=planet_id, wl=wl)

            # Handle negative rp (signal inversion) without upsetting fleck.
            rp_val = jnp.asarray(astro['rp'])
            inverse = rp_val < 0.
            rp_used = jnp.abs(rp_val)

            central = Central.from_orbital_properties(
                period=astro['per'], semimajor=astro['a'])
            orbit = OrbitalBody(central, Body(
                period=astro['per'], radius=rp_used,
                inclination=astro['inc_rad'], time_transit=astro['t0'],
                eccentricity=astro['ecc'], omega_peri=astro['w_rad']))
            if star is None:
                # Fleck's spot-occultation scan requires at least one spot.
                transit = limb_dark_light_curve(orbit, astro['u'])
                lc_raw = 1. + transit(time_chan)
            else:
                # Fleck measures mean anomaly from its orbital epoch.
                lc_raw = star.transit_model(
                    t0=orbit.time_peri,
                    period=astro['per'],
                    rp=rp_used,
                    a=astro['a'],
                    inclination=astro['inc_rad'],
                    omega=astro['w_rad'],
                    ecc=astro['ecc'],
                    u1=0. if astro['u1'] is None else astro['u1'],
                    u2=0. if astro['u2'] is None else astro['u2'],
                    t0_rot=astro['t0'],
                )[0]
                if not _FLECK_HAS_CONTRAST:
                    lc_raw = lc_raw[..., 0]
                lc_raw = lc_raw.reshape(-1)

            # Ignore substituted timestamps when selecting the reference
            # exposure so the likelihood and saved predictions agree.
            valid_flux = valid_chan & jnp.isfinite(lc_raw)
            first_finite = jnp.argmax(valid_flux)
            scale = lc_raw[first_finite]
            lc_raw /= jnp.where(jnp.any(valid_flux) & (scale != 0.), scale, 1.)

            # Invert if rp < 0
            lc_planet = jnp.where(inverse, 2. - lc_raw, lc_raw)

            lc_chan *= lc_planet

        light_curves.append(jnp.where(jnp.all(valid_spots), lc_chan, 1e6))

    return jnp.concatenate(light_curves)


class FleckTransitModel(JaxModel):
    """Transit model with star spots using ``fleck.jax``."""

    def __init__(self, *, ld_from_S4=None, ld_from_file=None, ld_coeffs=None,
                 spotcon_file=None, log=None, **kwargs: Any) -> None:
        """Initialize the fleck model

        Parameters
        ----------
        ld_from_S4 : str, optional
            Source of coefficients calculated in Stage 4.
        ld_from_file : str or os.PathLike, optional
            Path identifying a custom coefficient file.
        ld_coeffs : array-like, optional
            Coefficients loaded from Stage 4 or the custom file.
        spotcon_file : str or os.PathLike, optional
            Text file with one spot contrast per wavelength channel.
        log : Logedit, optional
            Logger for model initialization.
        **kwargs : dict
            Additional parameters to pass to
            ``eureka.S5_lightcurve_fitting.models.Model.__init__()``.
            Can pass in ``parameters``, ``longparamlist``, ``nchan``,
            and ``paramtitles`` arguments here.
        """
        super().__init__(**kwargs)
        self.name = 'fleck transit'
        self.modeltype = 'physical'

        ld_name = self.parameters.limb_dark.value
        if ld_name not in ['uniform', 'linear', 'quadratic', 'kipping2013']:
            raise ValueError(
                f"Unsupported limb darkening model '{ld_name}' for "
                "FleckTransitModel. limb_dark must be one of uniform, "
                "linear, quadratic, or kipping2013.")
        configure_limb_darkening(
            self, ld_from_S4=ld_from_S4, ld_from_file=ld_from_file,
            ld_coeffs=ld_coeffs, log=log)
        self.spotcon_file = spotcon_file
        if self.spotcon_file:
            load_spot_contrasts(self, self.spotcon_file, log=log)

        # Precompute spot base names (no channel suffix), e.g. spotrad,
        # spotrad1, etc. This mirrors the starry model logic.
        self.spot_bases = sorted({
            name.split('_')[0] for name in self.parameters.dict
            if name.split('_')[0].startswith('spotrad')
        })

    def eval(
        self,
        param_dict: Optional[Dict[str, Any]] = None,
        channel: Optional[int] = None,
        *,
        pid: Optional[int] = None,
        time: Optional[ArrayLike] = None,
        nints: Optional[List[int]] = None,
        **kwargs: Any,
    ) -> ArrayLike:
        """Evaluate the fleck transit model.

        Parameters
        ----------
        param_dict : dict; optional
            If None, uses values from ``self.parameters`` (fitted mode).
        channel : int; optional
            If provided, only evaluate for the specified channel.
        pid : int, optional
            Index of the planet to evaluate. Defaults to all planets.
        time : array-like, optional
            Time axis for this evaluation. Defaults to the model's time axis.
        nints : list of int, optional
            Exposure counts for each channel. Defaults to the model's counts.
        **kwargs : dict
            Additional evaluation options from a composite model.

        Returns
        -------
        jnp.ndarray
            The model light curve evaluated at observation times.
        """
        param_dict = self._prepare_param_dict(param_dict)

        if channel is None:
            fitted_channels = list(self.fitted_channels)
        else:
            fitted_channels = [channel]

        return evaluate_fleck_transit_model_jax(
            time_global=self.time if time is None else time,
            nints=self.nints if nints is None else nints,
            multwhite=self.multwhite,
            fitted_channels=fitted_channels,
            wl_groups=dict(zip(self.fitted_channels, self.wl_groups)),
            num_planets=self.num_planets,
            param_dict=param_dict,
            spot_bases=self.spot_bases,
            pid=pid,
            valid_time=kwargs.get('valid_time'),
        )
