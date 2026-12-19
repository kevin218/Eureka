from typing import Any, Dict, List, Optional

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from ...lib.split_channels import split
from .AstroModel import compute_astroparams, orbital_phase_jax
from .JaxModel import JaxModel


def sinusoidal_flux(phi, cos1, sin1, cos2, sin2):
    """Return the phase curve normalized to one at superior conjunction."""
    return (1. + cos1 * (jnp.cos(phi) - 1.) + sin1 * jnp.sin(phi)
            + cos2 * (jnp.cos(2. * phi) - 1.) + sin2 * jnp.sin(2. * phi))


def _nonnegative_phase_curve(amps):
    # With t = tan(phi/2), multiplying the phase curve by (1+t**2)**2
    # gives a quartic. Two charts cover the full orbit with |t| <= 1.
    c1, s1, c2, s2 = amps
    first = jnp.array([1., 2.*s1 + 4.*s2, 2. - 2.*c1 - 8.*c2,
                       2.*s1 - 4.*s2, 1. - 2.*c1])
    second = first[::-1] * jnp.array([1., -1., 1., -1., 1.])

    def minimum(coefficients):
        p0, p1, p2, p3, p4 = coefficients

        def derivative(t):
            return ((4.*p4*t + 3.*p3)*t + 2.*p2)*t + p1

        # The second derivative partitions the interval into monotonic
        # pieces of the first derivative, each with at most one root.
        a, b, c = 12.*p4, 6.*p3, 2.*p2
        discriminant = b*b - 4.*a*c
        q = -0.5 * (b + jnp.copysign(jnp.sqrt(jnp.maximum(discriminant, 0.)),
                                     b))
        linear_root = -c / jnp.where(b != 0., b, 1.)
        quadratic = jnp.array([q / jnp.where(a != 0., a, 1.),
                               c / jnp.where(q != 0., q, 1.)])
        roots = jnp.where(
            a != 0.,
            jnp.where(discriminant >= 0., quadratic, 1.),
            jnp.array([jnp.where(b != 0., linear_root, 1.), 1.]))
        edges = jnp.concatenate((jnp.array([-1.]),
                                 jnp.sort(jnp.clip(roots, -1., 1.)),
                                 jnp.array([1.])))
        sign = derivative(edges[:-1]) < 0.

        def bisect(_, bounds):
            left, right = bounds
            middle = (left + right) / 2.
            same_sign = (derivative(middle) < 0.) == sign
            return (jnp.where(same_sign, middle, left),
                    jnp.where(same_sign, right, middle))

        left, right = jax.lax.fori_loop(0, 32, bisect,
                                       (edges[:-1], edges[1:]))
        points = jnp.concatenate((edges, (left + right) / 2.))
        flux = (((p4*points + p3)*points + p2)*points + p1)*points + p0
        tolerance = 8. * jnp.finfo(flux.dtype).eps * jnp.sum(
            jnp.abs(coefficients))
        return jnp.min(flux) >= -tolerance

    return minimum(first) & minimum(second)


def evaluate_sinusoid_phase_curve_jax(
    time_global: ArrayLike,
    nints: List[int],
    multwhite: bool,
    fitted_channels: List[int],
    num_planets: int,
    param_dict: Dict[str, float],
    pid: Optional[int] = None,
    force_positivity: bool = False,
    wl_groups: Optional[Dict[int, int]] = None,
) -> jnp.ndarray:
    """Evaluate the sinusoidal phase curve model in a JAX-pure way.

    This mirrors :class:`SinusoidPhaseCurveModel` but takes all inputs
    explicitly (no access to ``self``), so it can be used inside composite
    JAX/NumPyro models.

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
        Flat parameter dictionary containing amplitudes and orbit parameters.

    wl_groups : dict, optional
        Wavelength group keyed by fitted channel.

    Returns
    -------
    jnp.ndarray
        Multiplicative phase curve factor evaluated over all channels
        (concatenated).
    """
    time_global = jnp.asarray(time_global)
    nchan = len(fitted_channels)

    if multwhite:
        total_len = sum(nints[chan] for chan in fitted_channels)
    else:
        total_len = time_global.size * nchan

    lcfinal = jnp.ones(total_len)
    offset = 0

    wl_groups = wl_groups or {}
    for chan in fitted_channels:
        wl = wl_groups.get(chan, 0)
        if multwhite:
            time = split([time_global], nints, chan)[0]
        else:
            time = time_global

        # Start with a flat phase curve for this channel
        lcpiece = jnp.ones_like(time)

        for planet_id in (range(num_planets) if pid is None else [pid]):
            astro = compute_astroparams(
                param_dict, channel=chan, pid=planet_id,
                require_radius=False, wl=wl)

            amps = jnp.array([astro.get(k) for k in
                              ['AmpCos1', 'AmpSin1', 'AmpCos2', 'AmpSin2']])

            phi = orbital_phase_jax(astro, time)

            phase_vars = sinusoidal_flux(phi, *amps)
            if force_positivity:
                phase_vars = jnp.where(_nonnegative_phase_curve(amps),
                                       phase_vars, jnp.nan)
            lcpiece = lcpiece * phase_vars

        lcfinal = lcfinal.at[offset:offset + len(lcpiece)].set(lcpiece)
        offset += len(lcpiece)

    return lcfinal


class SinusoidPhaseCurveModel(JaxModel):
    """A sinusoidal phase curve model (JAX-compatible)."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the phase curve model.

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            :class:`eureka.S5_lightcurve_fitting.jax_models.JaxModel`.
        """
        super().__init__(**kwargs)
        self.modeltype = 'physical'
        self.name = 'sinusoid phase curve'

        self.force_positivity = getattr(self, 'force_positivity', False)

    def eval(
        self,
        param_dict: Optional[Dict[str, float]] = None,
        channel: Optional[int] = None,
        pid: Optional[int] = None,
        **kwargs: Any,
    ) -> jnp.ndarray:
        """Evaluate the sinusoidal phase curve model.

        Parameters
        ----------
        param_dict : dict, optional
            If None, uses values from ``self.parameters`` (fitted mode).
        channel : int, optional
            If provided, only evaluate for the specified channel.
        **kwargs : dict
            Reserved for future keyword arguments (unused).

        Returns
        -------
        jnp.ndarray
            Multiplicative phase curve evaluated at observation times.
        """
        param_dict = self._prepare_param_dict(param_dict)

        if channel is None:
            fitted_channels = self.fitted_channels
        else:
            fitted_channels = [channel]

        return evaluate_sinusoid_phase_curve_jax(
            time_global=kwargs.get('time', self.time),
            nints=kwargs.get('nints', self.nints),
            multwhite=self.multwhite,
            fitted_channels=fitted_channels,
            wl_groups=dict(zip(self.fitted_channels, self.wl_groups)),
            num_planets=self.num_planets,
            param_dict=param_dict,
            pid=pid,
            force_positivity=self.force_positivity,
        )
