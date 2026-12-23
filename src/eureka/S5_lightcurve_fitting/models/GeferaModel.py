"""Stage 5 adapter for the Gefera model of Gordon & Agol (2022)."""

from importlib.metadata import PackageNotFoundError, version

import numpy as np

from .AstroModel import get_t_periastron
from .BatmanModels import BatmanTransitModel
from .transit_overlap import _circle_crossings


_CONTACT_TOLERANCE = 1e-8


class GeferaTransitModel(BatmanTransitModel):
    """One or two circular occultors over a common limb-darkened star."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.name = 'gefera transit'
        if self.num_planets not in (1, 2):
            raise ValueError('gefera_tr supports one or two planets.')

        if self.parameters.limb_dark.value not in (
                'uniform', 'linear', 'quadratic', 'kipping2013'):
            raise ValueError('gefera_tr supports uniform, linear, quadratic, '
                             'or kipping2013 limb darkening.')

        try:
            from gefera.orbits import ConfocalOrbit, PrimaryOrbit
            from gefera.systems import ConfocalSystem
        except (ImportError, OSError, IndexError) as error:
            raise ImportError(
                'gefera_tr requires Gefera with its Fortran extensions. '
                'Install the gefera extra with a compatible wheel. See '
                'https://eurekadocs.readthedocs.io/en/latest/installation.html'
                '#install-gefera.'
            ) from error
        self._primary_orbit = PrimaryOrbit
        self._confocal_orbit = ConfocalOrbit
        self._confocal_system = ConfocalSystem
        try:
            self.gefera_version = version('gefera')
        except PackageNotFoundError:
            self.gefera_version = None

    def _node(self, planet):
        if planet.pid == 0:
            return 0.
        return np.radians(self._get_param_value('dOmega', chan=planet.channel,
                                                pid=planet.pid))

    def _combine_transits(self, planets, time):
        # Gefera orders the larger body first. A zero-radius companion lets
        # its two-body API also evaluate a single selected planet.
        planets = sorted(planets, key=lambda planet: planet.rp, reverse=True)
        first, second = planets[0], planets[-1]
        radii = np.array([first.rp, second.rp if len(planets) == 2 else 0.])
        if not np.all(np.isfinite(radii)) or np.any(radii < 0):
            return 1e6 * np.ma.ones(time.shape)

        if radii[1] > 0 and not np.array_equal(first.u, second.u):
            raise ValueError('gefera_tr requires shared limb-darkening '
                             'coefficients for both planets in each channel.')

        times = np.asarray(time, dtype=float)
        valid = ~np.ma.getmaskarray(time) & np.isfinite(times)
        flux = np.ma.array(np.ones(times.shape), mask=~valid)
        if radii[0] > 0 and np.any(valid):
            flux[valid] = self._gefera_flux(first, second, radii, times[valid])
        return flux

    def _gefera_flux(self, first, second, radii, time):
        primary = self._primary_orbit(first.a, get_t_periastron(first),
                                      first.ecc, first.per, first.w_rad,
                                      first.inc_rad)
        companion = self._confocal_orbit(
            second.a, get_t_periastron(second), second.ecc, second.per,
            self._node(second) - self._node(first), second.w_rad,
            second.inc_rad)
        system = self._confocal_system(primary, companion)
        x, y, z = np.asarray(system.coords(time)).transpose(1, 0, 2)
        centers = x + 1j * y
        visible = ((z > 0) & (abs(centers) < 1 + radii[:, None]) &
                   (radii[:, None] > 0))
        # A contained silhouette adds no blocked area. Removing it also
        # handles coincident centers without evaluating a zero separation.
        separation = abs(centers[1] - centers[0])
        visible[1] &= ~(visible[0] & (separation <= radii[0] - radii[1]))

        fallback = _singular_geometry(centers, radii, visible, separation)
        samples = np.flatnonzero(np.any(visible, axis=0) & ~fallback)
        flux = np.ones(time.shape)
        if samples.size:
            # Gefera's photometric API works with projected geometry. Move
            # inactive silhouettes outside both the star and the other disk.
            inactive_center = 3 + 2 * sum(radii)
            first_xy, second_xy = np.where(visible[:, samples],
                                          centers[:, samples], inactive_center)
            displacement = second_xy - first_xy
            theta = abs(np.angle(-np.conj(first_xy) * displacement))
            u1, u2 = (tuple(first.u) + (0., 0.))[:2]
            flux[samples] += system.phot(time[samples], u1, u2, *radii,
                                         abs(first_xy), abs(displacement),
                                         theta)

        fallback |= ~np.isfinite(flux)
        if np.any(fallback):
            planets = [first, second] if radii[1] > 0 else [first]
            flux[fallback] = super()._combine_transits(planets, time[fallback])
        return flux


def _singular_geometry(centers, radii, visible, separation):
    """Identify contact limits that can be singular in Gefera's solver."""
    impact = abs(centers)
    internal = abs(impact - abs(1 - radii[:, None]))
    external = abs(impact - (1 + radii[:, None]))
    contact_distance = np.minimum(internal, external)
    stellar_contact = visible & (contact_distance <= _CONTACT_TOLERANCE)
    both = visible[0] & visible[1]
    near_contact = both & (abs(separation - sum(radii)) <= _CONTACT_TOLERANCE)
    crossing = both & (separation < sum(radii))
    first, second = centers[:, crossing]
    direction = -np.conj(first) * (second - first)
    angle = abs(np.angle(direction))
    collinear = np.minimum(angle, np.pi - angle) <= _CONTACT_TOLERANCE
    centered = np.minimum(abs(first), abs(second)) <= _CONTACT_TOLERANCE
    upper, lower = _circle_crossings(first, radii[0], second, radii[1])
    limb = np.minimum(abs(abs(upper) - 1), abs(abs(lower) - 1))

    fallback = np.any(stellar_contact, axis=0) | near_contact
    fallback[crossing] |= collinear | centered | (limb <= _CONTACT_TOLERANCE)
    return fallback
