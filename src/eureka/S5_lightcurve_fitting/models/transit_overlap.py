"""Corrections for overlapping circular silhouettes on a limb-darkened star.

The numerical ring integral is validated against the analytic two-body
solution of Gordon & Agol (2022, https://doi.org/10.3847/1538-3881/ac82b1).
"""

from itertools import combinations
from math import pi, tau

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from ..limb_darkening_fit import ld_profile

_FLUX_TOLERANCE = 1e-10


def _quadrature_rule(order):
    """Construct a Gauss-Legendre rule concentrated near both endpoints.

    Parameters
    ----------
    order : int
        Positive number of Gauss-Legendre nodes.

    Returns
    -------
    nodes : ndarray of float
        Transformed quadrature nodes in the unit interval.
    weights : ndarray of float
        Weights on the unit interval, including the change-of-variable
        Jacobian.
    """
    nodes, weights = roots_legendre(order)
    t = (nodes + 1) / 2
    # This map has derivative 140t³(1-t)³, clustering nodes near contact
    # points and smoothing the square-root change in angular coverage.
    s = np.minimum(t, 1 - t)
    position = s**4 * (35 + s * (-84 + s * (70 - 20 * s)))
    return (np.where(t < .5, position, 1 - position),
            70 * weights * (s * (1 - s))**3)


_QUADRATURE_RULES = tuple(_quadrature_rule(order) for order in (24, 32))


def _circle_crossings(first, first_radius, second, second_radius):
    """Return the two intersections of crossing circle boundaries.

    Parameters
    ----------
    first, second : ndarray of complex
        Centers of the two circles at matching samples, in stellar radii.
        Each pair must cross at two points.
    first_radius, second_radius : float
        Positive circle radii in stellar radii.

    Returns
    -------
    upper, lower : ndarray of complex
        The crossings on opposite sides of the line from the first center
        to the second, with the same shape and units as the input centers.
    """
    difference = second - first
    separation = abs(difference)
    direction = difference / separation
    along = ((separation**2 + first_radius**2 - second_radius**2) /
             (2 * separation))
    perpendicular = np.sqrt(np.maximum(0, first_radius**2 - along**2))
    midpoint = first + along * direction
    offset = 1j * perpendicular * direction
    return midpoint + offset, midpoint - offset


def _overlap_on_stellar_disk(first, first_radius, second, second_radius):
    """Flag samples where two silhouettes share positive area on the star.

    Parameters
    ----------
    first, second : ndarray of complex
        One-dimensional projected centers in stellar radii at matching times.
        Both silhouettes must intersect the unit stellar disk centered at zero.
    first_radius, second_radius : float
        Positive silhouette radii in stellar radii.

    Returns
    -------
    ndarray of bool
        One flag per input sample indicating whether the two silhouettes
        share positive area inside the stellar disk.
    """
    separation = abs(second - first)
    overlaps = separation < first_radius + second_radius
    crossing = overlaps & (separation > abs(first_radius - second_radius))
    if not np.any(crossing):
        return overlaps

    # The closest point of the lens to the star's center is either the
    # closest point of one disk or a crossing of the two boundaries.
    first, second = first[crossing], second[crossing]
    first_nearest = first * (1 - first_radius /
                             np.maximum(abs(first), first_radius))
    second_nearest = second * (1 - second_radius /
                               np.maximum(abs(second), second_radius))
    upper, lower = _circle_crossings(first, first_radius, second,
                                     second_radius)
    overlaps[crossing] = ((abs(first_nearest - second) <= second_radius) |
                          (abs(second_nearest - first) <= first_radius) |
                          (abs(upper) < 1) | (abs(lower) < 1))
    return overlaps


def _shared_angle(radius, distances, angles, radii):
    """Return the angular coverage counted more than once on stellar rings.

    Parameters
    ----------
    radius : ndarray of float
        Ring radii in stellar radii, with axes for intervals and quadrature
        nodes.
    distances : ndarray of float
        Projected center distances in stellar radii, with axes for intervals
        and silhouettes.
    angles : ndarray of float
        Projected center azimuths in radians, with the shape of ``distances``.
    radii : ndarray of float
        Positive silhouette radii in stellar radii, one per silhouette.

    Returns
    -------
    ndarray of float
        Excess angular coverage in radians for each ring, with the shape of
        ``radius``. Each arc contributes its coverage beyond the first
        silhouette covering it.
    """
    radius = radius[..., None]
    distances = distances[:, None, :]
    denominator = 2 * radius * distances
    numerator = radius**2 + (distances - radii) * (distances + radii)
    cosine = np.divide(numerator, denominator, out=np.ones_like(numerator),
                       where=denominator > 0)
    half_angle = np.arccos(np.clip(cosine, -1., 1.))
    half_angle = np.where(radius + distances <= radii, pi, half_angle)

    if len(radii) == 2:
        # The shorter arc can meet either end of the longer one across 2π.
        # Unwrap the pair in both directions and add the interval lengths.
        separation = abs((angles[:, 1] - angles[:, 0] + pi) % tau - pi)
        first, second = half_angle[..., 0], half_angle[..., 1]
        total = first + second
        shorter = 2 * np.minimum(first, second)
        separation = separation[:, None]
        return (np.clip(total - separation, 0., shorter) +
                np.clip(total - (tau - separation), 0., shorter))

    start = (angles[:, None, :] - half_angle) % tau
    end = start + 2 * half_angle
    # Split arcs that wrap around zero, then sort intervals by their start.
    start = np.concatenate((start, np.zeros_like(start)), axis=-1)
    end = np.concatenate((np.minimum(end, tau), np.maximum(0., end - tau)),
                         axis=-1)
    order = np.argsort(start, axis=-1)
    start = np.take_along_axis(start, order, axis=-1)
    end = np.take_along_axis(end, order, axis=-1)
    covered_end = np.maximum.accumulate(end[..., :-1], axis=-1)
    # Each interval adds back the part already covered by the preceding union.
    shared = np.minimum(covered_end, end[..., 1:]) - start[..., 1:]
    return np.maximum(0., shared).sum(axis=-1)


def _radial_intervals(centers, distances, radii):
    """Split the radial integral at tangencies and boundary crossings.

    Parameters
    ----------
    centers : ndarray of complex
        Sky-plane centers in stellar radii, with axes for exposures and
        silhouettes. The star is centered at zero.
    distances : ndarray of float
        Absolute values of ``centers`` with the same shape.
    radii : ndarray of float
        Positive radii in stellar radii for at least two silhouettes, ordered
        as the columns of ``centers``.

    Returns
    -------
    exposure : ndarray of int
        Exposure index for each nonempty integration interval.
    lower, upper : ndarray of float
        Interval boundaries in the integration coordinate ``arcsin(radius)``,
        in radians.
    """
    near, far = distances - radii, distances + radii
    # Outside these bounds fewer than two disks can reach a stellar ring.
    inner = np.maximum(0., np.partition(near, 1, axis=1)[:, 1])
    outer = np.minimum(1., np.partition(far, -2, axis=1)[:, -2])
    limits = [inner[:, None], outer[:, None], abs(near), far]
    for i, j in combinations(range(len(radii)), 2):
        separation = abs(centers[:, i] - centers[:, j])
        crossing = ((abs(radii[i] - radii[j]) < separation) &
                    (separation < radii[i] + radii[j]))
        points = np.broadcast_to(inner[:, None], (len(inner), 2)).copy()
        upper, lower = _circle_crossings(centers[crossing, i], radii[i],
                                         centers[crossing, j], radii[j])
        points[crossing, 0], points[crossing, 1] = abs(upper), abs(lower)
        limits.append(points)

    radius = np.concatenate(limits, axis=1)
    radius = np.sort(np.clip(radius, inner[:, None], outer[:, None]), axis=1)
    # With r = sin(latitude), both r near the center and mu = cos(latitude)
    # near the limb vary linearly with the integration coordinate.
    latitude = np.arcsin(radius)
    exposure, interval = np.nonzero(latitude[:, :-1] < latitude[:, 1:])
    return (exposure, latitude[exposure, interval],
            latitude[exposure, interval + 1])


def _shared_flux(centers, radii, weight, stellar_flux):
    """Integrate the stellar flux counted more than once by the silhouettes.

    Parameters
    ----------
    centers : ndarray of complex
        Projected centers in stellar radii, with axes for exposures and
        silhouettes.
    radii : ndarray of float
        Positive radii in stellar radii for at least two silhouettes, in the
        same order as the columns of ``centers``.
    weight : callable
        Function of ``mu``, the cosine of the stellar viewing angle, returning
        stellar intensity times ``mu``.
    stellar_flux : float
        Unobscured flux from the same stellar intensity profile.

    Returns
    -------
    ndarray of float
        Fraction of the unobscured stellar flux to add back at each exposure.
        The calculation integrates the excess angular coverage of each ring.
    """
    distances, angles = abs(centers), np.angle(centers)
    exposure, lower, upper = _radial_intervals(centers, distances, radii)
    # The breakpoints include every radius where arcs can begin to intersect.
    # An interval with disjoint arcs at its midpoint contributes zero.
    midpoint = np.sin((lower + upper) / 2)[:, None]
    shared = _shared_angle(midpoint, distances[exposure], angles[exposure],
                           radii)[:, 0] > 0
    exposure, lower, upper = exposure[shared], lower[shared], upper[shared]
    tolerance = _FLUX_TOLERANCE / np.bincount(exposure)[exposure]

    def integrand(latitude, exposures):
        """Evaluate normalized excess coverage in transformed coordinates.

        Parameters
        ----------
        latitude : ndarray of float
            Values of ``arcsin(radius)`` in radians, with axes for intervals
            and quadrature nodes.
        exposures : ndarray of int
            Exposure index for each row of ``latitude``.

        Returns
        -------
        ndarray of float
            Normalized flux integrand at each node, including the projected
            area factor, with the same shape as ``latitude``.
        """
        radius = np.sin(latitude)
        shared_angle = _shared_angle(radius, distances[exposures],
                                     angles[exposures], radii)
        return radius * weight(np.cos(latitude)) * shared_angle / stellar_flux

    def integrate(rule):
        """Integrate over the current batch of intervals with one rule.

        Parameters
        ----------
        rule : tuple of ndarray
            Transformed quadrature nodes and weights for the unit interval.

        Returns
        -------
        ndarray of float
            Flux contribution for each interval, in the order of the
            enclosing function's current bounds.
        """
        nodes, weights = rule
        width = upper - lower
        latitude = lower[:, None] + width[:, None] * nodes
        return width * (integrand(latitude, exposure) * weights).sum(axis=1)

    flux = np.zeros(len(centers))
    for _ in range(16):
        coarse, fine = (integrate(rule) for rule in _QUADRATURE_RULES)
        converged = abs(fine - coarse) <= tolerance
        flux += np.bincount(exposure[converged], weights=fine[converged],
                            minlength=len(centers))
        if np.all(converged):
            return flux

        # Refine only the unconverged intervals and keep their error budget.
        pending = ~converged
        left, right = lower[pending], upper[pending]
        midpoint = (left + right) / 2
        lower = np.concatenate((left, midpoint))
        upper = np.concatenate((midpoint, right))
        exposure = np.tile(exposure[pending], 2)
        tolerance = np.tile(tolerance[pending] / 2, 2)

    # Finish unusually difficult intervals with adaptive scalar quadrature.
    for index, sample in enumerate(exposure):
        exposures = exposure[index:index + 1]
        flux[sample] += quad(
            lambda x: integrand(np.array([[x]]), exposures)[0, 0],
            lower[index], upper[index], epsabs=tolerance[index], epsrel=0.)[0]
    return flux


def overlap_correction(centers, radii, limb_dark, coefficients):
    """Return flux to add back to a sum of single-planet transit decrements.

    Parameters
    ----------
    centers : ndarray of complex
        Sky-plane positions in stellar radii, with shape
        ``(n_planets, n_samples)`` and the star at zero. Use NaN for an absent,
        masked, or background silhouette.
    radii : ndarray of float
        Positive silhouette radii in stellar radii, one for each row of
        ``centers``.
    limb_dark : str
        Stellar limb-darkening law shared by the planets. Batman's
        ``nonlinear`` name maps to Eureka's ``4-parameter`` profile.
    coefficients : sequence of array_like
        Coefficient sequence for each planet, in profile order. Overlapping
        planets must use identical coefficients.

    Returns
    -------
    ndarray of float
        Positive correction in units of the unobscured stellar flux, one
        element per sample. It is zero when the foreground silhouettes share
        no area on the star.

    Raises
    ------
    ValueError
        If overlapping silhouettes use different limb-darkening coefficients.
    """
    in_transit = abs(centers) < 1 + radii[:, None]
    overlapping = np.zeros_like(in_transit)
    profiles = [tuple(coeffs) for coeffs in coefficients]
    for i, j in combinations(range(len(radii)), 2):
        both = np.flatnonzero(in_transit[i] & in_transit[j])
        shared = _overlap_on_stellar_disk(centers[i, both], radii[i],
                                         centers[j, both], radii[j])
        if profiles[i] != profiles[j] and np.any(shared):
            raise ValueError('Overlapping batman_tr planets must share the '
                             'same stellar limb-darkening coefficients.')
        overlapping[i, both[shared]] = True
        overlapping[j, both[shared]] = True

    correction = np.zeros(centers.shape[1])
    times = np.flatnonzero(np.any(overlapping, axis=0))
    if not times.size:
        return correction

    if limb_dark == 'nonlinear':
        limb_dark = '4-parameter'
    profile = ld_profile(limb_dark)
    normalized_profiles = {}
    masks, mask_index = np.unique(overlapping[:, times].T, axis=0,
                                  return_inverse=True)
    for index, mask in enumerate(masks):
        exposures = times[mask_index == index]
        groups = {}
        for planet in np.flatnonzero(mask):
            groups.setdefault(profiles[planet], []).append(planet)
        for profile_coeffs, planets in groups.items():
            if profile_coeffs not in normalized_profiles:
                normalized_profiles[profile_coeffs] = _radial_weight(
                    limb_dark, profile, profile_coeffs)
            weight, stellar_flux = normalized_profiles[profile_coeffs]
            # Bound the temporary ring-by-planet arrays for large systems.
            n = len(planets)
            intervals = n * (n + 1) + 1
            nodes = len(_QUADRATURE_RULES[-1][0])
            batch = max(1, 2**18 // (n * intervals * nodes))
            for start in range(0, len(exposures), batch):
                samples = exposures[start:start + batch]
                positions = centers[np.ix_(planets, samples)].T
                correction[samples] += _shared_flux(positions, radii[planets],
                                                    weight, stellar_flux)
    return correction


def _radial_weight(limb_dark, profile, coefficients):
    """Prepare the radial intensity weight and unobscured flux normalization.

    Parameters
    ----------
    limb_dark : str
        Stellar limb-darkening law. The exponential law uses the Batman
        convention for the radial weight.
    profile : callable
        Intensity law taking ``mu`` and its coefficients as arguments.
    coefficients : sequence of float
        Limb-darkening coefficients in profile order.

    Returns
    -------
    weight : callable
        Stellar intensity times ``mu`` as a function of ``mu``.
    stellar_flux : float
        Integral of the intensity over the unobscured unit stellar disk.
    """
    if limb_dark == 'exponential':
        c1, c2 = coefficients

        def weight(mu):
            """Evaluate the Batman exponential intensity times ``mu``.

            Parameters
            ----------
            mu : float or ndarray
                Cosine of the viewing angle on the stellar disk.

            Returns
            -------
            float or ndarray
                Radial weight in the same intensity units as the profile.
            """
            return mu * (1 - c1 * (1 - mu)) + c2 * mu / np.expm1(mu)
    else:
        def weight(mu):
            """Evaluate the selected intensity law times ``mu``.

            Parameters
            ----------
            mu : float or ndarray
                Cosine of the viewing angle on the stellar disk.

            Returns
            -------
            float or ndarray
                Radial weight using the supplied law and coefficients.
            """
            return mu * profile(mu, *coefficients)

    stellar_flux = tau * quad(weight, 0., 1., epsabs=1e-12)[0]
    return weight, stellar_flux
