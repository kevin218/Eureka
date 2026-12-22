"""Corrections for overlapping circular silhouettes on a limb-darkened star.

The numerical ring integral is validated against the analytic two-body
solution of Gordon & Agol (2022, https://doi.org/10.3847/1538-3881/ac82b1).
"""

from itertools import combinations
from math import acos, sqrt, tau

import numpy as np
from scipy.integrate import quad

from ..limb_darkening_fit import ld_profile


def _circle_crossings(first, first_radius, second, second_radius):
    """Return the intersection points of two crossing circle boundaries."""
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
    """Check samples where both silhouettes already intersect the star."""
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


def _shared_angle(radius, silhouettes):
    """Return summed occulted angle minus its union on a stellar ring."""
    intervals = []
    for distance, angle, planet_radius in silhouettes:
        if radius + distance <= planet_radius:
            intervals.append((0., tau))
        elif abs(radius - distance) < planet_radius:
            cosine = ((radius**2 + distance**2 - planet_radius**2) /
                      (2 * radius * distance))
            half_angle = acos(min(1., max(-1., cosine)))
            start = (angle - half_angle) % tau
            end = start + 2 * half_angle
            intervals.append((start, min(end, tau)))
            if end > tau:
                intervals.append((0., end - tau))

    # Each interval adds back the part already covered by the preceding
    # union. An arc covered by N planets is added back N - 1 times.
    shared_angle = covered_end = 0.
    for start, end in sorted(intervals):
        shared_angle += max(0., min(end, covered_end) - start)
        covered_end = max(covered_end, end)
    return shared_angle


def _shared_flux(centers, radii, weight, stellar_flux):
    distances = abs(centers)
    # Outside these bounds, fewer than two disks can reach the ring.
    inner = max(0., sorted(distances - radii)[1])
    outer = min(1., sorted(distances + radii)[-2])
    if inner >= outer:
        return 0.

    silhouettes = list(zip(distances, np.angle(centers), radii))
    breaks = list(abs(distances - radii)) + list(distances + radii)
    for i, j in combinations(range(len(radii)), 2):
        separation = abs(centers[i] - centers[j])
        if abs(radii[i] - radii[j]) < separation < radii[i] + radii[j]:
            points = _circle_crossings(centers[i], radii[i],
                                       centers[j], radii[j])
            breaks.extend(map(abs, points))

    # The integrand changes at circle tangencies to a stellar ring and at
    # planet boundary crossings. Using mu also removes the limb singularity
    # in the radial integral for the exponential intensity law.
    mu_min = sqrt((1 - outer) * (1 + outer))
    mu_max = sqrt((1 - inner) * (1 + inner))
    points = sorted({sqrt((1 - r) * (1 + r)) for r in breaks
                     if inner < r < outer})

    def integrand(mu):
        radius = sqrt((1 - mu) * (1 + mu))
        return weight(mu) * _shared_angle(radius, silhouettes) / stellar_flux

    return quad(integrand, mu_min, mu_max, points=points, epsabs=1e-10,
                epsrel=0., limit=len(points) + 50)[0]


def overlap_correction(centers, radii, limb_dark, coefficients):
    """Return flux to add back to a sum of single-planet transit decrements.

    Each row of ``centers`` holds one planet's complex sky-plane coordinates
    in stellar radii. An absent or background silhouette has a NaN center.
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
    for index in times:
        groups = {}
        for planet in np.flatnonzero(overlapping[:, index]):
            groups.setdefault(profiles[planet], []).append(planet)
        for profile_coeffs, planets in groups.items():
            if profile_coeffs not in normalized_profiles:
                normalized_profiles[profile_coeffs] = _radial_weight(
                    limb_dark, profile, profile_coeffs)
            weight, stellar_flux = normalized_profiles[profile_coeffs]
            correction[index] += _shared_flux(centers[planets, index],
                                              radii[planets], weight,
                                              stellar_flux)
    return correction


def _radial_weight(limb_dark, profile, coefficients):
    """Return I(mu) times mu and its integral over the unobscured star."""
    if limb_dark == 'exponential':
        c1, c2 = coefficients

        def weight(mu):
            return mu * (1 - c1 * (1 - mu)) + c2 * mu / np.expm1(mu)
    else:
        def weight(mu):
            return mu * profile(mu, *coefficients)

    stellar_flux = tau * quad(weight, 0., 1., epsabs=1e-12)[0]
    return weight, stellar_flux
