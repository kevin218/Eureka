import inspect
import warnings
from contextvars import ContextVar
from itertools import combinations

import numpy as np

try:
    import batman
except ImportError:
    print("Could not import batman. Functionality may be limited.")

from ...lib.split_channels import split
from ..limb_darkening_fit import ld_profile
from .AstroModel import (PlanetParams, correct_light_travel_time,
                         get_ecl_midpt, true_anomaly)
from .Model import Model

_overlap_warning_state = ContextVar('transit_overlap_warning', default=None)


def _init_overlap_warning(state):
    """Set the shared overlap warning flag in a sampler worker.

    Parameters
    ----------
    state : multiprocessing.sharedctypes.Synchronized
        Lock-protected Boolean shared by the parent and worker processes.
        Its value indicates whether this fit has already warned.
    """
    _overlap_warning_state.set(state)


def _overlap_on_stellar_disk(first, first_radius, second, second_radius):
    """Check whether two silhouettes share positive area on the star.

    Parameters
    ----------
    first, second : ndarray of complex
        Projected centers in stellar radii at matching times when both
        silhouettes intersect the stellar disk. The star is centered at zero.
    first_radius, second_radius : float
        Positive silhouette radii in stellar radii.

    Returns
    -------
    bool
        Whether the intersection covers positive area inside the unit
        stellar disk at any supplied time.
    """
    separation = np.abs(second - first)
    overlaps = separation < first_radius + second_radius
    if not np.any(overlaps):
        return False

    first, second, separation = (first[overlaps], second[overlaps],
                                 separation[overlaps])
    if np.any(separation <= abs(first_radius - second_radius)):
        # A contained silhouette already intersects the star.
        return True

    # The point of the lens closest to the star's center is either the
    # closest point on one disk, or an intersection of the two boundaries.
    for center, radius, other, other_radius in (
            (first, first_radius, second, second_radius),
            (second, second_radius, first, first_radius)):
        closest = center * (1 - radius / np.maximum(abs(center), radius))
        if np.any(abs(closest - other) <= other_radius):
            return True

    direction = (second - first) / separation
    along = ((separation**2 + first_radius**2 - second_radius**2) /
             (2 * separation))
    height = np.sqrt(np.maximum(0, first_radius**2 - along**2))
    midpoint = first + along * direction
    offset = 1j * height * direction
    return bool(np.any((abs(midpoint + offset) < 1) |
                       (abs(midpoint - offset) < 1)))


class BatmanTransitModel(Model):
    """Transit Model"""
    def __init__(self, **kwargs):
        """Initialize the transit model

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
            Can pass in the parameters, longparamlist, nchan, and
            paramtitles arguments here.
        """
        # Inherit from Model class
        super().__init__(**kwargs)
        self.name = 'batman transit'
        # Define transit model to be used
        self.transit_model = batman.TransitModel
        self._overlap_warned = False

        # Define model type (physical, systematic, other)
        self.modeltype = 'physical'

        log = kwargs.get('log')

        # Store the ld_profile
        self.ld_from_S4 = kwargs.get('ld_from_S4')
        ld_func = ld_profile(self.parameters.limb_dark.value,
                             use_gen_ld=self.ld_from_S4)
        len_params = len(inspect.signature(ld_func).parameters)
        self.coeffs = ['u{}'.format(n) for n in range(1, len_params)]

        self.ld_from_file = kwargs.get('ld_from_file')

        # Replace u parameters with generated limb-darkening values
        if self.ld_from_S4 or self.ld_from_file:
            log.writelog("Using the following limb-darkening values:")
            self.ld_array = kwargs.get('ld_coeffs')
            for c in range(self.nchannel_fitted):
                chan = self.fitted_channels[c]
                if self.ld_from_S4:
                    ld_array = self.ld_array[len_params-2]
                else:
                    ld_array = self.ld_array
                for u in self.coeffs:
                    if u in self.paramtitles:
                        index = self.paramtitles.index(u)
                        item = self.longparamlist[c][index]
                        param = int(item.split('_')[0][-1])
                        ld_val = ld_array[chan][param-1]
                        log.writelog(f"{item}: {ld_val}")
                        # Use the file value as the starting guess
                        self.parameters.dict[item][0] = ld_val
                        # In a normal prior, center at the file value
                        if (self.parameters.dict[item][-1] == 'N' and
                                self.recenter_ld_prior):
                            self.parameters.dict[item][-3] = ld_val
                        # Update the non-dictionary form as well
                        setattr(self.parameters, item,
                                self.parameters.dict[item])

    def eval(self, channel=None, pid=None, **kwargs):
        """Evaluate the function with the given values.

        Parameters
        ----------
        channel : int; optional
            If not None, only consider one of the channels. Defaults to None.
        pid : int; optional
            Planet ID. By default, sum the flux blocked by all planets,
            assuming their projected silhouettes are disjoint.
        **kwargs : dict
            Must pass in the time array here if not already set.

        Returns
        -------
        lcfinal : ndarray
            The value of the model at the times self.time.
        """
        nchan, channels = self._channels(channel)

        if pid is None:
            pid_iter = range(self.num_planets)
        else:
            pid_iter = [pid,]

        # Get the time
        if self.time is None:
            self.time = kwargs.get('time')

        # Set all parameters
        lcfinal = np.array([])
        for chan in channels:
            time = self.time
            if self.multwhite:
                # Split the arrays that have lengths of the original time axis
                time = split([time, ], self.nints, chan)[0]

            planets = []
            for pid in pid_iter:
                pl_params = PlanetParams(self, pid, chan)

                # Return a fitting penalty for invalid geometry.
                if (not ((0 < pl_params.per) and (0 < pl_params.inc <= 90) and
                         (1 < pl_params.a) and (0 <= pl_params.ecc < 1) and
                         (-1 <= pl_params.ecosw <= 1) and
                         (-1 <= pl_params.esinw <= 1))
                    or (self.parameters.limb_dark.value == 'kipping2013' and
                        pl_params.u_original[0] <= 0)):
                    light_curve = 1e6*np.ma.ones(time.shape)
                    break
                planets.append(pl_params)
            else:
                light_curve = self._combine_transits(planets, time)

            lcfinal = np.ma.append(lcfinal, light_curve)

        return lcfinal

    def _combine_transits(self, planets, time):
        """Combine the blocked flux of selected planets in one channel.

        Parameters
        ----------
        planets : sequence of PlanetParams
            Parameters for a nonempty selection of planets in the channel.
        time : ndarray or numpy.ma.MaskedArray
            One-dimensional sample times in the same units as the orbit.

        Returns
        -------
        ndarray or numpy.ma.MaskedArray
            Normalized stellar flux at each time. Transit depths add when
            multiple planets are selected.

        Warns
        -----
        UserWarning
            If Batman detects overlapping silhouettes and this fit has yet
            to warn about an overlap.
        """
        if len(planets) == 1:
            return self._planet_light_curve(planets[0], time)

        light_curve = np.ma.ones(len(time))
        for planet in planets:
            light_curve += self._planet_light_curve(planet, time) - 1
        if self._checks_overlap:
            self._warn_if_overlapping(planets, time)
        return light_curve

    @property
    def _checks_overlap(self):
        """Whether overlap diagnostics are enabled for this transit model.

        Returns
        -------
        bool
            True for a multi-planet model using Batman's circular silhouettes.
        """
        return (self.num_planets > 1 and
                self.transit_model is batman.TransitModel)

    def _warn_if_overlapping(self, planets, time):
        """Warn once per fit about a shared stellar occultation.

        Parameters
        ----------
        planets : sequence of PlanetParams
            Planets in the current channel. The projection uses the relative
            nodal offsets in ``dOmega`` and tests planets with positive radii.
        time : ndarray or numpy.ma.MaskedArray
            One-dimensional sample times in orbital time units. Masked
            samples are omitted from the overlap check.

        Warns
        -----
        UserWarning
            If a pair shares positive area on the stellar disk while both
            planets are in front of the star. Parallel workers coordinate
            through the fit's shared warning flag.
        """
        state = _overlap_warning_state.get()
        if (getattr(self, '_overlap_warned', False) or
                (state is not None and state.value)):
            return

        time = np.ma.compressed(time)
        if time.size == 0:
            return

        transits = []
        for planet in planets:
            if planet.rp <= 0:
                continue
            anomaly = true_anomaly(planet, time)
            angle = anomaly + np.radians(planet.w)
            distance = (planet.a * (1 - planet.ecc**2) /
                        (1 + planet.ecc * np.cos(anomaly)))
            # The absolute orientation is arbitrary for a symmetric star.
            node = 0.
            if planet.pid:
                node = self._get_param_value('dOmega', chan=planet.channel,
                                             pid=planet.pid)
            centers = distance * (np.cos(angle) +
                                  1j * np.sin(angle) *
                                  np.cos(np.radians(planet.inc)))
            centers *= np.exp(1j * np.radians(node))
            in_transit = (np.sin(angle) > 0) & (abs(centers) < 1 + planet.rp)
            if np.any(in_transit):
                transits.append((planet, centers, in_transit))

        for first_transit, second_transit in combinations(transits, 2):
            first, first_xy, first_mask = first_transit
            second, second_xy, second_mask = second_transit
            both = first_mask & second_mask
            if _overlap_on_stellar_disk(first_xy[both], first.rp,
                                        second_xy[both], second.rp):
                if state is not None:
                    with state.get_lock():
                        if state.value:
                            return
                        state.value = True
                self._overlap_warned = True
                warnings.warn(
                    f'Planets {first.pid} and {second.pid} have overlapping '
                    'silhouettes on the stellar disk. The additive '
                    'batman_tr model counts the shared blocked flux twice.',
                    stacklevel=3)
                return

    def _planet_light_curve(self, planet, time):
        """Evaluate the backend's primary transit for one planet.

        Parameters
        ----------
        planet : PlanetParams
            Orbital, size, and stellar limb-darkening parameters.
        time : ndarray or numpy.ma.MaskedArray
            One-dimensional sample times in the same units as the orbit.

        Returns
        -------
        ndarray or numpy.ma.MaskedArray
            Normalized flux from the selected transit backend at each time.
        """
        model = self.transit_model(planet, time, transittype='primary')
        return model.light_curve(planet)


class BatmanEclipseModel(Model):
    """Eclipse Model"""
    def __init__(self, **kwargs):
        """Initialize the transit model

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
        """
        # Inherit from Model class
        super().__init__(**kwargs)
        self.name = 'batman eclipse'
        # Define transit model to be used
        self.transit_model = batman.TransitModel

        # Define model type (physical, systematic, other)
        self.modeltype = 'physical'

        log = kwargs.get('log')

        # Set default to turn light-travel correction on if not specified
        self.compute_ltt = getattr(self, 'compute_ltt', True)

        # Get the parameters relevant to light travel time correction
        ltt_params = np.array(['per', 'inc', 't0'])
        ltt_par2 = np.array(['a', 'ars'])
        ltt_par3 = np.array(['ecc', 'w'])
        ltt_par4 = np.array(['ecosw', 'esinw'])
        # Check if able to do ltt correction
        ltt_params_present = (np.all(np.isin(ltt_params, self.paramtitles))
                              and 'Rs' in self.parameters.dict.keys()
                              and np.any(np.isin(ltt_par2, self.paramtitles))
                              and np.any([np.all(np.isin(ltt_par3,
                                                         self.paramtitles)),
                                          np.all(np.isin(ltt_par4,
                                                         self.paramtitles))]))
        if self.compute_ltt and not ltt_params_present:
            missing_params = ltt_params[~np.any(ltt_params.reshape(-1, 1) ==
                                                np.array(self.paramtitles),
                                                axis=1)]
            if 'Rs' not in self.parameters.dict.keys():
                missing_params = np.append('Rs', missing_params)
            if ('a' not in self.parameters.dict.keys()) and \
                    ('ars' not in self.parameters.dict.keys()):
                missing_params = np.append('a', missing_params)

            log.writelog("WARNING: Missing parameters ["
                         f"{', '.join(missing_params)}] in your EPF which "
                         "are required to account for light-travel time.\n")

            if 't_secondary' not in self.parameters.dict.keys():
                log.writelog("         You should either add these parameters,"
                             " fit for t_secondary (but note that the\n"
                             "         fitted t_secondary value will not have "
                             "accounted for light-travel time), or you\n"
                             "         should set compute_ltt to False in your"
                             " ECF.")
            else:
                log.writelog("         While you are fitting for t_secondary "
                             "which will help, note that the fitted\n"
                             "         t_secondary value will not have "
                             "accounted for light-travel time. You should\n"
                             "         either add the missing parameters or "
                             "set compute_ltt to False in your ECF.")

            log.writelog("         Setting compute_ltt to False for now!")
            self.compute_ltt = False

    def eval(self, channel=None, pid=None, **kwargs):
        """Evaluate the function with the given values.

        Parameters
        ----------
        channel : int; optional
            If not None, only consider one of the channels. Defaults to None.
        pid : int; optional
            Planet ID, default is None which combines the models from
            all planets.
        **kwargs : dict
            Must pass in the time array here if not already set.

        Returns
        -------
        lcfinal : ndarray
            The value of the model at the times self.time.
        """
        nchan, channels = self._channels(channel)

        if pid is None:
            pid_iter = range(self.num_planets)
        else:
            pid_iter = [pid,]

        # Get the time
        if self.time is None:
            self.time = kwargs.get('time')

        # Set all parameters
        lcfinal = np.ma.array([])
        for chan in channels:
            time = self.time
            if self.multwhite:
                # Split the arrays that have lengths of the original time axis
                time = split([time, ], self.nints, chan)[0]

            light_curve = np.ma.zeros(len(time))
            for pid in pid_iter:
                # Initialize planet
                pl_params = PlanetParams(self, pid, chan)

                # Enforce physicality to avoid crashes
                if not ((0 < pl_params.per) and (0 < pl_params.inc < 90) and
                        (1 < pl_params.a) and (-1 <= pl_params.ecosw <= 1) and
                        (-1 <= pl_params.esinw <= 1)):
                    # Returning nans or infs breaks the fits, so this was
                    # the best I could think of
                    light_curve = 1e6*np.ma.ones(time.shape)
                    break

                # Compute light travel time
                if self.compute_ltt:
                    self.adjusted_time = correct_light_travel_time(time,
                                                                   pl_params)
                else:
                    self.adjusted_time = time

                if pl_params.t_secondary is None:
                    # If not explicitly fitting for the time of eclipse, get
                    # the time of eclipse from the time of transit, period,
                    # eccentricity, and argument of periastron
                    pl_params.t_secondary = get_ecl_midpt(pl_params)

                # Make the eclipse model
                m_eclipse = self.transit_model(pl_params,
                                               self.adjusted_time,
                                               transittype='secondary')
                light_curve += m_eclipse.light_curve(pl_params)-1

            lcfinal = np.ma.append(lcfinal, light_curve)

        return lcfinal
