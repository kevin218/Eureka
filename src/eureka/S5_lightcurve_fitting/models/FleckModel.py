from copy import copy

import astropy.units as unit
import fleck
import numpy as np

from .BatmanModels import BatmanTransitModel


class FleckTransitModel(BatmanTransitModel):
    """Transit Model with Star Spots"""
    def __init__(self, **kwargs):
        """Initialize the fleck model

        Parameters
        ----------
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
            Can pass in the parameters, longparamlist, nchan, and
            paramtitles arguments here.
        """
        # Inherit from BatmanTransitModel class
        super().__init__(**kwargs)
        self.name = 'fleck transit'
        # Define transit model to be used
        self.transit_model = TransitModel

        self.spotcon_file = kwargs.get('spotcon_file')
        if self.spotcon_file:
            # Load spot contrast coefficients from a custom file
            try:
                spot_coeffs = np.genfromtxt(self.spotcon_file)
            except FileNotFoundError:
                raise Exception(f"The spot contrast file {self.spotcon_file}"
                                " could not be found.")

            # Load all spot contrasts into the parameters object
            log = kwargs.get('log')
            log.writelog("Using the following spot contrast values:")
            for c in range(self.nchannel_fitted):
                chan = self.fitted_channels[c]
                if c == 0 or self.nchannel_fitted == 1:
                    chankey = ''
                else:
                    chankey = f'_ch{chan}'
                item = f'spotcon{chankey}'
                if item in self.paramtitles:
                    contrast_val = spot_coeffs[chan]
                    log.writelog(f"{item}: {contrast_val}")
                    # Use the file value as the starting guess
                    self.parameters.dict[item][0] = contrast_val
                    # In a normal prior, center at the file value
                    if (self.parameters.dict[item][-1] == 'N' and
                            self.recenter_spotcon_prior):
                        self.parameters.dict[item][-3] = contrast_val
                    # Update the non-dictionary form as well
                    setattr(self.parameters, item,
                            self.parameters.dict[item])

    def _combine_transits(self, planets, time):
        """Add planetary flux changes to one rotating, spotted star.

        Parameters
        ----------
        planets : sequence of PlanetParams
            Parameters for a nonempty selection of planets in one channel.
            A negative radius represents an inverse transit.
        time : numpy.ma.MaskedArray
            One-dimensional sample times in the same units as the orbit and
            stellar rotation period.

        Returns
        -------
        ndarray or numpy.ma.MaskedArray
            The light curve divided by its first sample, or a fitting penalty
            of ``1e6`` at each sample for invalid spot geometry.
        """
        if len(planets) < 2:
            return super()._combine_transits(planets, time)

        for index, planet in enumerate(planets):
            model = self.transit_model(planet, time)
            flux, stellar_flux = model._flux(planet, include_stellar_flux=True)
            if flux is None:
                return 1e6*np.ma.ones(time.shape)
            if index == 0:
                light_curve = stellar_flux.copy()
            if planet.rp < 0:
                light_curve += stellar_flux - flux
            else:
                light_curve += flux - stellar_flux

        # Normalize the summed signal and the shared spot baseline together.
        return light_curve / light_curve[0]


class TransitModel():
    """
    Class for generating model transit light curves with fleck.
    """
    def __init__(self, pl_params, t, transittype="primary"):
        """
        Does some initial pre-checks and saves some parameters.

        Parameters
        ----------
        pl_params : object
            Contains the physical parameters for the transit model.
        t : array
            Array of times.
        transittype : str; optional
            Options are primary or secondary.  Default is primary.
        """
        if transittype != "primary":
            raise ValueError('The fleck transit model only allows transits and'
                             ' not eclipses.')

        if pl_params.limb_dark not in ['uniform', 'linear', 'quadratic',
                                       'kipping2013']:
            raise ValueError('limb_dark was set to "'
                             f'{self.parameters.limb_dark.value}" in '
                             'your EPF, while the fleck transit model only '
                             'allows "uniform", "linear", "quadratic" or '
                             '"kipping2013".')

        # store t for later use
        self.t = t

    def light_curve(self, pl_params):
        """
        Calculate a model light curve.

        Parameters
        ----------
        pl_params : object
            Contains the physical parameters for the transit model.

        Returns
        -------
        lc : ndarray
            Light curve.
        """
        flux, _ = self._flux(pl_params)
        if flux is None:
            return 1e6*np.ma.ones(self.t.shape)

        # Re-normalize to avoid degeneracy with c0.
        lc = flux / flux[0]
        if pl_params.rp < 0:
            lc = 2. - lc
        return lc

    def _flux(self, pl_params, include_stellar_flux=False):
        """Evaluate the spotted-star flux before light curve normalization.

        Parameters
        ----------
        pl_params : PlanetParams
            Transit, stellar rotation, and spot parameters for one planet.
            The transit uses the absolute radius for an inverse transit.
        include_stellar_flux : bool, optional
            Also evaluate the rotating star without planetary occultation at
            the same times.

        Returns
        -------
        flux : ndarray or None
            Flux including the transit, interpolated to ``self.t``. Invalid
            spot geometry gives ``None``.
        stellar_flux : ndarray or None
            Flux from the rotating star at ``self.t`` if requested and the
            spot geometry is valid.
        """
        # create arrays to hold values
        spotrad = np.zeros(0)
        spotlat = np.zeros(0)
        spotlon = np.zeros(0)

        for n in range(pl_params.nspots):
            # read radii, latitudes, longitudes, and contrasts
            if n > 0:
                spot_id = f'{n}'
            else:
                spot_id = ''
            spotrad = np.concatenate([
                spotrad, [getattr(pl_params, f'spotrad{spot_id}'),]])
            spotlat = np.concatenate([
                spotlat, [getattr(pl_params, f'spotlat{spot_id}'),]])
            spotlon = np.concatenate([
                spotlon, [getattr(pl_params, f'spotlon{spot_id}'),]])

        if np.any((np.abs(spotlat) > 90) | (np.abs(spotlon) > 180) |
                  (spotrad > 1)):
            return None, None

        if pl_params.rp < 0:
            pl_params = copy(pl_params)
            pl_params.rp *= -1

        npts = 300 if pl_params.spotnpts is None else pl_params.spotnpts
        fleck_times = np.linspace(self.t.data[0], self.t.data[-1], npts)
        phases = None
        if include_stellar_flux:
            phases = 2 * np.pi * (fleck_times / pl_params.spotrot) * unit.rad
        star = fleck.Star(spot_contrast=pl_params.spotcon,
                          u_ld=pl_params.u,
                          rotation_period=pl_params.spotrot,
                          phases=phases)
        spot_args = (spotlon[:, None]*unit.deg, spotlat[:, None]*unit.deg,
                     spotrad[:, None], pl_params.spotstari*unit.deg)
        fleck_flux = star.light_curve(*spot_args, planet=pl_params,
                                      times=fleck_times,
                                      fast=pl_params.fleck_fast).flatten()
        flux = np.interp(self.t, fleck_times, fleck_flux)
        stellar_flux = None
        if include_stellar_flux:
            fleck_stellar_flux = star.light_curve(*spot_args).flatten()
            stellar_flux = np.interp(self.t, fleck_times, fleck_stellar_flux)
        return flux, stellar_flux
