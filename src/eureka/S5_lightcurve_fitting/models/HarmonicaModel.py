import numpy as np

try:
    from harmonica import HarmonicaTransit
except ImportError:
    HarmonicaTransit = None

from .BatmanModels import BatmanTransitModel


class HarmonicaTransitModel(BatmanTransitModel):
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
        if HarmonicaTransit is None:
            raise ImportError("Could not import harmonica. Make sure it is "
                              "installed.")
        # Inherit from BatmanTransitModel class
        super().__init__(**kwargs)
        self.name = 'harmonica transit'
        # Define transit model to be used
        self.transit_model = HarmonicaTransit

    def _planet_light_curve(self, planet, time):
        """Evaluate a single Harmonica transit.

        Parameters
        ----------
        planet : PlanetParams
            Orbital and stellar limb-darkening parameters, including the
            Fourier coefficients of the planet's transmission string.
        time : ndarray or numpy.ma.MaskedArray
            One-dimensional sample times in the same units as the orbit.

        Returns
        -------
        ndarray
            Normalized stellar flux at each time.
        """
        model = self.transit_model(time)
        model.set_orbit(t0=planet.t0, period=planet.per, a=planet.a,
                        inc=planet.inc * np.pi / 180., ecc=planet.ecc,
                        omega=planet.w * np.pi / 180.)
        model.set_stellar_limb_darkening(
            planet.u, limb_dark_law=planet.limb_dark)
        model.set_planet_transmission_string(planet.ab)
        return model.get_transit_light_curve()
