import jax.numpy as jnp
import numpy as np

from ...lib import astropytable
from ...lib.split_channels import split
from .JaxModel import JaxModel


def evaluate_common_mode_jax(time, cm_flux, nints, multwhite,
                             fitted_channels, param_dict,
                             finite_covariates=False):
    """Evaluate a quadratic decorrelation against a fixed time series.

    Parameters
    ----------
    time : array-like
        Exposure times on a shared time axis or concatenated by channel for
        a joint white-light fit.
    cm_flux : array-like
        Mean-subtracted common-mode measurements aligned with ``time``.
    nints : sequence of int
        Number of exposures per channel, used to split concatenated series.
    multwhite : bool
        Whether the fit uses concatenated white-light time series.
    fitted_channels : sequence of int
        Channel indices to evaluate, in output order.
    param_dict : dict
        Linear and quadratic coefficients keyed by ``cm1`` and ``cm2``,
        with optional channel-specific suffixes.
    finite_covariates : bool, optional
        Use a factor of one where the common-mode measurement is missing.
        Enable this when the caller excludes invalid exposures separately
        and supplies finite times for evaluation. By default, invalid times
        and measurements yield NaN factors.

    Returns
    -------
    jax.Array
        Multiplicative decorrelation factors concatenated in fitted channel
        order.
    """
    pieces = []
    for chan in fitted_channels:
        x = split([cm_flux], nints, chan)[0] if multwhite else cm_flux
        t = split([time], nints, chan)[0] if multwhite else time
        suffix = '' if chan == 0 else f'_ch{chan}'
        cm1 = param_dict.get(f'cm1{suffix}', param_dict.get('cm1', 0.))
        cm2 = param_dict.get(f'cm2{suffix}', param_dict.get('cm2', 0.))
        valid = jnp.isfinite(x)
        x = jnp.where(valid, x, 0.)
        piece = 1. + cm1 * x + cm2 * x**2
        if not finite_covariates:
            piece = jnp.where(valid & jnp.isfinite(t), piece, jnp.nan)
        pieces.append(piece)
    return jnp.concatenate(pieces)


class CommonModeModel(JaxModel):
    """Read a common-mode series once, then evaluate it with a pure kernel."""

    def __init__(self, meta, log, **kwargs):
        """Initialize the common mode model.

        Parameters
        ----------
        meta : eureka.lib.readECF.MetaClass
            The current metadata object. Must have ``common_mode_file``
            and ``common_mode_name`` attributes.
        log : logedit.Logedit
            The current log in which to output messages from this function.
        **kwargs : dict
            Additional parameters to pass to
            :class:`eureka.S5_lightcurve_fitting.jax_models.JaxModel`.
        """
        super().__init__(**kwargs)
        self.name = 'common_mode'
        self.modeltype = 'systematic'
        if (not hasattr(meta, 'common_mode_file') or
                not hasattr(meta, 'common_mode_name')):
            raise ValueError("meta must define 'common_mode_file' and "
                             "'common_mode_name'.")
        log.writelog(
            f'Reading {meta.common_mode_name} values from common-mode '
            f'systematics file: {meta.common_mode_file}.',
            mute=(not meta.verbose))
        table = astropytable.readtable(meta.common_mode_file)
        common = np.ma.masked_invalid(table[meta.common_mode_name])
        self.cm_flux = np.ma.filled(common - common.mean(), np.nan)

    def valid_covariates(self):
        """Identify exposures with a finite common-mode measurement.

        Returns
        -------
        ndarray of bool
            One flag per exposure in the stored common-mode series, in
            observation order. A flag is false for masked or non-finite
            measurements. For joint white-light fits the series contains the
            concatenated channel exposures.
        """
        return np.isfinite(self.cm_flux)

    def eval(self, channel=None, param_dict=None, *, time=None, nints=None,
             finite_covariates=False, **kwargs):
        """Evaluate the common-mode correction for the selected channels.

        Parameters
        ----------
        channel : int, optional
            Channel to evaluate. Defaults to all fitted channels.
        param_dict : dict, optional
            Parameter overrides for the common-mode coefficients.
        time : array-like, optional
            Time axis aligned with the stored common-mode series. Defaults
            to the stored time axis.
        nints : sequence of int, optional
            Number of exposures per channel. Defaults to the stored counts.
        finite_covariates : bool, optional
            Use a factor of one at missing measurements when the likelihood
            excludes these observations separately. Defaults to False.
        **kwargs : dict
            Additional options forwarded by the composite model.

        Returns
        -------
        jax.Array
            Multiplicative correction factors in fitted channel order.
        """
        return evaluate_common_mode_jax(
            jnp.asarray(self.time if time is None else time),
            jnp.asarray(self.cm_flux), self.nints if nints is None else nints,
            self.multwhite, self._channels(channel)[1],
            self._prepare_param_dict(param_dict),
            finite_covariates=finite_covariates)
