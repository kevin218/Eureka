import celerite2
import george
import numpy as np
import tinygp
from george import kernels

from ...lib.split_channels import split
from ..likelihood import update_uncertainty
from .Model import Model


class GPModel(Model):
    """Model for Gaussian Process (GP)"""
    def __init__(self, kernel_types, kernel_input_names, lc,
                 gp_code_name='celerite', normalize=False,
                 useHODLR=False, **kwargs):
        """Initialize the GP model.

        Parameters
        ----------
        kernel_types : list[str]
            The types of GP kernels to use (e.g., ['Matern32']).
        kernel_input_names : list[str]
            Names of GP inputs (currently only 'time' is supported).
        lc : eureka.S5_lightcurve_fitting.lightcurve
            The current lightcurve object.
        gp_code_name : {'george','celerite','tinygp'}; optional
            GP backend. Default is 'celerite'.
        normalize : bool; optional
            If True, standardize inputs (mean 0, std 1). Default False.
            For details on the benefits of normalization, see e.g.
            Evans et al. 2017.
        useHODLR : bool; optional
            If True and gp_code_name == 'george', use george's HODLRSolver.
            Default is False.
        **kwargs : dict
            Additional parameters to pass to
            eureka.S5_lightcurve_fitting.models.Model.__init__().
        """
        super().__init__(kernel_types=kernel_types,
                         nkernels=len(kernel_types),
                         kernel_input_names=kernel_input_names,
                         kernel_inputs=None,
                         gp_code_name=gp_code_name, normalize=normalize,
                         useHODLR=useHODLR, fit_lc=np.ma.ones(lc.flux.shape),
                         flux=lc.flux, unc=lc.unc, unc_fit=lc.unc_fit,
                         **kwargs)
        self.name = 'GP'

        # Define model type (physical, systematic, other)
        self.modeltype = 'GP'

        # Do some initial sanity checks and raise errors if needed
        self.sho = 'SHO' in self.kernel_types
        if self.sho:
            if (list(self.kernel_types) != ['SHO'] or
                    self.gp_code_name not in ('celerite', 'tinygp') or
                    list(self.kernel_input_names) != ['time']):
                raise ValueError('SHO requires one time kernel and '
                                 'GP_package = celerite or tinygp.')
            for chan in self.fitted_channels:
                self._sho_quality(chan)
        if self.gp_code_name == 'celerite':
            if self.nkernels > 1:
                raise AssertionError(
                    'celerite2 cannot compute multi-dimensional GPs. '
                    'Use a single kernel or a different GP backend.'
                )
            if self.kernel_types[0] not in ('Matern32', 'SHO'):
                raise AssertionError(
                    'Our celerite2 implementation currently supports only '
                    'Matern32 and SHO kernels.'
                )

    def _sho_quality(self, chan):
        quality = self._get_param_value('Q', default=None, chan=chan)
        if quality is None or not np.isfinite(quality) or quality <= 0.:
            raise ValueError(f'SHO requires a finite, positive Q for channel '
                             f'{chan}.')
        return quality

    def update(self, newparams, **kwargs):
        """Update parameters and refresh uncertainty fit array."""
        # Inherit from Model class
        super().update(newparams, **kwargs)
        self.unc_fit = update_uncertainty(newparams, self.nints, self.unc,
                                          self.freenames, self.nchannel_fitted,
                                          model=self)

    def eval(self, fit_lc, channel=None, gp=None, **kwargs):
        """Compute the GP predictive mean of residuals.

        Parameters
        ----------
        fit_lc : ndarray
            The current (non-GP) model evaluation.
        channel : int; optional
            If not None, only consider one of the channels. Defaults to None.
        gp : celerite2.GP, george.GP, or tinygp.GaussianProcess; optional
            Pre-built GP object to reuse; if None, a new one is created.
        **kwargs : dict
            Must include 'time' if self.time is None.

        Returns
        -------
        lcfinal : np.ma.MaskedArray
            Predicted GP systematics (same shape as time).
        """
        input_gp = gp
        nchan, channels = self._channels(channel)

        # Get the time
        if self.time is None:
            self.time = kwargs.get('time')

        lcfinal = np.zeros(0)
        for chan in channels:
            if self.nchannel_fitted > 1:
                # get flux and uncertainties for current channel
                flux, unc_fit = split([self.flux, self.unc_fit],
                                      self.nints, chan)
                if nchan > 1:
                    fit_lc_temp = split([fit_lc, ], self.nints, chan)[0]
                else:
                    # If only a specific channel is being evaluated, then only
                    # that channel's fitted model will be passed in
                    fit_lc_temp = fit_lc
            else:
                # get flux and uncertainties for current channel
                flux = self.flux
                fit_lc_temp = fit_lc
                unc_fit = self.unc_fit
            residuals = flux-fit_lc_temp

            if self.multwhite:
                time = split([self.time, ], self.nints, chan)[0]
            else:
                time = self.time

            # Remove poorly handled invalid values
            good = (~np.ma.getmaskarray(np.ma.masked_invalid(time)) &
                    ~np.ma.getmaskarray(np.ma.masked_invalid(residuals)) &
                    ~np.ma.getmaskarray(np.ma.masked_invalid(unc_fit)))
            unc_fit = unc_fit[good]
            if isinstance(unc_fit, np.ma.MaskedArray):
                unc_fit = unc_fit.data
            residuals = residuals[good]
            if isinstance(residuals, np.ma.MaskedArray):
                residuals = residuals.data
            if not len(residuals):
                lcfinal = np.ma.append(lcfinal, np.ma.masked_all(len(time)))
                continue

            # Build or reuse the GP object
            if input_gp is None:
                gp = self.setup_GP(chan, unc_fit, good)
            else:
                gp = input_gp
                # If caller passed a pre-built GP, we may still need
                # to the compute the inputs.
                if self.kernel_inputs is None:
                    self.setup_inputs()

            if self.gp_code_name == 'george':
                kin = self.kernel_inputs[chan][:, good].T
                gp.compute(kin, unc_fit)
                mu = gp.predict(residuals, kin, return_cov=False)
            elif self.gp_code_name == 'celerite':
                order = self._compute_celerite(gp, chan, good, unc_fit)
                mu = gp.predict(residuals[order])[np.argsort(order)]
            elif self.gp_code_name == 'tinygp':
                if isinstance(gp.kernel, tinygp.kernels.quasisep.Quasisep):
                    order = np.argsort(self.kernel_inputs[chan][0][good])
                    mu = np.asarray(gp.predict(residuals[order]))[
                        np.argsort(order)]
                else:
                    mu = gp.predict(residuals)
            else:
                raise ValueError(f'Unknown gp_code_name: {self.gp_code_name}')

            # Re-insert and mask bad values
            mu_full = np.ma.masked_all(len(time))
            mu_full[good] = mu
            mu_full = np.ma.masked_where(~good, mu_full)

            # Append to the full list
            lcfinal = np.ma.append(lcfinal, mu_full)

        return lcfinal

    def setup_inputs(self):
        """Build kernel input arrays; standardize if requested.

        Currently supports only 'time' as an input dimension. When
        normalize=True, inputs are standardized to zero mean and unit std.
        """
        # Store by real channel id to avoid index mismatches.
        self.kernel_inputs = {}
        for chan in self.fitted_channels:
            time = self.time
            if self.multwhite:
                # Split the arrays that have lengths of the original time axis
                time = split([time, ], self.nints, chan)[0]

            kin_chan = np.ma.zeros((0, time.size))
            for name in self.kernel_input_names:
                if name == 'time':
                    x = np.ma.masked_invalid(np.ma.copy(self.time))
                else:
                    # add more input options here
                    raise ValueError(
                        'Only time-based GPs are currently supported; '
                        f"received '{name}'."
                    )

                if self.multwhite:
                    x = split([x, ], self.nints, chan)[0]

                if self.normalize and not self.sho:
                    x = (x-np.ma.mean(x))/np.ma.std(x)

                kin_chan = np.ma.append(kin_chan, x[np.newaxis], axis=0)

            self.kernel_inputs[chan] = kin_chan

    def _kernel_coordinates(self, chan, good):
        x = self.kernel_inputs[chan][0]
        if good is not None:
            x = x[good]
        x = np.asarray(x)
        if self.normalize and self.sho:
            # Use the same valid observations to standardize SHO in both
            # the ordinary and functional wrappers.
            std = np.std(x)
            x = (x - np.mean(x)) / (std if std > 0. else 1.)
        return x

    def _compute_celerite(self, gp, chan, good, unc_fit):
        x = self._kernel_coordinates(chan, good)
        order = np.argsort(x)
        gp.compute(x[order], yerr=unc_fit[order])
        return order

    def setup_GP(self, chan=0, unc_fit=None, good=None):
        """Set up GP kernels and GP object.

        Parameters
        ----------
        chan : int; optional
            The current channel index. Defaults to 0.
        unc_fit : ndarray; optional
            The uncertainties to use for GP setup. If None, uses self.unc_fit.
            Defaults to None.
        good : ndarray of bool; optional
            Mask of good data points. Only needed for tinygp backend.
            Defaults to None.

        Returns
        -------
        celerite2.GaussianProcess, george.GP, or tinygp.GaussianProcess
            The GP instance for the requested backend.
        """
        if self.kernel_inputs is None:
            self.setup_inputs()

        if unc_fit is None:
            unc_fit = self.unc_fit
            if self.nchannel_fitted > 1:
                unc_fit = split([unc_fit], self.nints, chan)[0]
            if good is not None:
                unc_fit = unc_fit[good]
        if isinstance(unc_fit, np.ma.MaskedArray):
            unc_fit = unc_fit.data

        # get the kernel which is the sum of the individual kernel functions
        kernel = self.get_kernel(self.kernel_types[0], 0, chan)
        for k in range(1, self.nkernels):
            kernel += self.get_kernel(self.kernel_types[k], k, chan)

        # Make the gp object
        if self.gp_code_name == 'george':
            if self.useHODLR:
                solver = george.solvers.HODLRSolver
            else:
                solver = None
            gp = george.GP(kernel, mean=0., fit_mean=False, solver=solver)
        elif self.gp_code_name == 'celerite':
            gp = celerite2.GaussianProcess(kernel, mean=0., fit_mean=False)
        elif self.gp_code_name == 'tinygp':
            kernel_inputs = self._kernel_coordinates(chan, good)
            solver_kwargs = {}
            if isinstance(kernel, tinygp.kernels.quasisep.Quasisep):
                order = np.argsort(kernel_inputs)
                kernel_inputs = kernel_inputs[order]
                unc_fit = unc_fit[order]
                solver_kwargs['assume_sorted'] = True
            gp = tinygp.GaussianProcess(kernel, kernel_inputs,
                                        diag=unc_fit**2, mean=0.,
                                        **solver_kwargs)

        return gp

    def get_kernel(self, kernel_name, k, chan=0):
        """Return a backend-specific kernel instance.

        Parameters
        ----------
        kernel_name : str
            Kernel type ('Matern32', 'ExpSquared', 'RationalQuadratic',
            'Exp', 'SHO').
        k : int
            Kernel index (0-based).
        chan : int; optional
            The current channel index. Defaults to 0.

        Returns
        -------
        kernel
            The requested kernel.

        Raises
        ------
        AssertionError
            When an unsupported kernel/backend combination is requested.
        """
        # Read per-kernel, per-channel params on demand using suffix rules.
        # A{ki}, m{ki} where ki = '' for k==0 else '1','2',...
        ki = '' if k == 0 else str(k)
        amp_log = self._get_param_value(f'A{ki}', chan=chan)
        metric_log = self._get_param_value(f'm{ki}', chan=chan)

        if self.gp_code_name == 'george':
            amp = np.exp(amp_log)
            metric = np.exp(metric_log*2)

            if kernel_name == 'Matern32':
                kernel = amp*kernels.Matern32Kernel(
                    metric, ndim=self.nkernels, axes=k)
            elif kernel_name == 'ExpSquared':
                kernel = amp*kernels.ExpSquaredKernel(
                    metric, ndim=self.nkernels, axes=k)
            elif kernel_name == 'RationalQuadratic':
                kernel = amp*kernels.RationalQuadraticKernel(
                    log_alpha=1, metric=metric, ndim=self.nkernels, axes=k)
            elif kernel_name == 'Exp':
                kernel = amp*kernels.ExpKernel(
                    metric, ndim=self.nkernels, axes=k)
            else:
                raise AssertionError(
                    f'Unsupported kernel for george: {kernel_name}. '
                    'Supported: Matern32, ExpSquared, RationalQuadratic, Exp.'
                )
        elif self.gp_code_name == 'celerite':
            sigma = np.sqrt(np.exp(amp_log))
            rho = np.exp(metric_log)
            if kernel_name == 'Matern32':
                kernel = celerite2.terms.Matern32Term(sigma=sigma, rho=rho)
            elif kernel_name == 'SHO':
                kernel = celerite2.terms.SHOTerm(
                    sigma=sigma, w0=np.sqrt(3) / rho,
                    Q=self._sho_quality(chan))
            else:
                raise AssertionError(
                    f'Unsupported kernel for celerite2: {kernel_name}. '
                    'Supported: Matern32, SHO.'
                )
        elif self.gp_code_name == 'tinygp':
            from ..jax_models.GPModel import build_tinygp_kernel
            quality = self._sho_quality(chan) if kernel_name == 'SHO' else None
            kernel = build_tinygp_kernel(kernel_name, amp_log, metric_log,
                                         quasiseparable=self.nkernels == 1,
                                         quality=quality)
        else:
            raise ValueError(f'Unknown gp_code_name: {self.gp_code_name}')

        return kernel

    def loglikelihood(self, fit_lc, channel=None):
        """Compute the GP log-likelihood.

        Parameters
        ----------
        fit_lc : ndarray
            The fitted (non-GP) model.
        channel : int; optional
            If provided, evaluate only that channel. Defaults to None.

        Returns
        -------
        float
            Log-likelihood from the selected GP backend.
        """
        nchan, channels = self._channels(channel)

        logL = 0.
        for chan in channels:
            if self.nchannel_fitted > 1:
                # get flux and uncertainties for current channel
                flux, unc_fit = split([self.flux, self.unc_fit],
                                      self.nints, chan)
                if channel is None:
                    fit_lc_temp = split([fit_lc, ], self.nints, chan)[0]
                else:
                    # If only a specific channel is being evaluated, then only
                    # that channel's fitted model will be passed in
                    fit_lc_temp = fit_lc
            else:
                # get flux and uncertainties for current channel
                flux = self.flux
                fit_lc_temp = fit_lc
                unc_fit = self.unc_fit
            residuals = flux-fit_lc_temp
            if self.multwhite:
                time = split([self.time, ], self.nints, chan)[0]
            else:
                time = self.time

            # Remove poorly handled invalid values
            good = (~np.ma.getmaskarray(np.ma.masked_invalid(time)) &
                    ~np.ma.getmaskarray(np.ma.masked_invalid(flux)) &
                    ~np.ma.getmaskarray(np.ma.masked_invalid(unc_fit)))
            unc_fit = unc_fit[good]
            if isinstance(unc_fit, np.ma.MaskedArray):
                unc_fit = unc_fit.data
            residuals = residuals[good]
            if np.ma.getmaskarray(np.ma.masked_invalid(residuals)).any():
                return -np.inf
            if isinstance(residuals, np.ma.MaskedArray):
                residuals = residuals.data
            if not len(residuals):
                continue
            if self.sho:
                quality = self._get_param_value('Q', default=None, chan=chan)
                if (quality is None or not np.isfinite(quality)
                        or quality <= 0.):
                    return -np.inf

            # set up GP with current parameters
            gp = self.setup_GP(chan, unc_fit, good)

            if self.gp_code_name == 'george':
                kin = self.kernel_inputs[chan][:, good].T
                gp.compute(kin, unc_fit)
                logL += gp.lnlikelihood(residuals, quiet=True)
            elif self.gp_code_name == 'celerite':
                order = self._compute_celerite(gp, chan, good, unc_fit)
                logL += gp.log_likelihood(residuals[order])
            elif self.gp_code_name == 'tinygp':
                if isinstance(gp.kernel, tinygp.kernels.quasisep.Quasisep):
                    order = np.argsort(self.kernel_inputs[chan][0][good])
                    residuals = residuals[order]
                logL += gp.log_probability(residuals)

        return logL
