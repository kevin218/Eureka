import numpy as np

from ..lib.readECF import MetaClass

JAX_OPTIMIZERS = ('lsq_jax', 'optimistix')
JAX_FITTERS = (*JAX_OPTIMIZERS, 'nuts', 'jaxns')


def _parse_name_list(value):
    """Return an ECF list of names as a list of complete strings.

    MetaClass.read leaves unquoted lists such as ``[lsq_jax,nuts]`` as a
    single string, which would otherwise make membership checks match
    substrings or characters.

    Parameters
    ----------
    value : str or iterable of str
        The value read from the ECF.

    Returns
    -------
    list of str
        The individual names.
    """
    if isinstance(value, str):
        value = value.strip()
        if value.startswith('[') and value.endswith(']'):
            value = value[1:-1]
        value = value.split(',')
    names = [str(name).strip().strip('\'"') for name in value]
    return [name for name in names if name]


class S5MetaClass(MetaClass):
    '''A class to hold Eureka! S5 metadata.

    This class loads a Stage 5 Eureka! Control File (ecf) and lets you
    query the parameters and values.
    '''

    def __init__(self, folder=None, file=None, eventlabel=None, **kwargs):
        '''Initialize the MetaClass object.

        Parameters
        ----------
        folder : str; optional
            The folder containing an ECF file to be read in. Defaults to None
            which resolves to './'.
        file : str; optional
            The ECF filename to be read in. Defaults to None which first tries
            to find the filename using eventlabel and stage, and if that fails
            results in an empty MetaClass object.
        eventlabel : str; optional
            The unique identifier for these data.
        **kwargs : dict
            Any additional parameters to be loaded into the MetaClass after
            the ECF has been read in
        '''
        # Remove the stage from kwargs if present
        if 'stage' in kwargs:
            kwargs.pop('stage')

        super().__init__(folder, file, eventlabel, stage=5, **kwargs)

    def set_defaults(self):
        '''Set Stage 5 specific defaults for generic instruments.

        '''
        # Make sure the S3 expand parameter is defined
        # (to allow resuming from old analyses)
        self.expand = getattr(self, 'expand', 1)

        self.ncpu = getattr(self, 'ncpu', 4)

        # Joint fit of multiple white lightcurves?
        self.multwhite = getattr(self, 'multwhite', False)

        # Allow manual skipping of some channels during fitting
        # Must be provided as a list of zero-indexed integers
        self.skip_channels = getattr(self, 'skip_channels', [])
        if not np.all([isinstance(ch, int) for ch in self.skip_channels]):
            raise TypeError('meta.skip_channels must be a list of integers.')

        # Used to allow sharing of some parameters only between channels that
        # share the same wavelength. Can be helpful for multwhite fits of data
        # from many different channels where some parameters are shared across
        # all channels (e.g. orbital parameters), while others are only shared
        # between channels with the same wavelength (e.g. planetary radius).
        self.wl_groups = getattr(self, 'wl_groups', None)
        if self.wl_groups is not None:
            print('Using wl_groups:', self.wl_groups)

        # Repeat Stage 5 for each of the aperture sizes run from Stage 3?
        self.allapers = getattr(self, 'allapers', False)

        if not self.allapers:
            # The user indicated in the ecf that they only want to consider one
            # aperture in which case the code will consider only the one which
            # made s4_meta. Alternatively, if S4 was run without allapers, S5
            # will already only consider that one
            self.spec_hw_range = [self.spec_hw, ]
            self.bg_hw_range = [self.bg_hw, ]
        else:
            self.spec_hw_range = getattr(self, 'spec_hw_range',
                                         [self.spec_hw,])
            self.bg_hw_range = getattr(self, 'bg_hw_range',
                                       [self.spec_hw,])
        # Make sure hw_range attributes are lists
        if not isinstance(self.spec_hw_range, (list, np.ndarray)):
            self.spec_hw_range = [self.spec_hw_range, ]
        if not isinstance(self.bg_hw_range, (list, np.ndarray)):
            self.bg_hw_range = [self.bg_hw_range, ]

        # Manual clipping in time
        self.manual_clip = getattr(self, 'manual_clip', None)

        # Fitted model details - must be passed in through the ECF
        self.fit_par = getattr(self, 'fit_par')
        self.fit_method = _parse_name_list(getattr(self, 'fit_method'))
        self.run_myfuncs = _parse_name_list(getattr(self, 'run_myfuncs'))

        # Fitted model details - can use some safe defaults
        self.num_planets = getattr(self, 'num_planets', 1)
        self.compute_ltt = getattr(self, 'compute_ltt', None)
        self.force_positivity = getattr(self, 'force_positivity', False)
        # Path to ECSV file containing common mode variations
        self.common_mode_file = getattr(self, 'common_mode_file', None)
        if self.common_mode_file is not None:
            # Require the common mode name to be specified
            # if a common_mode_file is provided
            self.common_mode_name = getattr(self, 'common_mode_name')
        # The following is only relevant for the starry model
        self.mutualOccultations = getattr(self, 'mutualOccultations', True)

        # Use of modelled LD coefficients
        self.use_generate_ld = getattr(self, 'use_generate_ld', None)
        self.ld_file = getattr(self, 'ld_file', None)
        self.ld_file_white = getattr(self, 'ld_file_white', None)
        if not all([self.use_generate_ld is None, self.ld_file is None,
                    self.ld_file_white is None]):
            # Only set this parameter to True if relevant
            self.recenter_ld_prior = getattr(self, 'recenter_ld_prior', True)
        else:
            # Set this to False if not relevant
            self.recenter_ld_prior = getattr(self, 'recenter_ld_prior', False)

        # Use of modelled spot contrast coefficients
        self.spotcon_file = getattr(self, 'spotcon_file', None)
        self.spotcon_file_white = getattr(self, 'spotcon_file_white', None)
        if not all([self.spotcon_file is None,
                    self.spotcon_file_white is None]):
            # Only set this parameter to True if relevant
            self.recenter_spotcon_prior = getattr(
                self, 'recenter_spotcon_prior', True)
        else:
            # Default to False since it ends up being checked later
            self.recenter_spotcon_prior = False

        # Catwoman convergence-aiding parameters
        self.catwoman_fac = getattr(self, 'catwoman_fac', None)
        self.catwoman_max_err = getattr(self, 'catwoman_max_err', 1.0)

        # General fitter, fitparams CSV file to resume from
        self.old_fitparams = getattr(self, 'old_fitparams', None)

        # lsq inputs
        self.lsq_method = getattr(self, 'lsq_method', 'Powell')
        self.lsq_tol = getattr(self, 'lsq_tol', 1e-7)
        self.lsq_maxiter = getattr(self, 'lsq_maxiter', None)

        # Optimistix inputs
        self.optimistix_method = getattr(self, 'optimistix_method', 'BFGS')
        self.optimistix_rtol = getattr(self, 'optimistix_rtol', 1e-7)
        self.optimistix_atol = getattr(self, 'optimistix_atol', 1e-7)
        self.optimistix_max_steps = getattr(self, 'optimistix_max_steps', 256)

        # emcee inputs
        self.old_chain = getattr(self, 'old_chain', None)
        self.lsq_first = getattr(self, 'lsq_first', False)
        if 'emcee' in self.fit_method:
            # Must be provided in the ECF if relevant
            self.run_nsteps = getattr(self, 'run_nsteps')
            self.run_nwalkers = getattr(self, 'run_nwalkers')
            self.run_nburn = getattr(self, 'run_nburn')
            self.stretch_scale = getattr(self, 'stretch_scale', 2.0)
            if not self.stretch_scale > 1:
                raise ValueError('stretch_scale must be greater than 1.')

        # dynesty inputs
        self.run_nlive = getattr(self, 'run_nlive', 'min')
        self.run_bound = getattr(self, 'run_bound', 'multi')
        self.run_sample = getattr(self, 'run_sample', 'auto')
        self.run_tol = getattr(self, 'run_tol', 0.1)
        self.dynesty_checkpoint = getattr(self, 'dynesty_checkpoint', False)
        self.dynesty_resume = getattr(self, 'dynesty_resume', False)
        if not isinstance(self.dynesty_checkpoint, bool):
            raise TypeError(
                'dynesty_checkpoint must be a boolean.')
        if not isinstance(self.dynesty_resume, bool):
            raise TypeError(
                'dynesty_resume must be a boolean.')
        self.dynesty_checkpoint_every = getattr(
            self, 'dynesty_checkpoint_every', 600)
        self.old_dynesty_checkpoint = getattr(
            self, 'old_dynesty_checkpoint', None)
        self.dynesty_maxiter = getattr(self, 'dynesty_maxiter', None)
        self.dynesty_maxcall = getattr(self, 'dynesty_maxcall', None)

        # dynamic dynesty inputs
        self.run_dynamic = getattr(self, 'run_dynamic', False)
        if not isinstance(self.run_dynamic, bool):
            raise TypeError(
                'run_dynamic must be a boolean.')
        if self.run_dynamic:
            self.run_nlive_batch = getattr(self, 'run_nlive_batch', 'auto')
            self.run_pfrac = getattr(self, 'run_pfrac', 0.5)
            if self.run_pfrac <= 0 or self.run_pfrac >= 1:
                raise ValueError(
                    'run_pfrac must be between 0 and 1, exclusive.')

        if 'jaxns' in self.fit_method:
            self.jaxns_nlive = getattr(self, 'jaxns_nlive', None)
            self.jaxns_max_samples = getattr(self, 'jaxns_max_samples', None)
            self.jaxns_num_samples = getattr(self, 'jaxns_num_samples', 2000)
            self.jaxns_seed = getattr(self, 'jaxns_seed', 1)
            self.jaxns_remaining_evidence = getattr(
                self, 'jaxns_remaining_evidence', 1e-3)
            for setting in ('jaxns_nlive', 'jaxns_max_samples',
                            'jaxns_num_samples'):
                value = getattr(self, setting)
                if value is None and setting != 'jaxns_num_samples':
                    continue
                if type(value) is not int or value <= 0:
                    raise ValueError(f'{setting} must be a positive integer.')
            if (type(self.jaxns_seed) is not int or
                    not 0 <= self.jaxns_seed < 2**32):
                raise ValueError('jaxns_seed must be an unsigned 32-bit '
                                 'integer.')
            if not 0 < self.jaxns_remaining_evidence < 1:
                raise ValueError('jaxns_remaining_evidence must be between '
                                 'zero and one, exclusive.')

        # numpyro NUTS sampler settings
        self.nuts_init_fitter = getattr(self, 'nuts_init_fitter', None)
        if (self.nuts_init_fitter is not None and
                self.nuts_init_fitter not in JAX_OPTIMIZERS):
            raise ValueError(
                "nuts_init_fitter must be None, 'lsq_jax', or 'optimistix'.")
        self.chains = getattr(self, 'chains', 3)
        self.dense_mass = getattr(self, 'dense_mass', False)
        self.nuts_regularize_mass_matrix = getattr(
            self, 'nuts_regularize_mass_matrix', True)
        if 'nuts' in self.fit_method:
            # Must be provided in the ECF if relevant
            self.run_nsteps = getattr(self, 'run_nsteps')
            self.run_nburn = getattr(self, 'run_nburn')

        # Starry eclipse mapping pixel-sampling parameters
        self.pixelsampling = getattr(self, 'pixelsampling', False)
        self.oversample = getattr(self, 'oversample', 3)
        if self.pixelsampling:
            # Must be provided in the ECF if relevant
            self.ydeg = getattr(self, 'ydeg')
            # Compute the number of pixels used in sampling
            raise NotImplementedError(
                'Pixel sampling has not been ported to jaxoplanet. '
                'Set pixelsampling=False and fit Ylm coefficients instead.')
        else:
            self.ydeg = getattr(self, 'ydeg', None)
            self.npix = 0

        # GP inputs
        self.kernel_inputs = getattr(self, 'kernel_inputs', ['time'])
        self.kernel_class = getattr(self, 'kernel_class', ['Matern32'])
        use_jax = any(f in self.fit_method for f in JAX_FITTERS)
        default_gp = 'tinygp' if use_jax else 'celerite'
        self.GP_package = getattr(self, 'GP_package', default_gp)
        self.useHODLR = getattr(self, 'useHODLR', False)

        # Plotting controls
        self.interp = getattr(self, 'interp', True)

        # Diagnostics
        self.interp = getattr(self, 'interp', False)
        self.isplots_S5 = getattr(self, 'isplots_S5', 3)
        self.nbin_plot = getattr(self, 'nbin_plot', None)
        self.testing_S5 = getattr(self, 'testing_S5', False)
        self.testing_model = getattr(self, 'testing_model', False)
        self.hide_plots = getattr(self, 'hide_plots', True)
        self.verbose = getattr(self, 'verbose', True)

        # Project directory
        self.topdir = getattr(self, 'topdir')  # Must be provided in the ECF

        # Directories relative to topdir
        self.inputdir = getattr(self, 'inputdir', 'Stage4')
        if self.multwhite:
            # Must be provided in the ECF if relevant
            self.inputdirlist = getattr(self, 'inputdirlist')
        self.outputdir = getattr(self, 'outputdir', 'Stage5')
