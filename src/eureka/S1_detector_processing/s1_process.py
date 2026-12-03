import os
import time as time_pkg
from copy import deepcopy

import numpy as np
from astropy.io import fits
from jwst.pipeline.calwebb_detector1 import Detector1Pipeline

from ..lib import logedit, util
from ..lib import manageevent as me
from .ramp_fitting import Eureka_RampFitStep
from .rscd import Eureka_RscdStep
from .s1_meta import S1MetaClass
from .superbias import Eureka_SuperBiasStep


def rampfitJWST(eventlabel, ecf_path=None, input_meta=None):
    """Process a Stage 0, _uncal.fits file to Stage 1 _rate.fits and
    _rateints.fits files.

    Steps taken to perform this processing can follow the default JWST
    pipeline, or alternative methods.

    Parameters
    ----------
    eventlabel : str
        The unique identifier for these data.
    ecf_path : str; optional
        The absolute or relative path to where ecfs are stored. Defaults to
        None which resolves to './'.
    input_meta : eureka.lib.readECF.MetaClass; optional
        An optional input metadata object, so you can manually edit the meta
        object without having to edit the ECF file.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    """
    t0 = time_pkg.time()

    input_meta = deepcopy(input_meta)

    if input_meta is None:
        meta = S1MetaClass(folder=ecf_path, eventlabel=eventlabel)
    else:
        meta = S1MetaClass(**input_meta.__dict__)

    # Create directories for Stage 1 processing outputs
    meta.run_s1 = util.makedirectory(meta, 'S1')
    meta.outputdir = util.pathdirectory(meta, 'S1', meta.run_s1)
    # Make a separate folder for plot outputs
    if not os.path.exists(meta.outputdir+'figs'):
        os.makedirs(meta.outputdir+'figs')

    # Create list of file segments
    meta = util.readfiles(meta)

    # First apply any instrument-specific defaults
    if meta.inst == 'miri':
        meta.set_MIRI_defaults()
    elif meta.inst == 'niriss':
        meta.set_NIRISS_defaults()
    elif meta.inst in ['nircam', 'nirspec']:
        meta.set_NIR_defaults()
    # Then apply instrument-agnostic defaults
    meta.set_defaults()

    # Output S2 log file
    meta.s1_logname = meta.outputdir + 'S1_' + meta.eventlabel + ".log"
    log = logedit.Logedit(meta.s1_logname)
    log.writelog("\nStarting Stage 1 Processing")
    log.writelog(f"Eureka! Version: {meta.version}", mute=True)
    log.writelog(f"Input directory: {meta.inputdir}")
    log.writelog(f'  Found {meta.num_data_files} data file(s) ending '
                 f'in {meta.suffix}.fits', mute=(not meta.verbose))
    log.writelog(f"Output directory: {meta.outputdir}")

    # Copy ecf
    log.writelog('Copying S1 control file')
    meta.copy_ecf()

    log.writelog(f"CRDS Context pmap: {meta.pmap}", mute=True)

    # If testing, only run the last file
    if meta.testing_S1:
        istart = meta.num_data_files - 1
    else:
        istart = 0

    for m in range(istart, meta.num_data_files):
        # Report progress
        meta.m = m
        filename = meta.segment_list[m]
        log.writelog(f'Starting file {m + 1} of {meta.num_data_files}')

        need_update = False
        with fits.open(filename) as hdulist:
            if (hdulist[0].header['INSTRUME'] == 'NIRCam'
                    and isinstance(hdulist[0].header['NDITHPTS'], str)):
                need_update = True

            meta.intstart = hdulist[0].header['INTSTART']-1
            meta.intend = hdulist[0].header['INTEND']
            meta.n_int = meta.intend-meta.intstart

        if need_update:
            with fits.open(filename, mode='update') as hdulist:
                # If the NDITHPTS header is a string, then it is an old
                # simulated file and we need to change it to an integer
                hdulist[0].header['NDITHPTS'] = int(
                    hdulist[0].header['NDITHPTS'])
                hdulist[0].header['NRIMDTPT'] = int(
                    hdulist[0].header['NRIMDTPT'])

        EurekaS1Pipeline().run_eurekaS1(filename, meta, log)

    # Calculate total run time
    total = (time_pkg.time() - t0) / 60.
    log.writelog('\nTotal time (min): ' + str(np.round(total, 2)))

    # make citations for current stage
    util.make_citations(meta, 1)

    # Save results
    if meta.save_results:
        log.writelog('Saving Metadata')
        me.saveevent(meta, meta.outputdir+'S1_'+meta.eventlabel+"_Meta_Save",
                     save=[])

    log.closelog()

    return meta


class EurekaS1Pipeline(Detector1Pipeline):
    '''A wrapper class for jwst.pipeline.calwebb_detector1.Detector1Pipeline

    This wrapper class allows non-standard changes to Stage 1 for Eureka!.
    '''

    step_defs = {
        **Detector1Pipeline.step_defs,
        'rscd': Eureka_RscdStep,
        'ramp_fit': Eureka_RampFitStep,
    }

    def run_eurekaS1(self, filename, meta, log):
        '''Reduces uncal files from STScI into rateints files.

        Parameters
        ----------
        filename : str
            A string pointing to the uncal file to be operated on.
        meta : eureka.lib.readECF.MetaClass
            The metadata object.
        log : logedit.Logedit
            The open log in which notes from this step can be added.
        '''
        # Define superbias offset procedure
        self.superbias = Eureka_SuperBiasStep()
        self.superbias.s1_meta = meta
        self.superbias.s1_log = log

        # Reset suffix and assign whether to save the output directory
        self.suffix = None
        self.save_results = meta.save_results
        self.output_dir = meta.outputdir

        # Instrument Non-Specific Steps
        self.group_scale.skip = meta.skip_group_scale
        self.dq_init.skip = meta.skip_dq_init
        if meta.custom_mask:
            self.dq_init.override_mask = meta.mask_file
        self.saturation.skip = meta.skip_saturation
        self.ipc.skip = meta.skip_ipc
        self.refpix.skip = meta.skip_refpix
        self.linearity.skip = meta.skip_linearity
        if meta.custom_linearity:
            self.linearity.override_linearity = meta.linearity_file
        self.dark_current.skip = meta.skip_dark_current
        self.jump.skip = meta.skip_jump
        self.jump.maximum_cores = meta.maximum_cores
        self.jump.rejection_threshold = meta.jump_rejection_threshold
        self.jump.minimum_sigclip_groups = meta.minimum_sigclip_groups
        if meta.expand_large_events is not None:
            self.jump.expand_large_events = meta.expand_large_events
        if meta.expand_factor is not None:
            self.jump.expand_factor = meta.expand_factor
        if meta.min_jump_to_flag_neighbors is not None:
            self.jump.min_jump_to_flag_neighbors = \
                meta.min_jump_to_flag_neighbors
        if meta.sat_required_snowball is not None:
            self.jump.sat_required_snowball = meta.sat_required_snowball
        if meta.edge_size is not None:
            self.jump.edge_size = meta.edge_size
        self.clean_flicker_noise.skip = meta.skip_clean_flicker_noise
        self.gain_scale.skip = meta.skip_gain_scale

        # Instrument Specific Steps
        if meta.inst in ['nircam', 'niriss', 'nirspec']:
            self.persistence.skip = meta.skip_persistence
            self.superbias.skip = meta.skip_superbias
            if meta.custom_bias:
                self.superbias.override_superbias = meta.superbias_file
        elif meta.inst in ['miri']:
            self._configure_miri_steps(meta)

        # Configure the custom ramp fitting step constructed by the pipeline
        self.ramp_fit.algorithm = meta.ramp_fit_algorithm
        self.ramp_fit.maximum_cores = meta.maximum_cores
        self.ramp_fit.skip = meta.skip_ramp_fitting
        self.ramp_fit.firstgroup = meta.ramp_fit_firstgroup
        self.ramp_fit.lastgroup = meta.ramp_fit_lastgroup
        self.ramp_fit.suppress_one_group = meta.ramp_fit_suppress_one_group
        self.ramp_fit.s1_meta = meta
        self.ramp_fit.s1_log = log

        # Default ramp fitting settings
        if self.ramp_fit.algorithm in ['OLS', 'OLS_C']:
            self.ramp_fit.weighting = meta.default_ramp_fit_weighting
            # Some weighting methods need additional parameters
            if self.ramp_fit.weighting == 'fixed':
                self.ramp_fit.fixed_exponent = \
                    meta.default_ramp_fit_fixed_exponent
            elif self.ramp_fit.weighting == 'custom':
                self.ramp_fit.custom_snr_bounds = \
                    meta.default_ramp_fit_custom_snr_bounds
                self.ramp_fit.custom_exponents = \
                    meta.default_ramp_fit_custom_exponents

        # Run Stage 1
        self.run(filename)

        return

    def _configure_miri_steps(self, meta):
        """Configure the MIRI-specific detector-level pipeline steps.

        The deprecated firstframe step is disabled because its functionality
        is included in the JWST RSCD step. Eureka!'s RSCD group-count
        overrides are transferred to the configured step. When 390 Hz noise
        removal is requested, lastframe and RSCD are deferred until the custom
        correction has used the unflagged ramp data.

        Parameters
        ----------
        meta : eureka.lib.readECF.MetaClass
            Stage 1 metadata containing the MIRI step skip flags, RSCD group
            counts, and EMI-correction settings.

        Returns
        -------
        None
            This method configures pipeline step attributes in place.
        """
        # FirstFrameStep is deprecated in jwst 2.0 and its functionality is
        # now included in RscdStep. Keep it disabled while it remains part of
        # Detector1Pipeline.
        if hasattr(self, 'firstframe'):
            self.firstframe.skip = True

        self.rscd.group_skip1 = meta.rscd_group_skip1
        self.rscd.group_skip = meta.rscd_group_skip

        # The 390 Hz correction needs access to all groups. Defer group
        # flagging until after that correction is complete.
        defer_group_flagging = meta.remove_390hz
        self.lastframe.skip = meta.skip_lastframe or defer_group_flagging
        self.rscd.skip = meta.skip_rscd or defer_group_flagging

        self.reset.skip = meta.skip_reset
        self.emicorr.skip = meta.skip_emicorr
        self.emicorr.algorithm = meta.emicorr_algorithm
