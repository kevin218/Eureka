#! /usr/bin/env python

# Eureka! Stage 3 reduction pipeline

# Proposed Steps
# --------------
# 1.  Read in all data frames and header info from Stage 2 data products DONE
# 2.  Record JD and other relevant header information DONE
# 3.  Apply light-time correction (if necessary) DONE
# 4.  Calculate trace and 1D+2D wavelength solutions (if necessary)
# 5.  Make flats, apply flat field correction (Stage 2)
# 6.  Manually mask regions DONE
# 7.  Compute difference frames OR slopes (Stage 1)
# 8.  Perform outlier rejection of BG region DONE
# 9.  Background subtraction DONE
# 10. Compute 2D drift, apply rough (integer-pixel) correction
# 11. Full-frame outlier rejection for time-series stack of NDRs
# 12. Apply sub-pixel 2D drift correction
# 13. Extract spectrum through summation DONE
# 14. Compute median frame DONE
# 15. Optimal spectral extraction DONE
# 16. Save Stage 3 data products
# 17. Produce plots DONE

import os
import time as time_pkg
from copy import deepcopy

import astraeus.xarrayIO as xrio
import numpy as np
import psutil
from stdatamodels.jwst.datamodels import CubeModel
from tqdm import tqdm

from ..lib import apphot, centerdriver, logedit, util
from ..lib import manageevent as me
from . import background as bg
from . import bright2flux as b2f
from . import optspex, plots_s3, source_pos
from .s3_meta import S3MetaClass


def reduce(eventlabel, ecf_path=None, s2_meta=None, input_meta=None):
    '''Reduces data images and calculates optimal spectra.

    Parameters
    ----------
    eventlabel : str
        The unique identifier for these data.
    ecf_path : str; optional
        The absolute or relative path to where ecfs are stored.
        Defaults to None which resolves to './'.
    s2_meta : eureka.lib.readECF.MetaClass; optional
        The metadata object from Eureka!'s S2 step (if running S2 and S3
        sequentially). Defaults to None.
    input_meta : eureka.lib.readECF.MetaClass; optional
        An optional input metadata object, so you can manually edit the meta
        object without having to edit the ECF file.

    Returns
    -------
    spec : xarray.Dataset
        The xarray Dataset containing the time-series of 1D spectra.
    meta : eureka.lib.readECF.MetaClass
        The metadata object with attributes added by S3.
    '''
    s2_meta = deepcopy(s2_meta)
    input_meta = deepcopy(input_meta)

    if input_meta is None:
        meta = S3MetaClass(folder=ecf_path, eventlabel=eventlabel)
    else:
        meta = S3MetaClass(**input_meta.__dict__)

    if s2_meta is None:
        # Locate the old MetaClass savefile, and load new ECF into
        # that old MetaClass
        s2_meta, meta.inputdir, meta.inputdir_raw = \
            me.findevent(meta, 'S2', allowFail=True)
    else:
        # Running these stages sequentially, so can safely assume
        # the path hasn't changed
        meta.inputdir = s2_meta.outputdir
        meta.inputdir_raw = meta.inputdir[len(meta.topdir):]

    if s2_meta is None:
        # Attempt to find subdirectory containing S2 FITS files
        meta = util.find_fits(meta)
    else:
        meta = S3MetaClass(**me.mergeevents(meta, s2_meta).__dict__)

    # Create list of file segments
    meta = util.readfiles(meta)

    # First apply any instrument-specific defaults
    if meta.photometry:
        if meta.inst == 'miri':
            meta.set_MIRI_Photometry_defaults()
        elif meta.inst == 'nircam':
            meta.set_NIRCam_Photometry_defaults()
        elif meta.inst in ('nirspec', 'niriss'):
            raise NotImplementedError(
                f'Stage 3 photometry is not implemented for {meta.inst}.')
    else:
        if meta.inst == 'miri':
            meta.set_MIRI_defaults()
        elif meta.inst == 'nircam':
            meta.set_NIRCam_defaults()
        elif meta.inst == 'nirspec':
            meta.set_NIRSpec_defaults()
        elif meta.inst == 'niriss':
            meta.set_NIRISS_defaults()
        elif meta.inst == 'wfc3':
            meta.set_WFC3_defaults()
    # Then apply instrument-agnostic defaults
    meta.set_defaults()

    # Setup range of spectral apertures
    meta.setup_aperture_radii()

    # create directories to store data
    # run_s3 used to make sure we're always looking at the right run for
    # each aperture/annulus pair
    # Cache the clean base dir since meta.outputdir_raw gets overwritten
    # below each time meta.outputdir is set to a per-pair directory
    base_outputdir_raw = meta.outputdir_raw
    meta.run_s3 = None
    for spec_hw_val in meta.spec_hw_range:
        for bg_hw_val in meta.bg_hw_range:
            meta.eventlabel = eventlabel
            # Directory structure should not use expanded HW values
            spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
                meta.expand, spec_hw_val, bg_hw_val)
            meta.run_s3 = util.makedirectory(
                meta, 'S3', meta.run_s3, ap=spec_hw_val, bg=bg_hw_val,
                outputdir_raw=base_outputdir_raw)

    # begin process
    for spec_hw_val in meta.spec_hw_range:
        for bg_hw_val in meta.bg_hw_range:

            t0 = time_pkg.time()

            meta.spec_hw = spec_hw_val
            meta.bg_hw = bg_hw_val
            # Directory structure should not use expanded HW values
            spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
                meta.expand, spec_hw_val, bg_hw_val)
            meta.outputdir = util.pathdirectory(
                meta, 'S3', meta.run_s3, ap=spec_hw_val, bg=bg_hw_val,
                outputdir_raw=base_outputdir_raw)

            event_ap_bg = (meta.eventlabel+"_ap"+str(spec_hw_val) +
                           '_bg' + str(bg_hw_val))

            # Open new log file
            meta.s3_logname = meta.outputdir + 'S3_' + event_ap_bg + ".log"
            if s2_meta is not None:
                log = logedit.Logedit(meta.s3_logname, read=s2_meta.s2_logname)
            else:
                log = logedit.Logedit(meta.s3_logname)
            log.writelog("\nStarting Stage 3 Reduction\n")
            log.writelog(f"Eureka! Version: {meta.version}", mute=True)
            log.writelog(f"Input directory: {meta.inputdir}")
            log.writelog(f'  Found {meta.num_data_files} data file(s) ending '
                         f'in {meta.suffix}.fits', mute=(not meta.verbose))
            log.writelog(f"Output directory: {meta.outputdir}")
            log.writelog(f"Using ap={spec_hw_val}, " +
                         f"bg={bg_hw_val}, " +
                         f"expand={meta.expand}")

            log.writelog(f"CRDS Context pmap: {meta.pmap}", mute=True)

            # Load instrument module
            if meta.inst == 'miri':
                from . import miri as inst
            elif meta.inst == 'nircam':
                from . import nircam as inst
            elif meta.inst == 'nirspec':
                from . import nirspec as inst
            elif meta.inst == 'niriss':
                from . import niriss as inst
            elif meta.inst == 'wfc3':
                from . import wfc3 as inst
                meta.bg_dir = 'CxC'
                meta, log = inst.preparation_step(meta, log)
            else:
                raise ValueError('Unknown instrument {}'.format(meta.inst))

            # Copy ecf
            log.writelog('Copying S3 control file', mute=(not meta.verbose))
            meta.copy_ecf()

            # Loop over each segment
            # Only reduce the last segment/file if testing_S3 is set to
            # True in ecf
            if meta.testing_S3:
                istart = meta.num_data_files - 1
            else:
                istart = 0

            # Group files into batches
            if (meta.nfiles == 1 and meta.num_data_files > 1 and
                    meta.indep_batches):
                log.writelog('WARNING: You have selected non-ideal settings '
                             'with indep_batches = True and nfiles = 1.'
                             'If your computer has enough RAM to '
                             'load many/all of your Stage 2 files, it is '
                             'strongly recommended to increase nfiles.')
            system_RAM = psutil.virtual_memory().total
            filesize = os.path.getsize(meta.segment_list[istart])*meta.expand
            maxfiles = max([1, int(system_RAM*meta.max_memory/filesize)])
            meta.files_per_batch = min([maxfiles, meta.nfiles])
            meta.nbatch = int(np.ceil((meta.num_data_files-istart) /
                                      meta.files_per_batch))

            datasets = []

            reference_trace_y = None
            reference_trace_x = None
            if not meta.photometry and meta.trace_y_file is not None:
                if meta.curvature != 'correct':
                    raise ValueError(
                        'trace_y_file requires curvature="correct".')
                if meta.inst == 'niriss':
                    raise ValueError(
                        'trace_y_file is not supported for NIRISS, which '
                        'uses a separate trace for each spectral order.')
                with xrio.readXR(meta.trace_y_file,
                                 verbose=False) as trace_data:
                    reference_trace_y = np.asarray(trace_data.trace_y.values,
                                                   dtype=int)
                    reference_trace_x = np.asarray(trace_data.x.values)
                log.writelog(f'Using trace_y from {meta.trace_y_file}',
                             mute=(not meta.verbose))

            saved_refrence_tilt_frame = None
            saved_ref_median_frame = None
            saved_photometric_profile = None
            saved_wfc3_median_profiles = {}

            for m in range(meta.nbatch):
                # Reset saved median frame if meta.indep_batches
                if meta.indep_batches:
                    saved_ref_median_frame = None
                    saved_refrence_tilt_frame = None
                    saved_photometric_profile = None
                    saved_wfc3_median_profiles = {}

                first_file = istart + m*meta.files_per_batch
                last_file = min([meta.num_data_files,
                                 first_file + meta.files_per_batch])
                nfiles = last_file-first_file

                # Report progress
                if meta.files_per_batch > 1:
                    message = (f'Starting batch {m + 1} of {meta.nbatch} '
                               f'with {nfiles} files')
                else:
                    message = f'Starting file {m + 1} of {meta.num_data_files}'
                if meta.verbose:
                    log.writelog(message)
                else:
                    log.writelog(message, end='\r')

                # Read in data frame and header
                batch = []
                for i in range(first_file, last_file):
                    # Keep track if this is the first file - otherwise
                    # MIRI will keep swapping x and y windows
                    meta.firstFile = m == 0 and i == first_file
                    meta.firstInBatch = i == first_file
                    if i == last_file-1:
                        end = '\n'
                    else:
                        end = '\r'
                    # Initialize a new data object
                    data = xrio.makeDataset()
                    log.writelog(f'  Reading file {i+1}...',
                                 mute=(not meta.verbose), end=end)
                    data, meta, log = inst.read(meta.segment_list[i], data,
                                                meta, log)
                    batch.append(data)

                # Combine individual datasets
                if meta.files_per_batch > 1:
                    log.writelog('  Concatenating files...',
                                 mute=(not meta.verbose))
                    data = xrio.concat(batch)
                    data.attrs['intstart'] = batch[0].attrs['intstart']
                    data.attrs['intend'] = batch[-1].attrs['intend']

                # Get number of integrations and frame dimensions
                meta.n_int = len(data.time)
                meta.nx = len(data.x)
                meta.ny = len(data.y)

                if meta.testing_S3:
                    # Only process the last 5 integrations when testing
                    meta.int_start = np.max((0, meta.n_int-5))
                else:
                    meta.int_start = 0
                if meta.nplots is None:
                    meta.nplots = meta.n_int
                    meta.int_end = meta.n_int
                elif meta.int_start+meta.nplots > meta.n_int:
                    # Too many figures requested, so reduce it
                    meta.int_end = meta.n_int
                else:
                    meta.int_end = meta.int_start+meta.nplots

                # Check if arrays have NaNs/infs
                log.writelog('  Masking NaNs/infs in data arrays...',
                             mute=(not meta.verbose))
                data.mask.values = util.check_nans(data.flux.values,
                                                   data.mask.values,
                                                   log, name='FLUX',
                                                   mute=(not meta.verbose))
                data.mask.values = util.check_nans(data.err.values,
                                                   data.mask.values,
                                                   log, name='ERR',
                                                   mute=(not meta.verbose))
                data.mask.values = util.check_nans(data.v0.values,
                                                   data.mask.values,
                                                   log, name='V0',
                                                   mute=(not meta.verbose))

                # Start masking pixels based on DQ flags
                # https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html#data-quality-flags
                # Odd numbers in DQ array are bad pixels. Do not use.
                if meta.dqmask:
                    data.mask.values[data.dq.values % 2 == 1] = True

                # Perform BG subtraction along dispersion direction
                # for untrimmed NIRCam spectroscopic data
                if meta.bg_row_by_row:
                    meta.bg_dir = 'RxR'
                    data = bg.BGsubtraction(data, meta, log,
                                            m, meta.isplots_S3)
                # Specify direction = CxC to perform standard BG subtraction
                # later on in Stage 3. This needs to be set independent of
                # having performed RxR BG subtraction.
                meta.bg_dir = 'CxC'

                # Trim data to subarray region of interest
                # Dataset object no longer contains untrimmed data
                data, meta = util.trim(data, meta)

                if (reference_trace_x is not None and
                        not np.array_equal(data.x.values, reference_trace_x)):
                    raise ValueError(
                        'trace_y_file x coordinates do not match the '
                        'current Stage 3 spectral columns.')

                # Manually mask regions [colstart, colend, rowstart, rowend]
                if meta.manmask is not None:
                    data = util.manmask(data, meta, log)

                if not meta.photometry:
                    # Locate source postion for the first integration of
                    # the first batch
                    if meta.indep_batches or meta.src_ypos is None:
                        data, meta, log = \
                            source_pos.source_pos_wrapper(data, meta, log, m)

                    # Compute 1D wavelength solution
                    if 'wave_2d' in data:
                        data['wave_1d'] = (['x'],
                                           data.wave_2d[meta.src_ypos].values)
                        data['wave_1d'].attrs['wave_units'] = \
                            data.wave_2d.attrs['wave_units']
                        # Check for bad wavelengths
                        # (beyond wavelength solution)
                        util.check_nans(data.wave_1d.values,
                                        np.zeros(meta.subnx),
                                        log, name='wavelength')
                    else:
                        # Get wavelength solution
                        data = inst.get_wave(data, meta, log)

                    if meta.calibrated_spectra:
                        # Instrument-specific steps for generating
                        # calibrated stellar spectra
                        data = inst.calibrated_spectra(data, meta, log)
                    else:
                        # Convert flux units to electrons
                        # (eg. MJy/sr -> DN -> Electrons)
                        data, meta = b2f.convert_to_e(data, meta, log)

                    # Perform outlier rejection of
                    # full frame along time axis
                    if meta.ff_outlier:
                        data = inst.flag_ff(data, meta, log)

                    if saved_ref_median_frame is None:
                        # Compute clean median frame
                        data = inst.clean_median_flux(data, meta, log, m)
                        # Save the original median frame
                        saved_ref_median_frame = deepcopy(data.medflux)
                    else:
                        # Load the original median frame
                        data['medflux'] = deepcopy(saved_ref_median_frame)

                    # correct spectral curvature
                    if meta.curvature == 'correct':
                        if meta.inst == 'niriss':
                            data, meta = inst.straighten_trace(data, meta,
                                                               log, m)
                        else:
                            trace_for_batch = reference_trace_y
                            if (meta.indep_batches and
                                    meta.trace_y_file is None):
                                trace_for_batch = None
                            data, meta = inst.straighten_trace(
                                data, meta, log, m,
                                trace_y=trace_for_batch)
                            if reference_trace_y is None:
                                reference_trace_y = \
                                    data.trace_y.values.copy()
                            elif (meta.indep_batches and
                                  meta.trace_y_file is None):
                                # Each independent batch is processed with
                                # its own trace, but the combined product
                                # records the first batch's trace.
                                data['trace_y'] = (['x'], reference_trace_y)
                    elif meta.inst == 'nirspec' and meta.filter != 'PRISM':
                        log.writelog('WARNING: NIRSpec GRISM spectra is '
                                     'significantly curved and will very '
                                     'likely benefit from setting '
                                     'meta.curvature to "correct".')
                    elif meta.inst == 'nircam':
                        log.writelog('WARNING: NIRCam spectra is slightly '
                                     'curved and may benefit from setting '
                                     'meta.curvature to "correct".')

                    # Perform outlier rejection of bg pix along time axis
                    meta.bg_y2 = meta.src_ypos + meta.bg_hw + 1
                    # A negative index would wrap around to the other edge
                    meta.bg_y1 = np.maximum(meta.src_ypos - meta.bg_hw, 0)
                    if not meta.ff_outlier and not meta.skip_bg:
                        data = inst.flag_bg(data, meta, log)

                    # Do the background subtraction. Skip the CxC step if RxR
                    # was already run, but keep the ECF settings so that
                    # RxR is repeated for the remaining batches.
                    bg_deg = meta.bg_deg
                    if meta.bg_row_by_row:
                        meta.bg_deg = None
                    data = bg.BGsubtraction(data, meta, log,
                                            m, meta.isplots_S3)
                    meta.bg_deg = bg_deg

                    # Calulate and correct for 2D drift
                    if hasattr(inst, 'correct_drift2D'):
                        data, meta, log = inst.correct_drift2D(data, meta, log,
                                                               m)
                    elif meta.record_ypos:
                        # Record y position and width for all integrations
                        data, meta, log = \
                            source_pos.source_pos_wrapper(data, meta, log,
                                                          m, integ=None)
                        if meta.isplots_S3 >= 1:
                            # make y position and width plots
                            plots_s3.driftypos(data, meta, m)
                            plots_s3.driftywidth(data, meta, m)

                    # Select only aperture region
                    aperture_kwargs = {}
                    if meta.inst == 'wfc3' and meta.fittype == 'meddata':
                        aperture_kwargs['profile_cache'] = \
                            saved_wfc3_median_profiles
                    apdata, aperr, apmask, apbg, apv0, apmedflux = \
                        inst.cut_aperture(data, meta, log, **aperture_kwargs)

                    # Extract standard spectrum and its variance
                    log.writelog('  Computing standard spectrum...',
                                 mute=(not meta.verbose))
                    data = inst.standard_spectrum(data, meta, apdata, apmask,
                                                  aperr)

                    # Perform optimal extraction
                    data, meta, log = optspex.optimize_wrapper(data, meta, log,
                                                               apdata, apmask,
                                                               apbg, apv0,
                                                               apmedflux, m=m)

                    # Plot results
                    if meta.isplots_S3 >= 3:
                        log.writelog('  Creating figures for optimal spectral '
                                     'extraction', mute=(not meta.verbose))
                        iterfn = range(meta.int_start, meta.int_end)
                        if meta.verbose:
                            iterfn = tqdm(iterfn)
                        for n in iterfn:
                            # make optimal spectrum plot
                            plots_s3.optimal_spectrum(data, meta, n, m)
                        if meta.inst != 'wfc3':
                            inst.residualBackground(data, meta, m)

                else:  # Do Photometry reduction
                    meta.photap = meta.spec_hw
                    if meta.aperture_shape == 'circle':
                        # Need to update photap_b for this particular
                        # aperture size (since photap_b=photap for circles)
                        meta.photap_b = meta.photap
                    meta.skyin, meta.skyout = np.array(meta.bg_hw.split('_')
                                                       ).astype(float)
                    if meta.skyin == int(meta.skyin):
                        meta.skyin = int(meta.skyin)
                    if meta.skyout == int(meta.skyout):
                        meta.skyout = int(meta.skyout)

                    if meta.calibrated_spectra:
                        # Instrument-specific steps for generating
                        # calibrated stellar spectra
                        data = inst.calibrated_spectra(data, meta, log)
                    else:
                        # Convert flux units to electrons
                        # (eg. MJy/sr -> DN -> Electrons)
                        data, meta = b2f.convert_to_e(data, meta, log)

                    # Do outlier rejection along time axis for
                    # each individual pixel
                    if meta.ff_outlier:
                        data = inst.flag_ff(data, meta, log)

                    # Setting up arrays for photometry reduction
                    data = util.phot_arrays(data)

                    # Compute the median frame
                    if saved_ref_median_frame is None:
                        data = inst.clean_median_flux(data, meta, log, m)
                        saved_ref_median_frame = deepcopy(data.medflux)
                    else:
                        # Load the original median frame
                        data['medflux'] = deepcopy(saved_ref_median_frame)

                    # Determine coarse centroid position. We do this twice:
                    # first a coarse estimation, then a more precise one.
                    if (isinstance(meta.ctr_guess, str)
                            and meta.ctr_guess == 'fits'):
                        log.writelog('  Using approximate centroid position '
                                     'from FITS header for initial centroid '
                                     'estimate', mute=(not meta.verbose))
                        with CubeModel(meta.segment_list[0]) as model:
                            guess = [model.meta.wcsinfo.crpix1,
                                     model.meta.wcsinfo.crpix2]
                        trim = np.array([meta.xwindow[0], meta.ywindow[0]])
                        position_pri = guess - trim
                        data.centroid_x.values[:] = position_pri[0]
                        data.centroid_y.values[:] = position_pri[1]
                    elif isinstance(meta.ctr_guess, list):
                        log.writelog('  Using ctr_guess for initial centroid '
                                     'estimate', mute=(not meta.verbose))
                        # Use the provided initial guess
                        guess = np.array(meta.ctr_guess)
                        trim = np.array([meta.xwindow[0], meta.ywindow[0]])
                        position_pri = guess - trim
                        data.centroid_x.values[:] = position_pri[0]
                        data.centroid_y.values[:] = position_pri[1]
                    elif meta.centroid_method == 'mgmc':
                        log.writelog('  Doing first round of mgmc centroiding'
                                     '...', mute=(not meta.verbose))
                        # Do mgmc fit to the whole median frame
                        data = centerdriver.centerdriver('mgmc_pri', data,
                                                         meta)
                    elif meta.centroid_method == 'fgc':
                        # Use the center of the frame as an initial guess
                        centroid_guess = [data.flux.shape[2]//2,
                                          data.flux.shape[1]//2]
                        data.centroid_x.values[:] = centroid_guess[0]
                        data.centroid_y.values[:] = centroid_guess[1]
                        log.writelog('  Doing first round of fgc centroiding'
                                     '...', mute=(not meta.verbose))
                        for i in range(len(data.time)):
                            # Do fgc fit to each whole frame
                            data = centerdriver.centerdriver('fgc_pri', data,
                                                             meta, i)

                    if meta.oneoverf_corr is not None:
                        message = '  Correcting for 1/f noise'
                        log.writelog(message+'...', mute=True)
                        for i in tqdm(range(len(data.time)),
                                      desc=message):
                            if meta.isplots_S3 >= 3:
                                # save original flux for showing impact of
                                # 1/f correction
                                flux_w_oneoverf = np.copy(data.flux.values[i])
                            # Correct for 1/f noise
                            data = inst.do_oneoverf_corr(
                                data, meta, i,
                                np.median(data.centroid_x.values), log)
                            if meta.isplots_S3 >= 3 and i < meta.nplots:
                                plots_s3.phot_2d_frame_oneoverf(
                                    data, meta, m, i, flux_w_oneoverf)

                    # Interpolate masked pixels before we perform
                    # aperture photometry
                    if meta.interp_method is not None:
                        data = util.interp_masked(data, meta, log)

                    # Use the estimated centroid and cut out ctr_cutout_size
                    # pixels around it. Then do another round of centroiding
                    log.writelog('  Doing second round of '
                                 f'{meta.centroid_method} centroiding...',
                                 mute=(not meta.verbose))
                    for i in range(len(data.time)):
                        data = centerdriver.centerdriver(
                            meta.centroid_method+'_sec', data, meta, i=i, m=m)

                        # Plot 2D frame, the centroid and the centroid position
                        if meta.isplots_S3 >= 3 and i < meta.nplots:
                            plots_s3.phot_2d_frame(data, meta, m, i)

                    # Do outlier rejection along time axis for
                    # only background pixels
                    if not meta.ff_outlier:
                        # This requires centroid positions, so must be done
                        # later than inst.flag_ff
                        data = inst.flag_bg_phot(data, meta, log)

                    # Calculate flux in aperture and subtract background flux
                    log.writelog('  Doing photometric extraction...',
                                 mute=(not meta.verbose))
                    for i in range(len(data.time)):
                        if meta.phot_method == 'optimal':
                            data, saved_photometric_profile = apphot.optphot(
                                data, meta, i, saved_photometric_profile)
                        elif meta.phot_method == 'poet':
                            data = apphot.apphot(data, meta, i)
                        elif meta.phot_method == 'photutils':
                            data = apphot.photutils_apphot(data, meta, i)
                        else:
                            raise ValueError('Unknown phot_method '
                                             f'"{meta.phot_method}"')

                # plot tilt events
                if meta.isplots_S3 >= 5 and meta.inst == 'nircam' and \
                   meta.photometry:
                    position = [np.median(data.centroid_x.values),
                                np.median(data.centroid_y.values)]
                    refrence_tilt_frame = \
                        plots_s3.tilt_events(meta, data, log, m, position,
                                             saved_refrence_tilt_frame)

                    if saved_refrence_tilt_frame is not None:
                        saved_refrence_tilt_frame = refrence_tilt_frame

                if meta.save_fluxdata:
                    # Save Meta information to attributes of Xarray
                    util.add_meta_to_xarray(meta, data)

                    # Save flux data from current segment
                    filename_xr = (meta.outputdir+'S3_'+event_ap_bg +
                                   "_FluxData_seg"+str(m).zfill(4)+".h5")
                    success = xrio.writeXR(filename_xr, data, verbose=False,
                                           append=False)
                    if success == 0:
                        del (data.attrs['filename'])
                        del (data.attrs['mhdr'])
                        del (data.attrs['shdr'])
                        success = xrio.writeXR(filename_xr, data,
                                               verbose=meta.verbose,
                                               append=False)
                    else:
                        print(f"Finished writing to {filename_xr}")
                else:
                    del (data.attrs['filename'])
                    del (data.attrs['mhdr'])
                    del (data.attrs['shdr'])

                # Remove large 3D arrays from Dataset
                del (data['err'], data['dq'], data['v0'], data['mask'],
                     data.attrs['intstart'], data.attrs['intend'])
                if not meta.photometry:
                    del (data['flux'], data['bg'])
                    if meta.inst != 'niriss':
                        del (data['wave_2d'])
                elif meta.inst == 'wfc3':
                    del (data['flatmask'], data['variance'])

                # Append results for future concatenation
                datasets.append(data)

            # Concatenate results along time axis (default)
            spec = xrio.concat(datasets)

            # Update n_int after merging batches
            meta.n_int = len(spec.time)

            # Plot light curve and centroids over time
            if meta.photometry:
                if meta.isplots_S3 >= 1:
                    plots_s3.phot_lc(spec, meta)
                    plots_s3.phot_centroid(spec, meta)
                if meta.isplots_S3 >= 3:
                    plots_s3.phot_bg(spec, meta)
                if meta.isplots_S3 >= 5:
                    plots_s3.phot_npix(spec, meta)
                    plots_s3.phot_2d_frame_diff(spec, meta)
                apphot.apphot_status(spec)
                del (spec['flux'])

            # Plot fitted 2D drift
            # Note: This needs to happen before calling conclusion_step()
            if meta.isplots_S3 >= 1 and meta.inst == 'wfc3':
                plots_s3.drift_2D(spec, meta)

            if meta.inst == 'wfc3':
                # WFC3 needs a conclusion step to convert lists into
                # arrays before saving
                spec, meta, log = inst.conclusion_step(spec, meta, log)

            # make citations for current stage
            util.make_citations(meta, 3)

            # Compute MAED value
            scandir = getattr(spec, 'scandir', None)
            if not meta.photometry:
                if meta.orders is None:
                    meta.maed_s3 = [util.get_maed(meta, log,
                                    spec.wave_1d.values,
                                    spec.optspec.values,
                                    spec.optmask.values,
                                    scandir=scandir)]
                else:
                    meta.maed_s3 = []
                    for j, order in enumerate(meta.orders):
                        meta.maed_s3.append(
                            util.get_maed(
                                meta, log,
                                spec.wave_1d.sel(order=order).values,
                                spec.optspec.sel(order=order).values,
                                spec.optmask.sel(order=order).values,
                                np.nanmin(spec.wave_1d.sel(order=order)),
                                np.nanmax(spec.wave_1d.sel(order=order)),
                                scandir=scandir))
            else:
                normspec = util.normalize_spectrum(
                    meta, spec.aplev.values,
                    scandir=scandir)
                meta.maed_s3 = [util.get_maed_1d(normspec)]
            for i, maed in enumerate(meta.maed_s3):
                try:
                    log.writelog(f"Stage 3 MAED = {maed:.0f} ppm")
                except:
                    log.writelog("Could not compute Stage 3 MAED")
                    meta.maed_s3[i] = 0

            # Save Dataset object containing time-series of 1D spectra
            if meta.save_output:
                meta.filename_S3_SpecData = (meta.outputdir+'S3_'+event_ap_bg +
                                             "_SpecData.h5")

                # Save Meta information to attributes of Xarray
                util.add_meta_to_xarray(meta, spec)

                success = xrio.writeXR(meta.filename_S3_SpecData, spec,
                                       verbose=True)

                if not success:
                    raise OSError('Failed to write S3_SpecData.')

            if meta.isplots_S3 >= 1 and not meta.photometry:
                log.writelog('Generating figures')
                # 2D light curve without drift correction
                inst.lc_nodriftcorr(spec, meta)

            # Calculate total time
            total = (time_pkg.time() - t0) / 60.
            log.writelog('\nTotal time (min): ' + str(np.round(total, 2)))

            log.closelog()

    return spec, meta
