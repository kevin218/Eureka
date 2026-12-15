#! /usr/bin/env python

# Generic Stage 4 light curve generation pipeline

# Proposed Steps
# -------- -----
# 1.  Read in Stage 3 data products
# 2.  Replace NaNs with zero
# 3.  Determine wavelength bins
# 4.  Increase resolution of spectra (optional)
# 5.  Smooth spectra (optional)
# 6.  Applying 1D drift correction
# 7.  Generate light curves
# 8.  Save Stage 4 data products
# 9.  Produce plots

import os
import time as time_pkg
from copy import deepcopy

import astraeus.xarrayIO as xrio
import numpy as np
import scipy.interpolate as spi
from astropy.convolution import Box1DKernel
from tqdm import tqdm

from ..lib import clipping, logedit, util
from ..lib import manageevent as me
from ..version import version
from . import drift, generate_LD, plots_s4, wfc3
from .outliers import get_outliers
from .s4_meta import S4MetaClass


def genlc(eventlabel, ecf_path=None, s3_meta=None, input_meta=None):
    '''Compute photometric flux over specified range of wavelengths.

    Parameters
    ----------
    eventlabel : str
        The unique identifier for these data.
    ecf_path : str; optional
        The absolute or relative path to where ecfs are stored.
        Defaults to None which resolves to './'.
    s3_meta : eureka.lib.readECF.MetaClass
        The metadata object from Eureka!'s S3 step (if running S3 and S4
        sequentially). Defaults to None.
    input_meta : eureka.lib.readECF.MetaClass; optional
        An optional input metadata object, so you can manually edit the meta
        object without having to edit the ECF file.

    Returns
    -------
    spec : Astreaus object
        Data object of wavelength-like arrays.
    lc : Astreaus object
        Data object of time-like arrays (light curve).
    meta : eureka.lib.readECF.MetaClass
        The metadata object with attributes added by S4.
    '''
    s3_meta = deepcopy(s3_meta)
    input_meta = deepcopy(input_meta)

    # Load Stage 4 meta information
    if input_meta is None:
        # Load Eureka! control file and store values in Event object
        ecffile = 'S4_' + eventlabel + '.ecf'
        meta = S4MetaClass(ecf_path, ecffile)
    else:
        meta = S4MetaClass(**input_meta.__dict__)

    meta.version = version
    meta.eventlabel = eventlabel
    meta.datetime = time_pkg.strftime('%Y-%m-%d')

    # Load Stage 3 meta information
    if s3_meta is None:
        # Not running sequentially, or not passing meta
        # between function calls. Read from SpecData file instead.
        s3_meta, meta.inputdir, meta.inputdir_raw = \
            me.findevent(meta, 'S3', allowFail=False)
    else:
        # Running these stages sequentially, so can safely assume
        # the path hasn't changed
        meta.inputdir = s3_meta.outputdir
        meta.inputdir_raw = meta.inputdir[len(meta.topdir):]

    meta = S4MetaClass(**me.mergeevents(meta, s3_meta).__dict__)
    meta.set_defaults()
    meta = me.filter_allapers_inputdir(meta)

    # Create directories for Stage 4 outputs
    # Cache the clean base dir since meta.outputdir_raw gets overwritten
    # below each time meta.outputdir is set to a per-pair directory
    base_outputdir_raw = meta.outputdir_raw
    meta.run_s4 = None
    for spec_hw_val, bg_hw_val in me.get_allapers_pairs(meta):
        # Directory structure should not use expanded HW values
        spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
            meta.expand, spec_hw_val, bg_hw_val)
        meta.run_s4 = util.makedirectory(
            meta, 'S4', meta.run_s4, ap=spec_hw_val, bg=bg_hw_val,
            outputdir_raw=base_outputdir_raw)

    allapers_pairs = me.get_allapers_pairs(meta)
    for spec_hw_val in meta.spec_hw_range:
        for bg_hw_val in meta.bg_hw_range:
            if (spec_hw_val, bg_hw_val) not in allapers_pairs:
                continue

            t0 = time_pkg.time()

            # Load in the S3 metadata used for this particular aperture pair
            if (meta.data_format == 'eureka' and
                    (meta.spec_hw != spec_hw_val or meta.bg_hw != bg_hw_val)):
                meta.spec_hw = spec_hw_val
                meta.bg_hw = bg_hw_val
                meta = load_specific_s3_meta_info(meta)
            elif meta.data_format != 'eureka':
                meta.spec_hw = spec_hw_val
                meta.bg_hw = bg_hw_val

            # Directory structure should not use expanded HW values
            spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
                meta.expand, spec_hw_val, bg_hw_val)

            # Get directory for Stage 4 processing outputs
            meta.outputdir = util.pathdirectory(
                meta, 'S4', meta.run_s4, ap=spec_hw_val, bg=bg_hw_val,
                outputdir_raw=base_outputdir_raw)

            # Copy existing S3 log file and resume log
            meta.s4_logname = meta.outputdir + 'S4_' + meta.eventlabel + ".log"
            log = logedit.Logedit(meta.s4_logname, read=meta.s3_logname)
            log.writelog("\nStarting Stage 4: Generate Light Curves\n")
            log.writelog(f"Eureka! Version: {meta.version}", mute=True)
            log.writelog(f"Input directory: {meta.inputdir}")
            log.writelog(f"Output directory: {meta.outputdir}")
            me.log_allapers_inputdir_glob(meta, log)

            # Copy ecf
            log.writelog('Copying S4 control file', mute=(not meta.verbose))
            meta.copy_ecf()

            # Saved metadata may contain a path from a different OS.
            specData_filename = os.path.basename(
                meta.filename_S3_SpecData.replace('\\', '/'))
            specData_savefile = os.path.join(meta.inputdir, specData_filename)
            log.writelog(f"Loading S3 save file:\n{specData_savefile}",
                         mute=(not meta.verbose))
            # Load before slicing so derived datasets cannot retain file locks.
            with xrio.readXR(specData_savefile) as spec:
                spec.load()

            # Assign a mask for custom datasets, masking any NaN values
            if hasattr(spec, 'optspec') and not hasattr(spec, 'optmask'):
                spec['optmask'] = (~np.isfinite(spec.optspec)).astype(int)

            # Select specific spectral order
            if meta.s4_order is not None:
                spec = spec.sel(order=meta.s4_order)

            # Reverse arrays if wavelength is in descending order
            if np.nanargmin(spec.wave_1d) > np.nanargmax(spec.wave_1d):
                spec = spec.sortby(spec.wave_1d, ascending=True)

            wave_1d = spec.wave_1d.values
            if meta.wave_min is None:
                meta.wave_min = np.nanmin(wave_1d)
                log.writelog(f'No value was provided for meta.wave_min, so '
                             f'defaulting to {meta.wave_min}.',
                             mute=(not meta.verbose))
            elif meta.wave_min < np.nanmin(wave_1d):
                log.writelog(f'WARNING: The selected meta.wave_min '
                             f'({meta.wave_min}) is smaller than the shortest '
                             f'wavelength ({np.nanmin(wave_1d)})!!')
                if meta.inst == 'miri':
                    axis = 'ywindow'
                else:
                    axis = 'xwindow'
                log.writelog('  If you want to use wavelengths shorter than '
                             f'{np.nanmin(wave_1d)}, you will need to decrease'
                             f' your {axis} lower limit in Stage 3.')
            if meta.wave_max is None:
                meta.wave_max = np.nanmax(wave_1d)
                log.writelog(f'No value was provided for meta.wave_max, so '
                             f'defaulting to {meta.wave_max}.',
                             mute=(not meta.verbose))
            elif meta.wave_max > np.nanmax(wave_1d):
                log.writelog(f'WARNING: The selected meta.wave_max '
                             f'({meta.wave_max}) is larger than the longest '
                             f'wavelength ({np.nanmax(wave_1d)})!!')
                if meta.inst == 'miri':
                    axis = 'ywindow'
                else:
                    axis = 'xwindow'
                log.writelog('  If you want to use wavelengths longer than '
                             f'{np.nanmax(wave_1d)}, you will need to increase'
                             f' your {axis} upper limit in Stage 3.')

            meta.n_int = len(spec.time)
            if meta.photometry:
                meta.subnx = 1
            else:
                meta.subnx = len(spec.x)

            # Set the max number of copies of a figure
            if meta.nplots is None:
                meta.nplots = meta.n_int
            elif meta.int_start+meta.nplots > meta.n_int:
                # Too many figures requested, so reduce it
                meta.nplots = meta.n_int

            meta = compute_wavelength_bins(meta, wave_1d, log)

            # Define light curve DataArray
            if meta.photometry:
                flux_units = spec.aplev.attrs['flux_units']
                time_units = spec.aplev.attrs['time_units']
            else:
                flux_units = spec.optspec.attrs['flux_units']
                time_units = spec.optspec.attrs['time_units']
            wave_units = spec.wave_1d.attrs['wave_units']

            lcdata = xrio.makeLCDA(np.zeros((meta.nspecchan, meta.n_int)),
                                   meta.wave, spec.time.values,
                                   flux_units, wave_units,
                                   time_units, name='data')
            lcerr = xrio.makeLCDA(np.zeros((meta.nspecchan, meta.n_int)),
                                  meta.wave, spec.time.values,
                                  flux_units, wave_units,
                                  time_units, name='err')
            lcmask = xrio.makeLCDA(np.zeros((meta.nspecchan, meta.n_int),
                                            dtype=bool),
                                   meta.wave, spec.time.values, 'None',
                                   wave_units, time_units, name='mask')
            lc = xrio.makeDataset({'data': lcdata, 'err': lcerr,
                                   'mask': lcmask})
            lc.attrs['data_format'] = meta.data_format
            if 'skylev' in list(spec.keys()):
                # if bg level/error was saved in S3, make bg lightcurves
                lc['skylev'] = (['wavelength', 'time'],
                                np.zeros([meta.nspecchan, meta.n_int]))
                lc['skylev'].attrs['wave_units'] = lc.data.wave_units
                lc['skylev'].attrs['time_units'] = time_units
                lc['skylev'].attrs['flux_units'] = flux_units

                lc['skyerr'] = (['wavelength', 'time'],
                                np.zeros([meta.nspecchan, meta.n_int]))
                lc['skyerr'].attrs['wave_units'] = lc.data.wave_units
                lc['skyerr'].attrs['time_units'] = time_units
                lc['skyerr'].attrs['flux_units'] = flux_units
            if hasattr(spec, 'scandir'):
                lc['scandir'] = spec.scandir
            if hasattr(spec, 'centroid_y'):
                lc['centroid_y'] = spec.centroid_y
            if hasattr(spec, 'centroid_sy'):
                lc['centroid_sy'] = spec.centroid_sy
            if hasattr(spec, 'centroid_x'):
                # centroid_x already measured in 2D in S3 - setup to add 1D fit
                lc['centroid_x'] = spec.centroid_x
            if hasattr(spec, 'centroid_sx'):
                # centroid_x already measured in 2D in S3 - setup to add 1D fit
                lc['centroid_sx'] = spec.centroid_sx
            elif meta.recordDrift or meta.correctDrift:
                # Setup the centroid_x array
                lc['centroid_x'] = (['time'], np.zeros(meta.n_int))
            lc['wave_low'] = (['wavelength'], meta.wave_low)
            lc['wave_hi'] = (['wavelength'], meta.wave_hi)
            lc['wave_mid'] = (lc.wave_hi + lc.wave_low)/2
            lc['wave_err'] = (lc.wave_hi - lc.wave_low)/2
            lc.wave_low.attrs['wave_units'] = spec.wave_1d.attrs['wave_units']
            lc.wave_hi.attrs['wave_units'] = spec.wave_1d.attrs['wave_units']
            lc.wave_mid.attrs['wave_units'] = spec.wave_1d.attrs['wave_units']
            lc.wave_err.attrs['wave_units'] = spec.wave_1d.attrs['wave_units']

            # Use spectroscopic MAED values to identify outliers
            if not meta.photometry and meta.maed_sigma is not None:
                outliers, pp = get_outliers(meta, spec)
                if np.any(outliers):
                    # Create unique list of outliers
                    log.writelog(f'Identified {np.size(outliers)} outlier' +
                                 ' columns.', mute=(not meta.verbose))
                    meta.mask_columns = np.union1d(meta.mask_columns,
                                                   outliers).astype(int)
                else:
                    log.writelog('No identified outlier columns.',
                                 mute=(not meta.verbose))
                if meta.isplots_S4 >= 1:
                    plots_s4.maed_outliers(meta, pp)

            # Manually mask pixel columns by index number
            for w in meta.mask_columns:
                log.writelog(f"  Masking detector pixel column {w}.",
                             mute=(not meta.verbose))
                matches = np.nonzero(spec.optmask.x.values == w)[0]
                if matches.size == 0:
                    log.writelog(
                        f"  Warning: Pixel column {w} not found in optmask.x.")
                    continue
                spec.optmask[:, matches[0]] = True

            # Do 1D sigma clipping (along time axis) on unbinned spectra
            if meta.clip_unbinned:
                log.writelog('Sigma clipping unbinned optimal spectra along '
                             'time axis...')
                outliers = 0
                for w in range(meta.subnx):
                    spec.optspec[:, w], spec.optmask[:, w], nout = \
                        clipping.clip_outliers(spec.optspec[:, w].values, log,
                                               spec.wave_1d[w].values,
                                               spec.wave_1d.wave_units,
                                               mask=spec.optmask[:, w].values,
                                               sigma=meta.sigma,
                                               box_width=meta.box_width,
                                               maxiters=meta.maxiters,
                                               boundary=meta.boundary,
                                               fill_value=meta.fill_value,
                                               verbose=meta.verbose)
                    outliers += nout
                # Print summary if not verbose
                log.writelog(f'Identified a total of {outliers} outliers in '
                             f'time series, or an average of '
                             f'{outliers/meta.subnx:.3f} outliers per '
                             f'wavelength',
                             mute=meta.verbose)

            # Record and correct for 1D drift/jitter
            if meta.recordDrift or meta.correctDrift:
                # Calculate drift over all frames and non-destructive reads
                # This can take a long time, so always print this message
                log.writelog('Computing drift/jitter')
                # Compute drift/jitter
                drift_results = drift.spec1D(spec.optspec.values, meta, log,
                                             mask=spec.optmask.values)
                drift1d, driftwidth, driftmask = drift_results
                # Replace masked points with moving mean
                drift1d = clipping.replace_moving_mean(
                    drift1d, driftmask, Box1DKernel(meta.box_width))
                driftwidth = clipping.replace_moving_mean(
                    driftwidth, driftmask, Box1DKernel(meta.box_width))
                # Add in case centroid_x already measured in 2D in S3
                lc['centroid_x'] = lc.centroid_x+drift1d
                lc['centroid_sx'] = (['time'], driftwidth)
                lc['driftmask'] = (['time'], driftmask)

                if hasattr(spec, 'centroid_x'):
                    # Add if centroid_x already measured in 2D in S3
                    spec['centroid_x'] = spec.centroid_x+drift1d
                else:
                    spec['centroid_x'] = (['time'], drift1d)
                    spec.centroid_x.attrs['units'] = 'pixels'
                spec['centroid_sx'] = (['time'], driftwidth)
                spec['driftmask'] = (['time'], driftmask)

                if meta.correctDrift:
                    log.writelog('Applying drift/jitter correction')

                    # Correct for drift/jitter
                    iterfn = range(meta.n_int)
                    if meta.verbose:
                        iterfn = tqdm(iterfn)
                    for n in iterfn:
                        # Need to zero-out the weights of masked data
                        weights = (~spec.optmask[n].values).astype(int)
                        spline = spi.UnivariateSpline(np.arange(meta.subnx),
                                                      spec.optspec[n].values,
                                                      k=3, s=0, w=weights)
                        spline2 = spi.UnivariateSpline(np.arange(meta.subnx),
                                                       spec.opterr[n].values,
                                                       k=3, s=0, w=weights)
                        optmask = spec.optmask[n].values.astype(float)
                        spline3 = spi.UnivariateSpline(np.arange(meta.subnx),
                                                       optmask, k=3, s=0,
                                                       w=weights)
                        spec.optspec[n] = spline(np.arange(meta.subnx) +
                                                 lc.centroid_x[n].values)
                        spec.opterr[n] = spline2(np.arange(meta.subnx) +
                                                 lc.centroid_x[n].values)
                        # Also shift mask if moving by >= 0.5 pixels
                        optmask = spline3(np.arange(meta.subnx) +
                                          lc.centroid_x[n].values)
                        spec.optmask[n] = optmask >= 0.5
                # Plot Drift
                if meta.isplots_S4 >= 1:
                    plots_s4.driftxpos(meta, lc)
                    plots_s4.driftxwidth(meta, lc)

            if meta.inst == 'wfc3' and meta.sum_reads:
                # Sum each read from a scan together
                spec, lc, meta = wfc3.sum_reads(spec, lc, meta)

            if not meta.photometry:
                # Compute MAED value
                meta.maed_s4 = util.get_maed(meta, log, spec.wave_1d.values,
                                             spec.optspec.values,
                                             spec.optmask.values,
                                             meta.wave_min, meta.wave_max,
                                             scandir=getattr(spec, 'scandir',
                                                             None))
            else:
                # Compute MAED value for Photometry
                normspec = util.normalize_spectrum(
                    meta, spec.aplev.values,
                    scandir=getattr(spec, 'scandir', None))
                meta.maed_s4 = util.get_maed_1d(normspec)
            log.writelog(f"Stage 4 MAED = {np.round(meta.maed_s4, 2):.2f} ppm")
            if not meta.photometry:
                if meta.isplots_S4 >= 1:
                    plots_s4.lc_driftcorr(meta, wave_1d, spec.optspec,
                                          optmask=spec.optmask,
                                          scandir=getattr(spec, 'scandir',
                                                          None))

            log.writelog("Generating light curves")

            # Loop over spectroscopic channels
            meta.maed_s4_binned = []
            meta.maed_s4_binned_bg = []
            for i in range(meta.nspecchan):
                if not meta.photometry:
                    log.writelog(f"  Bandpass {i} = "
                                 f"{lc.wave_low.values[i]:.3f} - "
                                 f"{lc.wave_hi.values[i]:.3f}")
                    # Compute valid indices within wavelength range
                    index = np.nonzero(
                        (spec.wave_1d.values >= lc.wave_low.values[i]) &
                        (spec.wave_1d.values < lc.wave_hi.values[i]))[0]
                    if index.size > 0:
                        log.writelog(f"    indices {index[0]} - {index[-1]}, "
                                     f"{len(index)} in total",
                                     mute=(not meta.verbose))
                    else:
                        log.writelog(
                            "    No indices found in this wavelength range.")
                    lc_data, lc_err, lc_mask = compute_spectral_lightcurve(
                        spec.optspec.values, spec.opterr.values,
                        spec.optmask.values, index, return_mask=True)
                    lc['data'][i] = lc_data
                    lc['err'][i] = lc_err
                    lc['mask'][i] = lc_mask
                    if 'skylev' in list(spec.keys()):
                        lc_skylev, lc_skyerr = compute_spectral_background(
                            spec.skylev.values, spec.skyerr.values,
                            spec.optmask.values, index)
                        lc['skylev'][i] = lc_skylev
                        lc['skyerr'][i] = lc_skyerr

                else:
                    lc['data'][i] = spec.aplev.values
                    lc['err'][i] = spec.aperr.values

                    if 'skylev' in list(spec.keys()):
                        # if bg level/error was saved in S3, make bg lcs
                        lc['skylev'][i] = spec.skylev.values
                        lc['skyerr'][i] = spec.skyerr.values

                # Do 1D sigma clipping (along time axis) on binned spectra
                if meta.clip_binned:
                    lc['data'][i], lc['mask'][i], nout = \
                        clipping.clip_outliers(
                            lc.data[i].values, log,
                            lc.data.wavelength[i].values, lc.data.wave_units,
                            mask=lc.mask[i].values, sigma=meta.sigma,
                            box_width=meta.box_width, maxiters=meta.maxiters,
                            boundary=meta.boundary, fill_value=meta.fill_value,
                            verbose=False)
                    log.writelog(f'  Sigma clipped {nout} outliers in time'
                                 f' series', mute=(not meta.verbose))

                # Plot each spectroscopic light curve
                if meta.isplots_S4 >= 1:
                    plots_s4.binned_lightcurve(meta, log, lc, i)
                    if 'skylev' in list(spec.keys()):
                        plots_s4.binned_background(meta, log, lc, i)

            # If requested, also generate white-light light curve
            if meta.compute_white and not meta.photometry:
                log.writelog("Generating white-light light curve")

                # Compute valid indices within wavelength range
                index = np.nonzero((spec.wave_1d.values >= meta.wave_min) &
                                   (spec.wave_1d.values < meta.wave_max))[0]
                if index.size > 0:
                    central_wavelength = np.mean(spec.wave_1d[index].values)
                else:
                    raise ValueError(
                        "No wavelengths found in the specified range.")
                lc['flux_white'] = xrio.makeTimeLikeDA(np.zeros(meta.n_int),
                                                       lc.time,
                                                       lc.data.flux_units,
                                                       lc.time.time_units,
                                                       'flux_white')
                lc['err_white'] = xrio.makeTimeLikeDA(np.zeros(meta.n_int),
                                                      lc.time,
                                                      lc.data.flux_units,
                                                      lc.time.time_units,
                                                      'err_white')
                lc['mask_white'] = xrio.makeTimeLikeDA(np.zeros(meta.n_int,
                                                                dtype=bool),
                                                       lc.time, 'None',
                                                       lc.time.time_units,
                                                       'mask_white')
                lc.flux_white.attrs['wavelength'] = central_wavelength
                lc.flux_white.attrs['wave_units'] = lc.data.wave_units
                lc.err_white.attrs['wavelength'] = central_wavelength
                lc.err_white.attrs['wave_units'] = lc.data.wave_units
                lc.mask_white.attrs['wavelength'] = central_wavelength
                lc.mask_white.attrs['wave_units'] = lc.data.wave_units

                log.writelog(f"  White-light Bandpass = {meta.wave_min:.3f} - "
                             f"{meta.wave_max:.3f}")
                lc_data, lc_err, lc_mask = compute_spectral_lightcurve(
                    spec.optspec.values, spec.opterr.values,
                    spec.optmask.values, index, return_mask=True)
                lc.flux_white[:] = lc_data.data
                lc.err_white[:] = lc_err.data
                lc.mask_white[:] = lc_mask

                if 'skylev' in list(spec.keys()):
                    # if bg level/error was saved in S3, make bg lcs
                    lc['skylev_white'] = (['time'], np.zeros(meta.n_int))
                    lc['skylev_white'].attrs['wavelength'] = central_wavelength
                    lc['skylev_white'].attrs['wave_units'] = lc.data.wave_units
                    lc['skylev_white'].attrs['time_units'] = time_units
                    lc['skylev_white'].attrs['flux_units'] = flux_units

                    lc['skyerr_white'] = (['time'], np.zeros(meta.n_int))
                    lc['skyerr_white'].attrs['wavelength'] = central_wavelength
                    lc['skyerr_white'].attrs['wave_units'] = lc.data.wave_units
                    lc['skyerr_white'].attrs['time_units'] = time_units
                    lc['skyerr_white'].attrs['flux_units'] = flux_units

                    lc_skylev, lc_skyerr = compute_spectral_background(
                        spec.skylev.values, spec.skyerr.values,
                        spec.optmask.values, index)
                    lc['skylev_white'][:] = lc_skylev.data
                    lc['skyerr_white'][:] = lc_skyerr.data

                # Do 1D sigma clipping (along time axis) on binned spectra
                if meta.clip_binned:
                    lc.flux_white[:], lc.mask_white[:], nout = \
                        clipping.clip_outliers(
                            lc.flux_white, log, lc.flux_white.wavelength,
                            lc.data.wave_units, mask=lc.mask_white,
                            sigma=meta.sigma, box_width=meta.box_width,
                            maxiters=meta.maxiters, boundary=meta.boundary,
                            fill_value=meta.fill_value, verbose=False)
                    log.writelog(f'  Sigma clipped {nout} outliers in time '
                                 f' series')

                # Plot the white-light light curve
                if meta.isplots_S4 >= 1:
                    plots_s4.binned_lightcurve(meta, log, lc, 0, white=True)
                    if 'skylev' in list(spec.keys()):
                        plots_s4.binned_background(meta, log, lc,
                                                   0, white=True)

            # Generate ExoTiC limb-darkening coefficients
            if (meta.compute_ld == 'exotic-ld') or \
                    (meta.compute_ld is True):
                log.writelog("Computing ExoTiC limb-darkening coefficients...",
                             mute=(not meta.verbose))
                (ld_lin, ld_quad, ld_kipping2013, ld_sqrt, ld_3para,
                 ld_4para) = generate_LD.exotic_ld(meta, spec, log)
                lc['exotic-ld_lin'] = (['wavelength', 'exotic-ld_1'], ld_lin)
                lc['exotic-ld_quad'] = (['wavelength', 'exotic-ld_2'], ld_quad)
                lc['exotic-ld_kipping2013'] = (['wavelength', 'exotic-ld_2'],
                                               ld_kipping2013)
                lc['exotic-ld_sqrt'] = (['wavelength', 'exotic-ld_2'], ld_sqrt)
                lc['exotic-ld_nonlin_3para'] = (['wavelength', 'exotic-ld_3'],
                                                ld_3para)
                lc['exotic-ld_nonlin_4para'] = (['wavelength', 'exotic-ld_4'],
                                                ld_4para)

                if meta.compute_white:
                    (ld_lin_w, ld_quad_w, ld_kipping2013_w, ld_sqrt_w,
                     ld_3para_w, ld_4para_w) = generate_LD.exotic_ld(
                         meta, spec, log, white=True)
                    lc['exotic-ld_lin_white'] = \
                        (['wavelength', 'exotic-ld_1'], ld_lin_w)
                    lc['exotic-ld_quad_white'] = \
                        (['wavelength', 'exotic-ld_2'], ld_quad_w)
                    lc['exotic-ld_kipping2013_white'] = \
                        (['wavelength', 'exotic-ld_2'], ld_kipping2013_w)
                    lc['exotic-ld_sqrt_white'] = \
                        (['wavelength', 'exotic-ld_2'], ld_sqrt_w)
                    lc['exotic-ld_nonlin_3para_white'] = \
                        (['wavelength', 'exotic-ld_3'], ld_3para_w)
                    lc['exotic-ld_nonlin_4para_white'] = \
                        (['wavelength', 'exotic-ld_4'], ld_4para_w)

            # Generate SPAM limb-darkening coefficients
            elif meta.compute_ld == 'spam':
                log.writelog("Computing SPAM limb-darkening coefficients...",
                             mute=(not meta.verbose))
                ld_coeffs = generate_LD.spam_ld(meta, white=False)
                lc['spam_lin'] = (['wavelength', 'spam_1'], ld_coeffs[0])
                lc['spam_quad'] = (['wavelength', 'spam_2'], ld_coeffs[1])
                lc['spam_nonlin_3para'] = (['wavelength', 'spam_3'],
                                           ld_coeffs[2])
                lc['spam_nonlin_4para'] = (['wavelength', 'spam_4'],
                                           ld_coeffs[3])
                if meta.compute_white:
                    ld_coeffs_w = generate_LD.spam_ld(meta, white=True)
                    lc['spam_lin_white'] = (['wavelength', 'spam_1'],
                                            ld_coeffs_w[0])
                    lc['spam_quad_white'] = (['wavelength', 'spam_2'],
                                             ld_coeffs_w[1])
                    lc['spam_nonlin_3para_white'] = (['wavelength', 'spam_3'],
                                                     ld_coeffs_w[2])
                    lc['spam_nonlin_4para_white'] = (['wavelength', 'spam_4'],
                                                     ld_coeffs_w[3])
            # Add some variables to HDF5 files to track for testing
            # ``mask_columns`` and the unbinned MAED describe the corrected
            # spectra, while the binned MAED values describe the light curves.
            spec.attrs['maed_s4'] = float(meta.maed_s4)
            spec.attrs['mask_columns'] = np.asarray(meta.mask_columns,
                                                    dtype=int)
            lc.attrs['maed_s4_binned'] = np.asarray(meta.maed_s4_binned,
                                                    dtype=float)
            lc.attrs['maed_s4_binned_bg'] = np.asarray(
                meta.maed_s4_binned_bg, dtype=float)

            log.writelog('Saving results...')

            event_ap_bg = (meta.eventlabel + "_ap" + str(spec_hw_val) + '_bg'
                           + str(bg_hw_val))
            # Save Dataset object containing time-series of 1D spectra
            meta.filename_S4_SpecData = (meta.outputdir + 'S4_' + event_ap_bg
                                         + "_SpecData.h5")
            xrio.writeXR(meta.filename_S4_SpecData, spec, verbose=True)

            # Save Dataset object containing binned light curves
            meta.filename_S4_LCData = (meta.outputdir + 'S4_' + event_ap_bg
                                       + "_LCData.h5")
            xrio.writeXR(meta.filename_S4_LCData, lc, verbose=True)

            # make citations for current stage
            util.make_citations(meta, 4)

            # Save results
            fname = meta.outputdir+'S4_'+meta.eventlabel+"_Meta_Save"
            me.saveevent(meta, fname, save=[])

            # Calculate total time
            total = (time_pkg.time() - t0) / 60.
            log.writelog('\nTotal time (min): ' + str(np.round(total, 2)))

            log.closelog()

    return spec, lc, meta


def compute_wavelength_bins(meta, wave_1d, log):
    """Populate Stage 4 wavelength bin edges using the genlc conventions."""
    mute = not getattr(meta, 'verbose', True)
    if meta.wave_input is not None:
        # bins defined by file input. 2 columns: low and high edges
        meta.wave_low, meta.wave_hi = np.genfromtxt(meta.wave_input).T
        meta.wave = (meta.wave_low + meta.wave_hi)/2
        meta.nspecchan = len(meta.wave)
        log.writelog(f'  Using input file to create {meta.nspecchan} '
                     'channels.', mute=mute)
    elif meta.nspecchan is None and meta.npixelbins is not None:
        # User wants bins defined by the given number of pixels
        mask = (wave_1d >= meta.wave_min)
        if not np.any(mask):
            raise ValueError(f"No wavelengths ≥ {meta.wave_min}")
        istart = np.nonzero(mask)[0][0]

        mask = (wave_1d >= meta.wave_max)
        if not np.any(mask):
            raise ValueError(f"No wavelengths ≥ {meta.wave_max}")
        iend = np.nonzero(mask)[0][0]
        # Shift bins by some number of pixels (only useful for MIRI)
        istart += meta.npixelshift
        iend += meta.npixelshift
        edge_indices = np.arange(istart, iend+meta.npixelbins,
                                 meta.npixelbins)
        edge_indices = edge_indices[edge_indices < len(wave_1d)]
        nedge = len(np.ediff1d(
            wave_1d[istart:iend+meta.npixelbins])[::meta.npixelbins])
        edge_indices = edge_indices[:nedge]
        edges = np.asarray(wave_1d[edge_indices], dtype=float)
        if len(edges) > 1:
            if istart > 0:
                edges[0] = ((wave_1d[istart-1] + wave_1d[istart])/2)
            else:
                edges[0] -= (wave_1d[istart+1] - wave_1d[istart])/2
            edges[1:] = ((wave_1d[edge_indices[1:]-1] +
                          wave_1d[edge_indices[1:]])/2)
        meta.wave_low = edges[:-1]
        meta.wave_hi = edges[1:]
        meta.wave = (meta.wave_low + meta.wave_hi)/2
        meta.nspecchan = len(meta.wave)
        log.writelog(f'  Creating {meta.nspecchan} channels of '
                     f'width {meta.npixelbins} pixels each.', mute=mute)
    elif meta.nspecchan is None:
        # User wants unbinned spectra
        if len(wave_1d) < 2:
            raise ValueError('Native wavelength bins require at least two '
                             'wavelength samples to infer bin widths.')
        dwav = np.ediff1d(wave_1d)/2
        # Approximate the first neg_dwav as the same as the second
        neg_dwav = np.append(dwav[0], dwav)
        # Approximate the last pos_dwav as the same as the second last
        pos_dwav = np.append(dwav, dwav[-1])
        indices = np.logical_and(wave_1d >= meta.wave_min,
                                 wave_1d <= meta.wave_max)
        neg_dwav = neg_dwav[indices]
        pos_dwav = pos_dwav[indices]
        meta.wave = wave_1d[indices]
        meta.wave_low = meta.wave-neg_dwav
        meta.wave_hi = meta.wave+pos_dwav
        meta.nspecchan = len(meta.wave)
        log.writelog(f'  Creating {meta.nspecchan} channels at '
                     f'native resolution.', mute=mute)
    elif meta.wave_hi is None or meta.wave_low is None:
        binsize = (meta.wave_max - meta.wave_min)/meta.nspecchan
        meta.wave_low = np.round(np.linspace(meta.wave_min,
                                             meta.wave_max-binsize,
                                             meta.nspecchan), 3)
        meta.wave_hi = np.round(np.linspace(meta.wave_min+binsize,
                                            meta.wave_max,
                                            meta.nspecchan), 3)
        meta.wave = (meta.wave_low + meta.wave_hi)/2
        log.writelog('  Using defined wave_hi and wave_low arrays.',
                     mute=mute)
    else:
        # wave_low and wave_hi were passed in - make them arrays
        meta.wave_low = np.array(meta.wave_low)
        meta.wave_hi = np.array(meta.wave_hi)
        meta.wave = (meta.wave_low + meta.wave_hi)/2
        if (meta.nspecchan is not None
                and meta.nspecchan != len(meta.wave)):
            log.writelog(f'WARNING: Your nspecchan value of '
                         f'{meta.nspecchan} differs from the size of '
                         f'wave_hi ({len(meta.wave)}). Using the '
                         f'latter instead.')
            meta.nspecchan = len(meta.wave)

    return meta


def compute_spectral_lightcurve(optspec, opterr, optmask, index,
                                return_mask=False):
    """Average spectral columns, correcting for temporarily masked values.

    Column medians estimate the typical share of the bandpass contributed by
    each column. This assumes those shares are approximately constant in time.
    """
    optspec_ma = np.ma.masked_where(optmask[:, index], optspec[:, index])
    opterr_ma = np.ma.masked_where(optmask[:, index], opterr[:, index])
    # Use the same valid measurements for the flux and its uncertainty.
    optspec_ma = np.ma.masked_invalid(optspec_ma)
    opterr_ma = np.ma.masked_invalid(opterr_ma)
    mask = (np.ma.getmaskarray(optspec_ma) |
            np.ma.getmaskarray(opterr_ma))
    optspec_ma = np.ma.array(optspec_ma, mask=mask)
    opterr_ma = np.ma.array(opterr_ma, mask=mask)

    # The median represents each column's typical share of the bandpass.
    # Columns with no valid values are excluded from the reference.
    levels = np.ma.median(optspec_ma, axis=0)
    n_columns = np.ma.count(levels)
    available_levels = np.ma.array(
        np.broadcast_to(levels.data, optspec_ma.shape), mask=mask)
    total_level = np.ma.sum(levels)
    available_level = np.ma.sum(available_levels, axis=1)
    available_level = np.ma.masked_less_equal(available_level, 0)
    if n_columns == 0 or np.ma.is_masked(total_level) or total_level <= 0:
        lc_data = np.ma.masked_all(optspec_ma.shape[0])
        lc_err = np.ma.masked_all(optspec_ma.shape[0])
    else:
        scale = np.ma.array(
            total_level / (n_columns * available_level.filled(1)),
            mask=np.ma.getmaskarray(available_level))
        lc_data = np.ma.sum(optspec_ma, axis=1) * scale
        lc_err = np.sqrt(np.ma.sum(opterr_ma**2, axis=1)) * scale
    if return_mask:
        return lc_data, lc_err, np.ma.getmaskarray(lc_data)
    return lc_data, lc_err


def compute_spectral_background(skylev, skyerr, optmask, index):
    """Average background columns and propagate their uncertainties."""
    skylev_ma = np.ma.masked_where(optmask[:, index], skylev[:, index])
    skyerr_ma = np.ma.masked_where(optmask[:, index], skyerr[:, index])
    level = np.ma.mean(skylev_ma, axis=1)
    error = (np.sqrt(np.ma.sum(skyerr_ma**2, axis=1)) /
             np.ma.MaskedArray.count(skyerr_ma, axis=1))
    return level, error


def load_specific_s3_meta_info(meta):
    """Load the specific S3 MetaClass object used to make this aperture pair.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.

    Returns
    -------
    eureka.lib.readECF.MetaClass
        The current metadata object with values from the old MetaClass.
    """
    # Directory structure should not use expanded HW values
    spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
        meta.expand, meta.spec_hw, meta.bg_hw)
    # Get directory containing S3 outputs for this aperture pair
    inputdir = me.get_allapers_specific_inputdir(
        meta, meta.spec_hw, meta.bg_hw)
    if inputdir is None:
        inputdir = os.sep.join(meta.inputdir.split(os.sep)[:-2]) + os.sep
        inputdir += f'ap{spec_hw_val}_bg{bg_hw_val}'+os.sep
    # Locate the old MetaClass savefile, and load new ECF into
    # that old MetaClass
    meta.inputdir = inputdir
    s3_meta, meta.inputdir, meta.inputdir_raw = \
        me.findevent(meta, 'S3', allowFail=False)
    filename_S3_SpecData = s3_meta.filename_S3_SpecData
    # Merge S4 meta into old S3 meta
    meta = S4MetaClass(**me.mergeevents(meta, s3_meta).__dict__)

    # Make sure the filename_S3_SpecData is kept
    meta.filename_S3_SpecData = filename_S3_SpecData

    return meta
