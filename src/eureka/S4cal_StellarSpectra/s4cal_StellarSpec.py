#! /usr/bin/env python

# Generic Stage 4cal Calibrated Stellar Spectra pipeline

import os
import time as time_pkg
import warnings
from copy import deepcopy

import astraeus.xarrayIO as xrio
import numpy as np
import scipy.interpolate as spi

from ..lib import logedit, util
from ..lib import manageevent as me
from ..S3_data_reduction.sigrej import sigrej
from ..version import version
from .plots_s4cal import plot_stellarSpec, plot_whitelc
from .s4cal_meta import S4cal_MetaClass


def shift_t0_to_window(t0, period, time):
    '''Keep t0 inside the observation window or shift it by whole orbits to
    the occultation closest to the middle of the observations.

    Parameters
    ----------
    t0 : float
        The time of mid-occultation.
    period : float
        The orbital period (in the same units as t0).
    time : np.ndarray
        The observation times (in the same units as t0).

    Returns
    -------
    float
        The supplied time if it is inside the observation window, otherwise
        the equivalent time closest to the mean observation time.
    '''
    if np.min(time) <= t0 <= np.max(time):
        return t0
    n_orbits = np.round((np.mean(time)-t0)/period)
    return t0 + n_orbits*period


def excluded_time_mask(time, ranges, time_offset=0):
    '''Mark observations that fall in any of the specified time ranges.

    Parameters
    ----------
    time : numpy.ndarray
        Observation times as stored in the data.
    ranges : array_like or None
        One ``[start, end]`` pair or a sequence of such pairs. Both endpoints
        are included. Times are in the same units as ``time`` and are relative
        to ``time_offset``. Pass ``None`` or an empty sequence to exclude
        no samples.
    time_offset : float, optional
        Offset added to each range endpoint before comparing it with the
        observation times. Defaults to zero.

    Returns
    -------
    excluded : numpy.ndarray
        Boolean array with the same shape as ``time``. An element is True
        when the observation falls in at least one exclusion range.

    Raises
    ------
    ValueError
        If the ranges are not pairs of finite numbers, or if a start time
        is later than its corresponding end time.

    Examples
    --------
    >>> excluded_time_mask(np.array([100., 101., 102.]), [0., 1.], 100.)
    array([ True,  True, False])
    '''
    excluded = np.zeros(time.shape, dtype=bool)
    if ranges is None:
        return excluded
    try:
        bounds = np.asarray(ranges, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('exclude_time_ranges must contain pairs of finite '
                         'start and end times.') from exc
    if bounds.size == 0 and bounds.shape == (0,):
        return excluded
    if bounds.shape == (2,):
        bounds = bounds[np.newaxis, :]
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or
            not np.all(np.isfinite(bounds)) or
            np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError('exclude_time_ranges must contain pairs of finite '
                         'start and end times with start <= end.')
    for start, end in bounds:
        excluded |= ((time >= start + time_offset)
                     & (time <= end + time_offset))
    return excluded


def medianCalSpec(eventlabel, ecf_path=None, s3_meta=None, input_meta=None):
    '''Generate median calibrated stellar spectra using in-occultation data
    and out-of-occultation baseline.  The outputs also include the standard
    deviation in time, which can reasonably be used as uncertainties.

    Parameters
    ----------
    eventlabel : str
        The unique identifier for these data.
    ecf_path : str; optional
        The absolute or relative path to where ecfs are stored.
        Defaults to None which resolves to './'.):
    s3_meta : eureka.lib.readECF.MetaClass; optional
        The metadata object from Eureka!'s S3 step (if running S3 and S4cal
        sequentially). Defaults to None.
    input_meta : eureka.lib.readECF.MetaClass; optional
        An optional input metadata object, so you can manually edit the meta
        object without having to edit the ECF file.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The metadata object with attributes added by S4cal.
    '''
    s3_meta = deepcopy(s3_meta)
    input_meta = deepcopy(input_meta)

    if input_meta is None:
        # Load Eureka! control file and store values in Event object
        ecffile = 'S4cal_' + eventlabel + '.ecf'
        meta = S4cal_MetaClass(ecf_path, ecffile)
    else:
        meta = S4cal_MetaClass(**input_meta.__dict__)

    meta.version = version
    meta.eventlabel = eventlabel
    meta.datetime = time_pkg.strftime('%Y-%m-%d')

    if s3_meta is None:
        # Locate the old MetaClass savefile, and load new ECF into
        # that old MetaClass
        s3_meta, meta.inputdir, meta.inputdir_raw = \
            me.findevent(meta, 'S3', allowFail=False)
    else:
        # Running these stages sequentially, so can safely assume
        # the path hasn't changed
        meta.inputdir = s3_meta.outputdir
        meta.inputdir_raw = meta.inputdir[len(meta.topdir):]

    meta = S4cal_MetaClass(**me.mergeevents(meta, s3_meta).__dict__)
    meta.set_defaults()

    # Create directories for Stage 4cal outputs
    meta.run_S4cal = util.makedirectory(meta, 'S4cal', None)
    # Get the directory for Stage 4cal processing outputs
    meta.outputdir = util.pathdirectory(meta, 'S4cal', meta.run_S4cal)

    # Copy existing S3 log file and resume log
    meta.s4cal_logname = meta.outputdir+'S4cal_'+meta.eventlabel+'.log'
    log = logedit.Logedit(meta.s4cal_logname, read=meta.s3_logname)
    log.writelog("\nStarting Stage 4cal: \n")
    log.writelog(f"Eureka! Version: {meta.version}", mute=True)
    log.writelog(f"Output directory: {meta.outputdir}")

    # Copy ecf
    log.writelog('Copying S4cal control file')
    meta.copy_ecf()

    # Load Stage 3 specData.h5 file
    specData_savefile = (
        meta.inputdir +
        meta.filename_S3_SpecData.split(os.path.sep)[-1])
    log.writelog(f"Loading S3 save file:\n{specData_savefile}",
                 mute=(not meta.verbose))
    with xrio.readXR(specData_savefile) as spec:
        spec.load()

    # Select specific spectral order
    if meta.s4_order is not None:
        spec = spec.sel(order=meta.s4_order)

    wave = spec.wave_1d.data
    log.writelog(f"Time range: {np.min(spec.time.values)} " +
                 f"- {np.max(spec.time.values)}")

    t_arr = spec.time.values
    excluded = excluded_time_mask(t_arr, meta.exclude_time_ranges,
                                  meta.time_offset)

    # Flag outliers in time
    if meta.photometry:
        initial_mask = excluded | ~np.isfinite(spec.aplev.values)
        mask = sigrej(spec.aplev.values, meta.sigma_thresh, mask=initial_mask)
        optspec = np.ma.masked_where(mask, spec.aplev.values)
        flux_units = spec.aplev.flux_units
        wave_units = spec.wave_1d.wave_units
        time_units = spec.aplev.time_units
    else:
        initial_mask = spec.optmask.values | excluded[:, np.newaxis]
        mask = sigrej(spec.optspec.values, meta.sigma_thresh,
                      mask=initial_mask, axis=0)
        optspec = np.ma.masked_array(spec.optspec.values, mask)
        flux_units = spec.optspec.flux_units
        wave_units = spec.optspec.wave_units
        time_units = spec.optspec.time_units

    # Apply aperture correction
    optspec *= meta.apcorr

    meta.t0 = np.atleast_1d(meta.t0).tolist()
    event_times = [shift_t0_to_window(t0 + meta.time_offset, meta.period,
                                      t_arr) for t0 in meta.t0]

    p = meta.period
    rprs = meta.rprs
    ars = meta.ars
    cosi = np.cos(meta.inc*np.pi/180)
    impact = abs(ars*cosi)
    # Total and full occultation durations.
    if meta.t14 is None:
        meta.t14 = p/np.pi*np.arcsin(
            1/ars*np.sqrt(((1 + rprs)**2 - impact**2)/(1 - cosi**2)))
        if not np.isfinite(meta.t14):
            raise Exception("t14 is not finite. Check your system parameters.")
    if meta.t23 is None:
        if abs(1 - rprs) <= impact < 1 + rprs:
            message = ("Grazing occultation has no full-occultation interval. "
                       "Saving the baseline spectrum with NaN in-occultation "
                       "flux and uncertainties.")
            warnings.warn(message, stacklevel=2)
            log.writelog(f"WARNING: {message}", mute=True)
        else:
            meta.t23 = p/np.pi*np.arcsin(
                1/ars*np.sqrt(((1 - rprs)**2 - impact**2)/(1 - cosi**2)))
            if not np.isfinite(meta.t23):
                raise ValueError("t23 is not finite. Check your system "
                                 "parameters.")
    t14_half = meta.t14 / 2
    t23_half = None if meta.t23 is None else meta.t23 / 2

    # Use the same exclusion mask for every event's baseline.
    out_of_occultation = ~excluded
    for t0 in event_times:
        out_of_occultation &= ((t_arr < t0 - t14_half)
                               | (t_arr > t0 + t14_half))

    fig = None
    ax = None
    batch = []
    for i, t0 in enumerate(event_times):
        baseline = out_of_occultation.copy()
        if meta.base_dur is not None:
            baseline &= ((t_arr >= t0 - t14_half - meta.base_dur)
                         & (t_arr <= t0 + t14_half + meta.base_dur))
        baseline_data = optspec[baseline]
        if baseline_data.count() == 0:
            log.closelog()
            raise ValueError(f"No usable baseline data for occultation at "
                             f"t0={t0}. Check t0, t14, base_dur, and "
                             "data masks.")
        in_occultation = np.zeros(t_arr.shape, dtype=bool)
        if t23_half is not None:
            in_occultation = (~excluded & (t_arr >= t0 - t23_half)
                              & (t_arr <= t0 + t23_half))
            occultation_data = optspec[in_occultation]
            if occultation_data.count() == 0:
                log.closelog()
                raise ValueError(
                    f"No usable in-occultation data for occultation at "
                    f"t0={t0}. Check t0, t23, and data masks.")
        meta.baseline_mask = baseline
        meta.occultation_mask = in_occultation

        if meta.isplots_S4cal >= 2:
            fig, ax = plot_whitelc(optspec, spec.time, meta, i, fig=fig, ax=ax)

        # Median baseline (i.e. out-of-occultation) flux
        spec_baseline = np.ma.median(baseline_data, axis=0)
        std_baseline = np.ma.std(baseline_data, axis=0)

        if not meta.photometry:
            # Mask outliers along wavelength axis
            isort = np.argsort(wave)
            tck = spi.splrep(wave[isort], spec_baseline[isort],
                             w=1/std_baseline[isort], k=3,
                             s=meta.smoothing)
            spline = spi.splev(wave, tck)
            mask = sigrej(spec_baseline - spline, meta.sigma_thresh)
            igood = np.where(~mask)[0]
        else:
            spec_baseline = np.array([spec_baseline, ])
            std_baseline = np.array([std_baseline, ])
            igood = np.zeros(1, dtype=int)
        # Create XArray data arrays
        base_flux = xrio.makeLCDA(spec_baseline[igood, np.newaxis],
                                  wave[igood], [t0],
                                  flux_units, wave_units, time_units,
                                  name='Median Baseline Flux')
        base_fstd = xrio.makeLCDA(std_baseline[igood, np.newaxis],
                                  wave[igood], [t0],
                                  flux_units, wave_units, time_units,
                                  name='Std. Dev. of Baseline Flux')
        # The scatter ignores masked data, so count only the samples that
        # contributed at each wavelength.
        base_count = np.atleast_1d(baseline_data.count(axis=0))[igood]
        base_ferr = base_fstd / np.sqrt(
            np.where(base_count > 0, base_count, np.nan))[:, np.newaxis]

        # Median in-occultation flux
        if t23_half is None:
            # Keep the baseline wavelength grid for the missing spectrum.
            spec_t23 = np.full(wave.shape, np.nan)
            std_t23 = np.full(wave.shape, np.nan)
        else:
            spec_t23 = np.ma.median(occultation_data, axis=0)
            std_t23 = np.ma.std(occultation_data, axis=0)
            if not meta.photometry:
                # Mask outliers along wavelength axis
                tck = spi.splrep(wave[isort], spec_t23[isort],
                                 w=1/std_t23[isort], k=3)
                spline = spi.splev(wave, tck)
                mask = sigrej(spec_t23 - spline, meta.sigma_thresh)
                igood = np.where(~mask)[0]
            else:
                spec_t23 = np.atleast_1d(spec_t23)
                std_t23 = np.atleast_1d(std_t23)
        # Create XArray data arrays
        ecl_flux = xrio.makeLCDA(spec_t23[igood, np.newaxis],
                                 wave[igood], [t0],
                                 flux_units, wave_units, time_units,
                                 name='Median In-Occultation Flux')
        ecl_fstd = xrio.makeLCDA(std_t23[igood, np.newaxis],
                                 wave[igood], [t0],
                                 flux_units, wave_units, time_units,
                                 name='Std. Dev. of In-Occultation Flux')
        ecl_ferr = ecl_fstd.copy()
        if t23_half is not None:
            ecl_count = np.atleast_1d(occultation_data.count(axis=0))[igood]
            ecl_ferr /= np.sqrt(
                np.where(ecl_count > 0, ecl_count, np.nan))[:, np.newaxis]

        # Create XArray dataset
        ds = dict(base_flux=base_flux, base_fstd=base_fstd,
                  base_ferr=base_ferr, ecl_flux=ecl_flux,
                  ecl_fstd=ecl_fstd, ecl_ferr=ecl_ferr)
        ds = xrio.makeDataset(ds)
        batch.append(ds)

    # Concatenate datasets
    ds = xrio.concat(batch, dim="time")
    filename = meta.outputdir+'S4cal_'+meta.eventlabel + "_CalStellarSpec.h5"
    xrio.writeXR(filename, ds, verbose=True)

    if meta.isplots_S4cal >= 2:
        plot_stellarSpec(meta, ds)

    log.closelog()
    return meta, spec, ds
