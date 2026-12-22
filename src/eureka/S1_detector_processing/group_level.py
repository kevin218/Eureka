import astraeus.xarrayIO as xrio
import numpy as np
import scipy.ndimage as spn
import scipy.signal as sgn

from ..S3_data_reduction import background as bkg


def GLBS(input_model, log, meta, manual_mask=None):
    '''Function that performs group level.
    background subtraction. Calls the S3 background code.

    Parameters:
    -----------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product before ramp fitting.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    manual_mask : ndarray of bool, optional
        Spatial mask of pixels to exclude from the background fits.

    Returns:
    --------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product with background removed.
    '''

    log.writelog('Running Group Level Background Subtraction.')

    all_data = input_model.data
    dq = input_model.groupdq

    meta.inst = input_model.meta.instrument.name.lower()
    meta.n_int = all_data.shape[0]
    meta.int_start = 0
    if meta.nplots is None:
        meta.int_end = meta.n_int
    elif meta.int_start+meta.nplots > meta.n_int:
        # Too many figures requested, so reduce it
        meta.int_end = meta.n_int
    else:
        meta.int_end = meta.int_start+meta.nplots

    for ngrp in range(all_data.shape[1]):
        log.writelog(f'  Starting group {ngrp}.')

        grp_data = all_data[:, ngrp, :, :]
        grp_mask = (dq[:, ngrp, :, :] % 2 == 1) | (dq[:, ngrp, :, :] == 2)
        grp_mask |= ~np.isfinite(all_data[:, ngrp, :, :])
        if manual_mask is not None:
            grp_mask |= manual_mask

        if meta.masktrace:
            trace_mask = np.broadcast_to(input_model.trace_mask,
                                         grp_data.shape)
            grp_mask |= trace_mask

        data = xrio.makeDataset()
        time = np.arange(grp_data.shape[0])
        data['flux'] = xrio.makeFluxLikeDA(grp_data, time, flux_units='n/a',
                                           time_units='n/a', name='flux')
        data['mask'] = (['time', 'y', 'x'], grp_mask)
        data.attrs['intstart'] = meta.intstart
        meta.bg_dir = 'CxC'
        meta.skip_bg = False
        if meta.inst == 'miri':
            meta.isrotate = 0

        if meta.isplots_S1 >= 4:
            # Plot all groups
            isplots_S1 = meta.isplots_S1
        # Otherwise, only show plots for the last good group
        elif meta.inst == 'miri' and ngrp == all_data.shape[1]-2:
            isplots_S1 = meta.isplots_S1
        elif meta.inst != 'miri' and ngrp == all_data.shape[1]-1:
            isplots_S1 = meta.isplots_S1
        else:
            isplots_S1 = 0
        data = bkg.BGsubtraction(data, meta, log, meta.m, isplots_S1,
                                 group=ngrp)

        # Perform BG subtraction along dispersion direction
        # (only useful for NIRCam data)
        if meta.bg_row_by_row:
            meta.bg_dir = 'RxR'
            if meta.inst == 'miri':
                meta.isrotate = 2
            if meta.isplots_S1 >= 4:
                # Plot all groups
                isplots_S1 = meta.isplots_S1
            # Otherwise, only show plots for the last good group
            elif meta.inst == 'miri' and ngrp == all_data.shape[1]-2:
                isplots_S1 = meta.isplots_S1
            elif meta.inst != 'miri' and ngrp == all_data.shape[1]-1:
                isplots_S1 = meta.isplots_S1
            else:
                isplots_S1 = 0
            data = bkg.BGsubtraction(data, meta, log, meta.m, isplots_S1,
                                     group=ngrp)

        # Overwrite values in all_data
        all_data[:, ngrp, :, :] = data['flux'].values
    input_model.data = all_data

    return input_model


def mask_trace(input_model, log, meta, manual_mask=None):
    '''Function that returns a mask centered on the trace.
    used prior to GLBS for curved traces.

    Parameters:
    -----------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product before ramp fitting.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    manual_mask : ndarray of bool, optional
        Spatial mask of pixels to exclude when locating the trace.

    Returns:
    --------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product with trace mask object
    '''
    log.writelog('  Masking curved trace.')

    all_data = input_model.data

    ngrp = all_data.shape[1]
    ncol = all_data.shape[3]
    nrow = all_data.shape[2]
    trace_mask = np.zeros_like(all_data[0, 0, :, :], dtype=bool)

    # take a median across groups and smooth
    med_data = np.nanmedian(all_data[:, ngrp-1, :, :], axis=0)
    smt_data = spn.median_filter(med_data, size=(1, meta.window_len))

    if manual_mask is None:
        column_max = np.nanargmax(smt_data, axis=0)
    else:
        # Recompute affected rows without letting masked flux enter adjacent
        # columns through the median filter.
        pad = (meta.window_len // 2, (meta.window_len - 1) // 2)
        for row in np.flatnonzero(manual_mask.any(axis=1)):
            row_data = np.where(manual_mask[row], np.nan, med_data[row])
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(row_data, pad, mode='symmetric'), meta.window_len)
            smt_data[row] = np.ma.median(
                np.ma.masked_invalid(windows), axis=-1).filled(np.nan)
        smt_data[manual_mask | ~np.isfinite(smt_data)] = np.nan

        # Interpolate the trace across columns with no usable pixels.
        valid = (~np.isnan(smt_data)).any(axis=0)
        if not valid.any():
            raise ValueError('No usable pixels remain to locate the Stage 1 '
                             'trace after applying manmask_S1.')
        peaks = np.nanargmax(smt_data[:, valid], axis=0)
        interpolated = np.interp(np.arange(ncol), np.flatnonzero(valid), peaks)
        column_max = np.rint(interpolated).astype(int)

    # Smooth the column peaks.
    smooth_coms = sgn.medfilt(column_max, kernel_size=meta.window_len)

    # extend the upper and lower boundaries if requested
    if meta.ignore_low is not None:
        smooth_coms[:meta.ignore_low] = smooth_coms[meta.ignore_low]
    if meta.ignore_hi is not None:
        smooth_coms[meta.ignore_hi:] = smooth_coms[meta.ignore_hi]

    # now create mask based on smooth_coms center.
    if meta.bg_x1 is not None and meta.bg_x2 is not None:
        range_cols = range(meta.bg_x1, meta.bg_x2)
    else:
        range_cols = range(ncol)
    for nc in range_cols:
        mask_low = np.nanmax([0, smooth_coms[nc]-meta.expand_mask])
        mask_hih = np.nanmin([smooth_coms[nc]+meta.expand_mask, nrow-1])
        trace_mask[mask_low:mask_hih, nc] = True

    input_model.trace_mask = trace_mask

    return input_model


def custom_ref_pixel(input_model, log, meta):
    '''Function that performs reference pixel
    correction for PRISM

    Parameters:
    -----------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product before ramp fitting.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.

    Returns:
    --------
    input_model : jwst.datamodels.QuadModel
        The input group-level data product after ref pix correction
    '''

    all_data = input_model.data
    dq = input_model.groupdq

    nrow = all_data.shape[2]
    row_ind_ref = np.append(np.arange(nrow)[:meta.npix_top],
                            np.arange(nrow)[nrow-meta.npix_bot:])
    evn_row_ref = row_ind_ref[row_ind_ref % 2 == 0]
    odd_row_ref = row_ind_ref[row_ind_ref % 2 == 1]

    row_ind = np.arange(nrow)
    evn_ind = np.flatnonzero(row_ind % 2 == 0)
    odd_ind = np.flatnonzero(row_ind % 2 == 1)

    for nint in range(all_data.shape[0]):
        for ngrp in range(all_data.shape[1]):
            intgrp_data = all_data[nint, ngrp, :, :]
            dqmask = ((dq[nint, ngrp, :, :] % 2 == 1) |
                      (dq[nint, ngrp, :, :] == 2))
            intgrp_data = np.ma.masked_where(dqmask, intgrp_data)

            if meta.masktrace:
                intgrp_data = np.ma.masked_where(input_model.trace_mask,
                                                 intgrp_data)

            odd_med = np.ma.median(intgrp_data[odd_row_ref, :])
            evn_med = np.ma.median(intgrp_data[evn_row_ref, :])

            all_data[nint, ngrp, odd_ind, :] -= odd_med
            all_data[nint, ngrp, evn_ind, :] -= evn_med
    input_model.data = all_data

    return input_model
