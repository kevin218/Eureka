import numpy as np
from scipy.optimize import curve_fit

from ..lib import smooth
from . import plots_s3
from .source_pos import gauss


def _fit_calibrated_trace(data, pix_centers):
    """Fit a Gaussian independently to each calibrated detector column.

    Parameters
    ----------
    data : numpy.ma.MaskedArray
        Median detector image with shape ``(n_rows, n_columns)``. Nonfinite
        or excluded pixels must be masked.
    pix_centers : numpy.ndarray
        Zero-based detector row coordinates in pixels, one per image row.

    Returns
    -------
    centers : numpy.ndarray
        Fitted row coordinate for each column, in pixels. Columns without a
        successful fit contain NaN.
    has_signal : numpy.ndarray of bool
        Whether each column has finite, unmasked values that vary with row.
        A column can have signal even if it has too few pixels to fit or its
        fit fails.
    """
    centers = np.full(data.shape[1], np.nan)
    has_signal = np.zeros(data.shape[1], dtype=bool)
    mask = np.ma.getmaskarray(data)
    # Bound the center to the detector and the width to a positive scale
    # no larger than the detector height.
    bounds = ([0, 0, np.finfo(float).eps, -np.inf],
              [np.inf, pix_centers[-1], len(pix_centers), np.inf])
    for column in range(data.shape[1]):
        good = ~mask[:, column]
        if not good.any():
            continue
        rows = pix_centers[good]
        profile = data.data[good, column]
        # Shift the profile to nonnegative weights for the width estimate.
        profile = profile - profile.min()
        peak = profile.argmax()
        if profile[peak] <= 0:
            continue
        # A column with too few points for the four fit parameters can still
        # use a shift interpolated from its neighbors.
        has_signal[column] = True
        if rows.size < 4:
            continue

        # Seed each fit from its own peak so a poor fit cannot bias the
        # initial guess for the next column.
        center = rows[peak]
        width = np.sqrt(np.average((rows - center)**2, weights=profile))
        guess = [profile[peak], center, max(width, 1), 0]
        try:
            params, _ = curve_fit(gauss, rows, profile, guess, bounds=bounds)
        except (RuntimeError, ValueError):
            continue
        centers[column] = params[1]

    return centers, has_signal


def find_column_median_shifts(data, meta, m, return_trace=False,
                              plot_3308=False):
    '''Measure the spectral trace and compute integer column shifts.

    Calibrated spectra use independent Gaussian fits to the unmasked pixels
    of each column. Failed fits borrow the trace from neighboring columns
    through interpolation. Usable columns of uncalibrated spectra use their
    center of mass. The trace is smoothed before it is rounded to pixels.

    Parameters
    ----------
    data : numpy.ndarray or numpy.ma.MaskedArray
        Median detector image over integrations with axes ordered as row
        and column. Nonfinite pixels are masked before measuring the trace.
    meta : eureka.lib.readECF.MetaClass
        Reduction settings, including ``calibrated_spectra`` and the Stage 3
        diagnostic plot level.
    m : int
        File number used in the trace diagnostic plot.
    return_trace : bool, optional
        If True, also return the effective integer trace used to construct
        the shifts.
    plot_3308 : bool, optional
        If True, this method is being called to get the smoothed spectral
        trace to plot over Fig. 3308, so only the trace and new center are
        returned and the curvature figure is not made. Default is False.

    Returns
    -------
    shifts : numpy.ndarray of int
        A one-dimensional array of row shifts, in pixels, to apply to the
        detector columns. Empty or flat calibrated columns have zero shift.
        Not returned if ``plot_3308`` is True.
    smooth_coms : numpy.ndarray
        The y positions of the smoothed trace. Only returned (in place of
        ``shifts``) if ``plot_3308`` is True.
    new_center : int
        Zero-based detector row to which the trace is aligned.
    trace_y : numpy.ndarray of int
        Effective row coordinate of the trace in each column, including
        zero-shift columns. Returned only when ``return_trace`` is True.

    Raises
    ------
    ValueError
        No column of a calibrated spectrum supports a successful fit.
    '''
    # make a copy of the array
    data = np.ma.masked_invalid(data)

    # get the dimensions of the data
    nb_rows = data.shape[0]

    # define an array of pixel positions (in their centers)
    pix_centers = np.arange(nb_rows)

    if meta.calibrated_spectra:
        column_coms, has_signal = _fit_calibrated_trace(data, pix_centers)
        fitted = np.isfinite(column_coms)
        if not fitted.any():
            raise ValueError('Could not fit the calibrated trace in any '
                             'column. Check the Stage 3 extraction window '
                             'or supply a trace_y_file.')
        columns = np.arange(data.shape[1])
        trace = np.interp(columns, columns[fitted], column_coms[fitted])
    else:
        # Subtract a constant background before computing centers of mass.
        data = np.copy(data) - np.ma.min(data, axis=0)
        column_coms = (np.ma.sum(pix_centers[:, None]*data, axis=0) /
                       np.ma.sum(data, axis=0))
        trace = column_coms

    # Smooth CoM values to get rid of outliers
    smooth_coms = (smooth.medfilt(trace, 11) if trace.size > 11
                   else trace.copy())
    # if a value in smooth coms is nan, set it to the last non-nan value
    smooth_coms[np.isnan(smooth_coms)] = \
        smooth_coms[~np.isnan(smooth_coms)][-1]

    # Convert to integer pixels
    int_coms = np.round(smooth_coms).astype(int)

    # Only make the curvature figure during the straightening step
    if meta.isplots_S3 >= 1 and not plot_3308:
        plots_s3.curvature(meta, column_coms, smooth_coms, int_coms, m)

    # define the new center (where we will align the trace) in the
    # middle of the detector
    new_center = int(nb_rows/2) - 1

    # define an array containing the needed shift to bring the COMs to the
    # new center for each column of each integration
    shifts = new_center - int_coms

    # ensure columns of zeros or nans are not moved and dont induce bugs
    shifts[column_coms < 0] = 0
    shifts[column_coms > nb_rows] = 0
    if meta.calibrated_spectra:
        shifts[~has_signal] = 0

    if plot_3308:
        # Return the empirical smoothed trace instead of the shifts
        return smooth_coms, new_center

    if return_trace:
        # For invalid/empty columns the applied shift is deliberately zero;
        # save that effective trace so replaying it is exactly reproducible.
        return shifts, new_center, new_center - shifts
    return shifts, new_center


def roll_columns(data, shifts):
    '''For each column of each integration, rolls the columns by the
    values specified in shifts

    Parameters
    ----------
    data : ndarray (3D)
        Image data.
    shifts : ndarray (2D)
        The shifts to apply to each column to straighten the trace.

    Returns
    -------
    rolled_data : ndarray (3D)
        Image data with the shifts applied.
    '''
    # init straight_data
    rolled_data = np.zeros_like(data)
    # loop over all images (integrations)
    for i in range(len(data)):
        # do the equivalent of 'np.roll' but with a different shift
        # in each column

        arr = np.swapaxes(data[i], 0, -1)
        all_idcs = list(np.ogrid[[slice(0, n) for n in arr.shape]])

        # make the shifts positive
        shifts_i = np.copy(shifts[i])
        shifts_i[shifts_i < 0] += arr.shape[-1]

        # apply the shifts
        all_idcs[-1] = all_idcs[-1] - shifts_i[:, np.newaxis]
        result = arr[tuple(all_idcs)]
        arr = np.swapaxes(result, -1, 0)

        # store in straight_data
        rolled_data[i] = arr

    return rolled_data


def straighten_trace(data, meta, log, m, trace_y=None):
    '''Takes a set of integrations with a curved trace and shifts the
    columns to bring the center of mass to the middle of the detector
    (and straighten the trace)

    The correction is made by whole pixels (i.e. no fractional pixel shifts)
    The shifts to be applied are computed once from the median frame and then
    applied to each integration in the timeseries

    Parameters
    ----------
    data : Xarray Dataset
            The Dataset object in which the fits data will stored.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    m : int
        The file number.
    trace_y : ndarray, optional
        Previously computed integer trace position for each spectral column.
        If supplied, it is used instead of recomputing the trace.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object with the fits data stored inside.
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    '''
    if meta.fittype != 'meddata':
        # This method only works with the median profile for the extraction
        log.writelog('  !!! Strongly recommend using meddata as the optimal '
                     'extraction profile !!!', mute=(not meta.verbose))

    log.writelog('  Correcting curvature and bringing the trace to the '
                 'center of the detector...', mute=(not meta.verbose))
    # Compute or reuse the integer trace used for straightening.
    if trace_y is None:
        shifts, new_center, trace_y = find_column_median_shifts(
            data.medflux, meta, m, return_trace=True)
    else:
        trace_y = np.asarray(trace_y, dtype=int)
        new_center = int(data.flux.shape[1]/2) - 1
        shifts = new_center - trace_y

    data['trace_y'] = (['x'], trace_y)
    data.trace_y.attrs['units'] = 'pixels'

    # Correct wavelength (only one frame)
    log.writelog('    Correcting the wavelength solution...',
                 mute=(not meta.verbose))
    # broadcast to (1, detector.shape) which is the expected shape of
    # the function
    single_shift = np.expand_dims(shifts, axis=0)
    wave_data = np.expand_dims(data.wave_2d.values, axis=0)
    # apply the correction and update wave_1d accordingly
    data.wave_2d.values = roll_columns(wave_data, single_shift)[0]
    data.wave_1d.values = data.wave_2d[new_center].values
    # broadcast the shifts to the number of integrations
    shifts = np.reshape(np.repeat(shifts, data.flux.shape[0]),
                        (data.flux.shape[0], data.flux.shape[2]), order='F')

    log.writelog('    Correcting the curvature over all integrations...',
                 mute=(not meta.verbose))

    # apply the shifts to the data
    data.flux.values = roll_columns(data.flux.values, shifts)
    data.mask.values = roll_columns(data.mask.values, shifts)
    data.err.values = roll_columns(data.err.values, shifts)
    data.dq.values = roll_columns(data.dq.values, shifts)
    data.v0.values = roll_columns(data.v0.values, shifts)
    data.medflux.values = roll_columns(np.expand_dims(data.medflux.values,
                                       axis=0), shifts).squeeze()

    # update the new src_ypos
    log.writelog(f'    Updating src_ypos to new center, row {new_center}...',
                 mute=(not meta.verbose))
    meta.src_ypos = new_center

    return data, meta
