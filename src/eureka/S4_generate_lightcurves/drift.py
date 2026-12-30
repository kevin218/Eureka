import numpy as np
import scipy.interpolate as spi
import scipy.signal as sps
from astropy.convolution import Box1DKernel, convolve
from tqdm import tqdm

from ..lib import gaussian as g
from . import plots_s4


def highpassfilt(signal, highpassWidth):
    '''Run a signal through a highpass filter to remove high frequency signals.

    This function can be used to compute the continuum of a signal to be
    subtracted.

    Parameters
    ----------
    signal : ndarray (1D)
        1D array of values.
    highpassWidth : int
        The width of the boxcar filter to use.

    Returns
    -------
    smoothed_signal : ndarray (1D)
        An array containing the smoothed signal.
    '''
    g = Box1DKernel(highpassWidth)
    return convolve(signal, g, boundary='extend')


def fill_masked(spectrum):
    """Linearly interpolate over the masked pixels of a 1D spectrum.

    Parameters
    ----------
    spectrum : np.ma.MaskedArray (1D)
        The spectrum with bad pixels masked.

    Returns
    -------
    ndarray (1D)
        The spectrum without gaps, or NaNs if all pixels are masked.
    """
    good = ~np.ma.getmaskarray(spectrum)
    x = np.arange(len(spectrum))
    if not np.any(good):
        return np.full(len(spectrum), np.nan)
    return np.interp(x, x[good], np.ma.getdata(spectrum)[good])


def shift_spectrum(optspec, opterr, optmask, shift):
    """Resample a spectrum and its uncertainty to correct for a drift.

    Parameters
    ----------
    optspec : ndarray (1D)
        The flux of each detector column.
    opterr : ndarray (1D)
        The uncertainty of each detector column.
    optmask : ndarray (1D)
        Outlier mask, where True values are masked.
    shift : float
        The measured drift of the spectrum in pixels.

    Returns
    -------
    optspec : ndarray (1D)
        The drift-corrected flux.
    opterr : ndarray (1D)
        The drift-corrected uncertainty.
    optmask : ndarray (1D)
        The mask, moved by the drift rounded to the nearest pixel.
    """
    x = np.arange(len(optspec))
    # Bad pixels must not enter the splines, not even with zero weight
    good = ~(optmask.astype(bool) | ~np.isfinite(optspec)
             | ~np.isfinite(opterr))
    if np.sum(good) < 4 or not np.isfinite(shift):
        return optspec, opterr, np.ones(len(x), dtype=bool)
    newspec = spi.UnivariateSpline(x[good], optspec[good], k=3, s=0)(x+shift)
    newerr = spi.UnivariateSpline(x[good], opterr[good], k=3, s=0)(x+shift)
    newmask = np.interp(x+shift, x, (~good).astype(float)) >= 0.5
    return newspec, newerr, newmask


def spec1D(spectra, meta, log, mask=None):
    '''Measures the 1D spectrum drift over all integrations.

    Measure spectrum drift over all frames and all non-destructive reads.

    Parameters
    ----------
    spectra : ndarray
        2D array of flux values (nint, nx).
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    mask : ndarray (1D); optional
        A mask array to use if spectra is not a masked array. Defaults to None
        in which case only the invalid values of spectra will be masked.

    Returns
    -------
    drift1d : ndarray
        1D array of spectrum drift values.
    driftwidth : ndarray
        1D array of the widths of the Gaussians fitted to the CCFs.
    driftmask : ndarray
        1D masked array, where True is masked.
    '''
    spectra = np.ma.masked_invalid(np.ma.copy(spectra))
    spectra = np.ma.masked_where(mask, spectra)
    # The cross correlation ignores masks, so interpolate over bad pixels
    spectra = np.ma.masked_invalid([fill_masked(s) for s in spectra])

    # Do not edit meta, as this function is called for each aperture
    drift_postclip = meta.drift_postclip
    if drift_postclip is not None:
        drift_postclip = -drift_postclip
    drift1d = np.zeros(meta.n_int)
    driftwidth = np.zeros(meta.n_int)
    driftmask = np.zeros(meta.n_int, dtype=bool)
    ref_spec = np.ma.copy(spectra[meta.drift_iref,
                                  meta.drift_preclip:drift_postclip])
    if meta.sub_continuum:
        # Subtract off the continuum as computed using a highpass filter
        ref_spec -= highpassfilt(ref_spec, meta.highpassWidth)
        ref_spec = ref_spec[int(np.ceil(meta.highpassWidth/2)):]
    if meta.sub_mean:
        # Zero-mean for cross correlation
        # correlate.py sometimes performs better when the mean is subtracted
        ref_spec -= np.ma.mean(ref_spec[meta.drift_range:-meta.drift_range])
    ref_spec[np.isnan(ref_spec)] = 0
    iterfn = range(meta.n_int)
    if meta.verbose:
        iterfn = tqdm(iterfn)
    for n in iterfn:
        fit_spec = np.ma.copy(spectra[n,
                                      meta.drift_preclip:drift_postclip])
        # Trim data to achieve accurate cross correlation without assumptions
        # over interesting region
        # http://stackoverflow.com/questions/15989384/cross-correlation-of-non-periodic-function-with-numpy
        fit_spec = fit_spec[meta.drift_range:-meta.drift_range]
        # correlate.py sometimes performs better when the mean is subtracted
        if meta.sub_continuum:
            # Subtract off the continuum as computed using a highpass filter
            fit_spec -= highpassfilt(fit_spec, meta.highpassWidth)
            fit_spec = fit_spec[int(np.ceil(meta.highpassWidth/2)):]
        if meta.sub_mean:
            fit_spec -= np.ma.mean(fit_spec)
        fit_spec[np.isnan(fit_spec)] = 0
        try:
            vals = sps.correlate(ref_spec, fit_spec, mode='valid',
                                 method='fft')
            if meta.isplots_S4 >= 5 and n < meta.nplots:
                plots_s4.cc_spec(meta, ref_spec, fit_spec, n)
                plots_s4.cc_vals(meta, vals, n)
            argmax = np.ma.argmax(vals)
            subvals = vals[argmax-meta.drift_hw:argmax+meta.drift_hw+1]
            params, err = g.fitgaussian(subvals/subvals.max(),
                                        guess=[meta.drift_hw/5.,
                                               meta.drift_hw*1., 1])
            drift1d[n] = len(vals)//2-params[1]-argmax+meta.drift_hw
            # meta.drift1d[n] = len(vals)/2-params[1]-argmax+meta.drift_hw
            driftwidth[n] = params[0]

        except:
            # FINDME: Need change this bare except to only
            # catch the specific exception
            log.writelog(f'  Cross correlation failed. Integration {n} marked '
                         f'as bad.')
            driftmask[n] = True

    return drift1d, driftwidth, driftmask
