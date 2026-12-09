import os

import matplotlib.pyplot as plt
import numpy as np

from ..lib import plots, util

colors = ['xkcd:bright blue', 'xkcd:soft green', 'orange', 'purple']


@plots.apply_style
def plot_whitelc(optspec, time, meta, i, fig=None, ax=None):
    '''Plot binned white light curve and indicate
    baseline and in-occultation regions.

    Parameters
    ----------
    optspec : np.ndarray
        The optimally extracted lightcurve(s).
    time : np.ndarray
        The time array.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    i : int
        The occultation number.
    fig : object; optional
        The figure object. Default is None, which creates a new object.
    ax : object; optional
        The axis object. Default is None, which creates a new object.

    Returns
    -------
    fig : object
        The figure object.
    ax : object
        The axis object.
    '''
    toffset = meta.time_offset
    # Created binned white LC
    if meta.photometry:
        lc = np.ma.copy(optspec)
    else:
        lc = np.ma.sum(optspec, axis=1)
    lc /= np.ma.mean(lc)

    # Get binned data and times
    if not meta.nbin_plot or meta.nbin_plot > len(time):
        lc_bin = lc
        time_bin = time
    else:
        lc_bin = util.binData_time(lc, time, mask=np.ma.getmaskarray(lc),
                                   nbin=meta.nbin_plot)
        time_bin = util.binData_time(time, time, mask=np.ma.getmaskarray(lc),
                                     nbin=meta.nbin_plot)

    if i == 0:
        fig = plt.figure(4202)
        fig.set_size_inches(8, 5, forward=True)
        fig.clf()
        ax = fig.subplots(1, 1)
        ax.plot(time_bin-toffset, lc_bin, '.', color='0.2', alpha=0.8,
                label='Binned White LC')
    ymin, ymax = ax.get_ylim()
    # Give each sample its own time interval, with edges at the midpoints
    # between samples, so even an isolated sample can be shaded.
    # In stairs, baseline=ymin fixes the bottom edge of the fill. The mask
    # puts the top edge at ymax for selected samples and at ymin for the
    # rest. When both edges are at ymin, there is no area to shade.
    times = time.values - toffset
    edges = np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]]
    ax.stairs(np.where(meta.baseline_mask, ymax, ymin), edges, baseline=ymin,
              fill=True, color=colors[1], alpha=0.2, label='Baseline Regions')
    if np.any(meta.occultation_mask):
        ax.stairs(np.where(meta.occultation_mask, ymax, ymin), edges,
                  baseline=ymin, fill=True, color=colors[0], alpha=0.2,
                  label='In-Occultation Region')
    if i == 0:
        # Fix the limits from the light curve before later events add shading
        # to these same axes. set_ylim also turns off y-axis autoscaling.
        ax.set_ylim(ymin, ymax)
        ax.legend(loc='best')
        ax.set_xlabel(f"Time ({time.time_units})")
        ax.set_ylabel("Normalized Flux")
    fname = 'figs'+os.sep+'fig4202_WhiteLC'
    fig.savefig(meta.outputdir+fname+plots.get_filetype(),
                bbox_inches='tight', dpi=300)
    if not meta.hide_plots:
        plt.pause(0.2)
    return fig, ax


@plots.apply_style
def plot_stellarSpec(meta, ds):
    '''Plot calibrated stellar spectra from
    baseline and in-occultation regions.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    ds : Xarray DataSet
        The DataSet object containing the extracted flux values.
    '''
    if meta.s4cal_plotErrorType == 'stderr':
        # Use the standard error of the mean
        base_err = ds.base_ferr
        ecl_err = ds.ecl_ferr
    elif meta.s4cal_plotErrorType == 'stddev':
        # Use the standard deviation
        base_err = ds.base_fstd
        ecl_err = ds.ecl_fstd
    else:
        raise ValueError(f"Unknown error type: {meta.s4cal_plotErrorType}")

    fig = plt.figure(4201)
    fig.set_size_inches(8, 5, forward=True)
    fig.clf()
    ax = fig.subplots(1, 1)
    for i in range(len(ds.time)):
        ax.errorbar(ds.wavelength, ds.base_flux[:, i], base_err[:, i],
                    fmt='.', capsize=2, ms=2, color=colors[1],
                    label=f'Baseline ({ds.time.values[i]})')
        # A grazing event has no full-occultation spectrum. Draw its baseline
        # only, so the legend lists the spectra actually shown.
        if np.isfinite(ds.ecl_flux[:, i]).any():
            ax.errorbar(ds.wavelength, ds.ecl_flux[:, i], ecl_err[:, i],
                        fmt='.', capsize=2, ms=2, color=colors[0],
                        label=f'In-Occultation ({ds.time.values[i]})')

    ax.legend(loc='best')
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel(f"Flux ({ds.base_flux.flux_units})")

    fname = 'figs'+os.sep+'fig4201_CalStellarSpec'
    fig.savefig(meta.outputdir+fname+plots.get_filetype(),
                bbox_inches='tight', dpi=300)
    if not meta.hide_plots:
        plt.pause(0.2)
    return
