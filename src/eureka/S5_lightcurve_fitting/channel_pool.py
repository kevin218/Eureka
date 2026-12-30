"""Fit several independent wavelength channels at the same time in Stage 5."""
import multiprocessing as mp
import os
import shutil
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from types import SimpleNamespace

import matplotlib
import numpy as np

from ..lib import logedit, plots
from . import fitters


def get_nworkers(meta, nchannel, log):
    """Decide how many channels are fitted at the same time.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    nchannel : int
        The number of channels, including any skipped ones.
    log : logedit.Logedit
        The open log in which notes from this step can be added.

    Returns
    -------
    int
        The number of worker processes, or 1 if the channels must be fitted
        one after another.
    """
    if meta.channel_workers == 1:
        return 1

    if meta.multwhite or meta.sharedp:
        log.writelog('\nIgnoring channel_workers because all channels are '
                     'fitted together.')
        return 1

    # The ECF gives fit_method as a string (e.g. '[lsq,dynesty]')
    fit_methods = meta.fit_method
    if isinstance(fit_methods, str):
        fit_methods = fit_methods.strip('[]').split(',')
    if [method.strip('\'" ') for method in fit_methods] != ['dynesty']:
        # The other fitters start a channel from the previous channel's result
        log.writelog('\nIgnoring channel_workers because it requires '
                     'fit_method to be [dynesty].')
        return 1

    nfit = len(set(range(nchannel)) - set(meta.skip_channels))
    nworkers = min(meta.channel_workers, nfit)
    if sys.platform == 'win32':
        # The largest number of worker processes which Windows allows
        nworkers = min(nworkers, 61)
    if nworkers <= 1:
        return 1
    log.writelog(f'\nFitting {nfit} channels, {nworkers} at the same time '
                 'with one CPU each (ncpu is not used for these fits).')
    return nworkers


def check_old_checkpoints(meta, masks):
    """Check that each channel can resume from its own dynesty checkpoint.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    masks : ndarray
        The mask of each channel's light curve.

    Raises
    ------
    ValueError
        If several channels would resume from the same checkpoint file.
    FileNotFoundError
        If the checkpoint file of any channel does not exist.
    """
    fittername = 'dynamicdynesty' if meta.run_dynamic else 'dynesty'
    filenames = [
        fitters._get_old_dynesty_checkpoint_file(
            meta, SimpleNamespace(white=False, share=False, channel=channel,
                                  nchannel=len(masks)), fittername)
        for channel, mask in enumerate(masks)
        # Fully masked channels are not fitted and thus have no checkpoint
        if channel not in meta.skip_channels and not np.all(mask)]
    if len(filenames) > 1 and len(set(filenames)) == 1:
        raise ValueError(
            'old_dynesty_checkpoint must be a folder when several channels '
            f'are resumed, but it is a file: {filenames[0]}')
    missing = [name for name in filenames if not os.path.exists(name)]
    if missing:
        raise FileNotFoundError(
            'Old dynesty checkpoint files do not exist: '+', '.join(missing) +
            '. Add these channels to skip_channels and fit them in a separate '
            'run without dynesty_resume.')


def fit_channels(fit_channel, meta, log, nchannel, nworkers, light_curves,
                 **kwargs):
    """Fit independent channels in worker processes.

    The messages of each channel are added to the log in channel order, so the
    log reads as if the channels had been fitted one after another.

    Parameters
    ----------
    fit_channel : function
        The function which fits one channel, ``s5_fit.fit_channel``.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    nchannel : int
        The number of channels, including any skipped ones.
    nworkers : int
        The number of channels to fit at the same time.
    light_curves : dict
        For each channel to be fitted, a dictionary with that channel's
        ``time``, ``flux``, and ``flux_err``.
    **kwargs : dict
        The arguments of ``fit_channel`` which all channels have in common.

    Yields
    ------
    channel : int
        The number of each fitted channel, in channel order, after ``meta``
        and ``log`` were updated.

    Raises
    ------
    RuntimeError
        If the fit of a channel fails or a worker process dies.
    """
    log_dir = os.path.join(meta.outputdir, 'channel_logs')
    os.makedirs(log_dir, exist_ok=True)
    lognames = {channel: os.path.join(log_dir, f'channel_{channel}.log')
                for channel in light_curves}

    # The backend of the main process might not work in a worker
    rc_params = {name: value for name, value
                 in matplotlib.rcParams.copy().items() if name != 'backend'}
    plot_style = {**plots._current_style, 'backend': None}

    # Forked workers would share the open figures of the main process
    other_processes = set(mp.active_children())
    executor = ProcessPoolExecutor(nworkers, mp.get_context('spawn'),
                                   _start_worker,
                                   (rc_params, plot_style))
    # Finished channels which are waiting for a lower-numbered channel
    waiting = {}
    # The metadata of a waiting fit must not change when a fit has finished
    old_meta = deepcopy(meta)
    try:
        futures = {
            executor.submit(_fit_one_channel, fit_channel, old_meta,
                            lognames[channel], chan=channel,
                            **light_curves[channel], **kwargs): channel
            for channel in light_curves}
        nfit = len(futures)
        next_channel = 0
        for future in as_completed(tuple(futures)):
            # Remove the future so that its result does not stay in memory
            channel = futures.pop(future)
            waiting[channel] = future.result()
            print(f'Finished channel {channel} ({nfit - len(futures)} of '
                  f'{nfit})', flush=True)

            while next_channel < nchannel:
                if next_channel in meta.skip_channels:
                    log.writelog(f"\nSkipping Channel {next_channel} as "
                                 "requested.\n")
                elif next_channel in waiting:
                    vars(meta).update(vars(waiting.pop(next_channel)))
                    _add_channel_log(log, lognames, next_channel, nchannel)
                    yield next_channel
                else:
                    break
                next_channel += 1
        executor.shutdown()
    except BaseException as error:
        # Do not wait for the fits which are still running
        executor.shutdown(wait=False, cancel_futures=True)
        for process in set(mp.active_children()) - other_processes:
            process.terminate()
            process.join()
        # Keep the messages of all channels which were started
        for channel in light_curves:
            _add_channel_log(log, lognames, channel, nchannel)
        if isinstance(error, BrokenProcessPool):
            raise RuntimeError(
                'A Stage 5 worker process died. If the computer ran out of '
                'memory, use a smaller value of channel_workers. If no channel'
                " was fitted, check that your script uses if __name__ == "
                "'__main__'.") from error
        raise
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


def _start_worker(rc_params, plot_style):
    """Prepare a new worker process.

    Parameters
    ----------
    rc_params : dict
        The matplotlib settings of the main process.
    plot_style : dict
        The Eureka! plot style of the main process.
    """
    # A worker can save figures but not show them
    matplotlib.use('Agg')
    matplotlib.rcParams.update(rc_params)
    plots._current_style.update(plot_style)

    # Do not outlive a main process which was killed
    threading.Thread(target=_exit_with_main_process, daemon=True).start()


def _exit_with_main_process():
    """Wait until the main process has ended and then end this worker."""
    mp.parent_process().join()
    os._exit(1)


def _fit_one_channel(fit_channel, meta, logname, chan, **kwargs):
    """Fit one channel in a worker process.

    Parameters
    ----------
    fit_channel : function
        The function which fits one channel.
    meta : eureka.lib.readECF.MetaClass
        This worker's copy of the metadata object.
    logname : str
        The file for the messages of this channel.
    chan : int
        The channel number.
    **kwargs : dict
        The other arguments of ``fit_channel``.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    """
    ncpu = meta.ncpu
    meta.ncpu = 1
    log = logedit.Logedit(logname)
    # Mix neither the messages nor the progress bars of different channels
    with (open(os.devnull, 'w') as devnull, redirect_stdout(devnull),
          redirect_stderr(devnull)):
        try:
            meta, _ = fit_channel(meta=meta, chan=chan, log=log, **kwargs)
        except Exception as error:
            message = f'The Stage 5 fit of channel {chan} failed: {error!r}'
            log.writelog(message)
            # Not every exception can be sent to the main process
            raise RuntimeError(message) from error
        finally:
            log.closelog()
    meta.ncpu = ncpu
    return meta


def _add_channel_log(log, lognames, channel, nchannel):
    """Move the messages of one channel, if there are any, to the Stage 5 log.

    Parameters
    ----------
    log : logedit.Logedit
        The open Stage 5 log.
    lognames : dict
        For each fitted channel, the file with its messages.
    channel : int
        The channel number.
    nchannel : int
        The number of channels, including any skipped ones.
    """
    if not os.path.exists(lognames[channel]):
        return
    log.writelog(f"\nStarting Channel {channel} of {nchannel}\n", mute=True)
    with open(lognames[channel]) as file:
        for line in file:
            log.writelog(line.rstrip('\n'), mute=True)
    os.remove(lognames[channel])
