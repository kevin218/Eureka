"""Tests of fitting several Stage 5 channels at the same time."""
import multiprocessing as mp
import os
import re
import signal
import subprocess
import sys
import time as time_pkg
from functools import partial
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import astraeus.xarrayIO as xrio
import h5py
import matplotlib
import numpy as np
import psutil
import pytest
from tests.unit.helpers import RecordingLog

from eureka.lib import logedit, plots
from eureka.lib import manageevent as me
from eureka.S5_lightcurve_fitting import channel_pool, fitters, s5_fit
from eureka.S5_lightcurve_fitting.s5_meta import S5MetaClass

TESTS = Path(__file__).resolve().parents[1]
S4_REFERENCE = (TESTS / 'RegressionTests' / 'Stage4' / 'references' /
                'nirspec_spectroscopy')
NCHANNEL = 5

# The functions which the seeded versions below replace
FIT_CHANNEL = s5_fit.fit_channel
NESTED_SAMPLER = fitters.NestedSampler
RESAMPLE_EQUAL = fitters.resample_equal


def _seeded_fit_channel(meta, time, flux, chan, *args, **kwargs):
    """Fit one channel with random numbers that depend only on the channel."""
    fitters.NestedSampler = partial(NESTED_SAMPLER,
                                    rstate=np.random.default_rng(chan))
    fitters.resample_equal = partial(RESAMPLE_EQUAL,
                                     rstate=np.random.default_rng(chan))
    try:
        return FIT_CHANNEL(meta, time, flux, chan, *args, **kwargs)
    finally:
        fitters.NestedSampler = NESTED_SAMPLER
        fitters.resample_equal = RESAMPLE_EQUAL


def _run_stage5(folder, masked_channels=(), epf=None, **settings):
    """Run Stage 5 on a small NIRSpec light curve with five channels."""
    folder.mkdir()
    s4_meta = me.loadevent(str(S4_REFERENCE / 'SpecData.h5'))
    with xrio.readXR(str(S4_REFERENCE / 'LCData.h5'), verbose=False) as lc:
        lc = lc.load().isel(wavelength=[0, 1, 0, 1, 0])
    # Give each channel its own wavelength and data
    lc = lc.assign_coords(wavelength=np.arange(1., NCHANNEL+1))
    lc['data'] = lc.data*(1+1e-3*np.arange(NCHANNEL)[:, np.newaxis]
                          * np.linspace(-1, 1, lc.sizes['time']))
    lc.mask[list(masked_channels)] = True
    lc_filename = str(folder / 'LCData.h5')
    xrio.writeXR(lc_filename, lc, verbose=False)

    s4_meta.nspecchan = NCHANNEL
    s4_meta.wave_low = lc.wavelength.values-0.5
    s4_meta.wave_hi = lc.wavelength.values+0.5
    s4_meta.wave = lc.wavelength.values
    s4_meta.n_int = lc.sizes['time']
    s4_meta.spec_hw_range = np.atleast_1d(s4_meta.spec_hw)
    s4_meta.bg_hw_range = np.atleast_1d(s4_meta.bg_hw)
    s4_meta.topdir = str(folder)
    s4_meta.outputdir = f'{folder}{os.sep}'
    s4_meta.outputdir_raw = ''
    s4_meta.filename_S4_LCData = lc_filename
    s4_meta.s4_logname = str(folder / 'S4.log')
    Path(s4_meta.s4_logname).touch()
    s4_meta.folder = str(folder)

    copy2(TESTS / 'NIRSpec_ecfs' / 'S5_NIRSpec_regression.ecf',
          folder / 'S5_NIRSpec.ecf')
    copy2(TESTS / 'NIRSpec_ecfs' / 'S5_NIRSpec_regression.epf', folder)
    if epf is not None:
        (folder / 'S5_NIRSpec_regression.epf').write_text(epf)
    meta = S5MetaClass(folder=str(folder), file='S5_NIRSpec.ecf')
    meta.topdir = str(folder)
    meta.outputdir = meta.outputdir_raw = f'output{os.sep}'
    meta.fit_method = '[dynesty]'
    meta.run_nlive = 20
    meta.run_tol = 5
    meta.isplots_S5 = 0
    for name, value in settings.items():
        setattr(meta, name, value)
    return s5_fit.fitlc('NIRSpec', s4_meta=s4_meta, input_meta=meta)


def _read_products(meta):
    """Return the contents of all files with results, by file name."""
    products = {}
    for path in Path(meta.outputdir).iterdir():
        if path.suffix == '.h5':
            with h5py.File(path) as file:
                products[path.name] = {key: file[key][()].tobytes()
                                       for key in file}
        elif path.suffix in ['.csv', '.txt']:
            products[path.name] = path.read_bytes()
    return products


def _read_log(meta):
    """Return the lines of the Stage 5 log which must not depend on workers.

    A sequential fit starts from the result of the previous channel and a
    parallel fit starts from the EPF values. Dynesty does not use the starting
    values, so they only change the line with the starting probability.
    """
    text = Path(meta.s5_logname).read_text()
    text = text[text.index('Starting Channel'):]
    return [line for line in text.replace(meta.outputdir, '').splitlines()
            if 'Total time' not in line and 'Starting lnprob' not in line]


def _light_curves(channels):
    return {channel: {'time': np.arange(3.), 'flux': np.ma.ones(3),
                      'flux_err': np.ma.ones(3)} for channel in channels}


def _make_meta(tmp_path, **settings):
    meta = SimpleNamespace(outputdir=f'{tmp_path}{os.sep}', ncpu=4,
                           topdir=str(tmp_path), channel_workers=2,
                           skip_channels=[], sharedp=False, multwhite=False,
                           fit_method='[dynesty]', dynesty_resume=False,
                           run_dynamic=False, old_dynesty_checkpoint=None)
    for name, value in settings.items():
        setattr(meta, name, value)
    return meta


# These functions take the place of ``s5_fit.fit_channel``

def _wait_for(condition, timeout=60):
    """Wait until a condition is true and return whether it became true."""
    end = time_pkg.time()+timeout
    while not condition() and time_pkg.time() < end:
        time_pkg.sleep(0.05)
    return condition()


def _fit_channel_0_after_channel_2(meta, chan, log, **kwargs):
    folder = Path(meta.topdir)
    if chan == 0:
        _wait_for((folder / 'fitted_2').exists)
    log.writelog(f'message of channel {chan}')
    (folder / f'fitted_{chan}').touch()
    meta.fitted = (chan, meta.ncpu, plots.get_filetype(),
                   matplotlib.rcParams['font.size'],
                   matplotlib.get_backend().lower())
    return meta, None


def _stop_in_channel_1(meta, chan, log, **kwargs):
    """Fit channel 0, stop in channel 1, and never finish the others."""
    folder = Path(meta.topdir)
    log.writelog(f'message of channel {chan}')
    (folder / f'started_{chan}').write_text(str(os.getpid()))
    if chan == 0:
        return meta, None
    if chan == 1:
        _wait_for((folder / 'started_2').exists)
        if meta.how_to_stop == 'error':
            raise ValueError('planted failure')
        if meta.how_to_stop == 'death':
            os.kill(os.getpid(), signal.SIGTERM)
    time_pkg.sleep(300)


@pytest.mark.parametrize('settings, nproducts', [
    ({}, NCHANNEL),
    # Channels without any good data are not fitted
    ({'masked_channels': [2, 4]}, NCHANNEL-2),
    # The channels use the result of a white-light fit
    ({'epf': "c0 1 'white_free' 0.95 1.05 U\nc1 0 'free' -0.1 0.1 U\n"},
     NCHANNEL+1),
    ({'run_myfuncs': '[polynomial,xpos,xwidth,ypos,ywidth]',
      'epf': "c0 1 'free' 0.95 1.05 U\nxpos 0.001 'fixed'\n"
             "xwidth 0.002 'fixed'\nypos 0.003 'fixed'\n"
             "ywidth 0.004 'fixed'\n"}, NCHANNEL),
], ids=['all-channels', 'masked-channels', 'white-light-fit', 'centroids'])
def test_parallel_fit_matches_sequential_fit(tmp_path, monkeypatch, settings,
                                             nproducts):
    """The results, the log, and the metadata must not depend on workers."""
    monkeypatch.setattr(s5_fit, 'fit_channel', _seeded_fit_channel)
    sequential = _run_stage5(tmp_path / 'sequential', **settings)
    parallel = _run_stage5(tmp_path / 'parallel', channel_workers=3,
                           **settings)

    expected = _read_products(sequential)
    assert (len([name for name in expected if 'fitparams' in name]) ==
            nproducts)
    assert _read_products(parallel) == expected
    assert _read_log(parallel) == _read_log(sequential)
    filenames = [sorted(os.listdir(meta.outputdir))
                 for meta in (sequential, parallel)]
    assert filenames[0] == filenames[1]
    assert 'S5_NIRSpec_Meta_Save.dat' in filenames[0]
    assert set(vars(parallel)) == set(vars(sequential))
    assert parallel.ncpu == sequential.ncpu
    assert (Path(parallel.tab_filename_s5).name ==
            Path(sequential.tab_filename_s5).name)
    assert not (Path(parallel.outputdir) / 'channel_logs').exists()


def test_workers_save_the_same_figures(tmp_path):
    sequential, parallel = [
        _run_stage5(tmp_path / f'workers_{channel_workers}', isplots_S5=3,
                    channel_workers=channel_workers)
        for channel_workers in (1, 3)]
    figures = [sorted(path.name for path in
                      (Path(meta.outputdir) / 'figs').iterdir())
               for meta in (sequential, parallel)]
    assert len(figures[0]) >= NCHANNEL
    assert figures[0] == figures[1]


def test_skipped_channels_are_logged_but_not_fitted(tmp_path, monkeypatch):
    monkeypatch.setattr(s5_fit, 'fit_channel', _seeded_fit_channel)
    skip_channels = [0, 2, 4]
    sequential = _run_stage5(tmp_path / 'sequential',
                             skip_channels=skip_channels)
    parallel = _run_stage5(tmp_path / 'parallel', channel_workers=3,
                           skip_channels=skip_channels)

    products = _read_products(parallel)
    assert products == _read_products(sequential)
    assert sorted(name for name in products if 'fitparams' in name) == [
        'S5_dynesty_fitparams_ch1.csv', 'S5_dynesty_fitparams_ch3.csv']

    # The sequential log may start with a skipped channel
    logs = [re.findall(r'(?:Skipping|Starting) Channel \d',
                       Path(meta.s5_logname).read_text())
            for meta in (sequential, parallel)]
    assert logs[0] == logs[1] == [
        'Skipping Channel 0', 'Starting Channel 1', 'Skipping Channel 2',
        'Starting Channel 3', 'Skipping Channel 4']


@pytest.mark.parametrize('run_dynamic', [False, True])
def test_channels_resume_from_their_own_checkpoints(tmp_path, run_dynamic):
    first = _run_stage5(tmp_path / 'first', channel_workers=2, run_tol=0.5,
                        run_dynamic=run_dynamic, dynesty_checkpoint=True,
                        dynesty_maxiter=5)
    checkpoints = sorted(Path(first.outputdir).glob('*checkpoint*.save'))
    assert [path.name for path in checkpoints] == [
        f"S5_{'dynamic' if run_dynamic else ''}dynesty_checkpoint_ch{channel}"
        '.save' for channel in range(NCHANNEL)]

    second = _run_stage5(tmp_path / 'second', channel_workers=2, run_tol=0.5,
                         run_dynamic=run_dynamic, dynesty_resume=True,
                         old_dynesty_checkpoint=os.path.relpath(
                             first.outputdir, tmp_path / 'second'))
    log = Path(second.s5_logname).read_text()
    for path in checkpoints:
        assert f'existing checkpoint: {path}' in log


def test_missing_checkpoints_are_all_reported_before_any_fit(tmp_path,
                                                             monkeypatch):
    def fit_channel(*args, **kwargs):
        raise AssertionError('A fit was started.')

    monkeypatch.setattr(s5_fit, 'fit_channel', fit_channel)
    (tmp_path / 'S5_dynesty_checkpoint_ch1.save').touch()
    with pytest.raises(FileNotFoundError) as error:
        _run_stage5(tmp_path / 'run', channel_workers=2, dynesty_resume=True,
                    old_dynesty_checkpoint='..', masked_channels=[3],
                    skip_channels=[4], epf="c0 1 'white_free' 0.95 1.05 U\n"
                                           "c1 0 'free' -0.1 0.1 U\n")
    assert re.findall(r'_ch\d', str(error.value)) == ['_ch0', '_ch2']


def test_channels_cannot_share_one_checkpoint_file(tmp_path):
    checkpoint = tmp_path / 'S5_dynesty_checkpoint_ch1.save'
    checkpoint.touch()
    meta = _make_meta(tmp_path, old_dynesty_checkpoint=checkpoint.name)
    with pytest.raises(ValueError, match='must be a folder'):
        channel_pool.check_old_checkpoints(meta, np.zeros((4, 3), dtype=bool))


def test_channels_are_returned_in_order(tmp_path, monkeypatch, capsys):
    """The slowest channel must not change the order of the log."""
    monkeypatch.setitem(plots._current_style, 'filetype', '.pdf')
    monkeypatch.setitem(matplotlib.rcParams, 'font.size', 21)
    meta = _make_meta(tmp_path)
    log = logedit.Logedit(str(tmp_path / 'S5.log'))
    results = [(channel, meta.fitted, meta.ncpu)
               for channel in channel_pool.fit_channels(
                   _fit_channel_0_after_channel_2, meta, log, 4, 2,
                   _light_curves(range(4)))]
    log.closelog()

    # Each fit has one CPU, but the saved metadata keeps the user's value
    assert results == [(channel, (channel, 1, '.pdf', 21, 'agg'), 4)
                       for channel in range(4)]
    assert '(4 of 4)' in capsys.readouterr().out
    assert re.findall(r'(?:Channel|channel) \d',
                      (tmp_path / 'S5.log').read_text()) == [
        f'{word} {channel}' for channel in range(4)
        for word in ('Channel', 'channel')]


@pytest.mark.parametrize('how_to_stop, message', [
    ('error', 'channel 1 failed: ValueError'),
    ('death', 'worker process died'),
])
def test_failed_channel_stops_all_workers(tmp_path, how_to_stop, message):
    """No worker may survive and no message may be lost."""
    log = logedit.Logedit(str(tmp_path / 'S5.log'))
    other_process = mp.get_context('spawn').Process(target=time_pkg.sleep,
                                                    args=(300,))
    other_process.start()
    start = time_pkg.time()
    with pytest.raises(RuntimeError, match=message):
        list(channel_pool.fit_channels(
            _stop_in_channel_1, _make_meta(tmp_path, how_to_stop=how_to_stop),
            log, 6, 3, _light_curves(range(6))))
    log.closelog()

    assert time_pkg.time()-start < 200
    # Only the workers are stopped
    assert mp.active_children() == [other_process]
    other_process.terminate()
    other_process.join()
    text = (tmp_path / 'S5.log').read_text()
    started = [int(path.name[-1]) for path in tmp_path.glob('started_*')]
    assert {0, 1, 2} <= set(started)
    for channel in started:
        assert text.count(f'message of channel {channel}') == 1
    assert ('planted failure' in text) == (how_to_stop == 'error')
    assert not (tmp_path / 'channel_logs').exists()


@pytest.mark.skipif(sys.platform == 'win32', reason='requires POSIX signals')
def test_workers_end_with_a_killed_main_process(tmp_path):
    script = tmp_path / 'script.py'
    script.write_text(f"""
import sys
sys.path[:0] = {[str(TESTS.parent), str(TESTS.parent / 'src')]}
from pathlib import Path
from tests.unit import test_channel_pool as test
if __name__ == '__main__':
    meta = test._make_meta(Path({str(tmp_path)!r}), how_to_stop='never')
    list(test.channel_pool.fit_channels(
        test._stop_in_channel_1, meta, test.RecordingLog(), 4, 2,
        test._light_curves(range(4))))
""")
    main = subprocess.Popen([sys.executable, str(script)])
    started = [tmp_path / f'started_{channel}' for channel in (1, 2)]
    try:
        assert _wait_for(lambda: main.poll() is not None or all(
            path.exists() and path.read_text() for path in started))
        assert main.poll() is None
    finally:
        main.kill()
        main.wait()
    workers = [int(path.read_text()) for path in started]
    assert _wait_for(lambda: not any(psutil.pid_exists(pid)
                                     for pid in workers))


@pytest.mark.parametrize('settings, nchannel, nworkers, message', [
    ({}, 5, 2, 'Fitting 5 channels, 2 at the same time'),
    ({'channel_workers': 1}, 5, 1, None),
    ({'channel_workers': 8}, 5, 5, 'Fitting 5 channels, 5 at the same time'),
    ({'channel_workers': 8, 'skip_channels': [0, 7]}, 5, 4,
     'Fitting 4 channels, 4 at the same time'),
    ({'skip_channels': [0]}, 2, 1, None),
    ({'skip_channels': [0, 1]}, 2, 1, None),
    ({'fit_method': "['dynesty']"}, 5, 2, 'Fitting'),
    ({'fit_method': ['dynesty']}, 5, 2, 'Fitting'),
    ({'fit_method': '[lsq]'}, 5, 1, 'requires fit_method'),
    ({'fit_method': '[lsq,dynesty]'}, 5, 1, 'requires fit_method'),
    ({'sharedp': True}, 5, 1, 'fitted together'),
    ({'multwhite': True}, 5, 1, 'fitted together'),
])
def test_number_of_workers(tmp_path, settings, nchannel, nworkers, message):
    log = RecordingLog()
    meta = _make_meta(tmp_path, **settings)
    assert channel_pool.get_nworkers(meta, nchannel, log) == nworkers
    if message is None:
        assert log.messages == []
    else:
        assert len(log.messages) == 1
        assert message in log.messages[0].replace('\n', ' ')


def test_channels_are_fitted_one_after_another_by_default():
    meta = S5MetaClass(folder=str(TESTS / 'NIRSpec_ecfs'),
                       file='S5_NIRSpec_regression.ecf', spec_hw=5, bg_hw=10)
    meta.set_defaults()
    assert meta.channel_workers == 1


@pytest.mark.parametrize('value', [0, -1, 2.0, True, '4', None])
def test_channel_workers_must_be_a_positive_integer(value):
    meta = S5MetaClass(folder=str(TESTS / 'NIRSpec_ecfs'),
                       file='S5_NIRSpec_regression.ecf', spec_hw=5, bg_hw=10)
    meta.channel_workers = value
    with pytest.raises(ValueError, match='channel_workers'):
        meta.set_defaults()
