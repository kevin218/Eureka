from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from astropy.convolution import Box1DKernel, convolve
from tests.unit.helpers import RecordingLog

from eureka.lib.readECF import MetaClass
from eureka.S4_generate_lightcurves import (drift, outliers, plots_s4,
                                            s4_genLC, wfc3)
from eureka.S4cal_StellarSpectra import s4cal_StellarSpec as s4cal


class _Values:
    def __init__(self, values):
        self.values = np.asarray(values)

    def __getitem__(self, key):
        return self.values[key]


@pytest.mark.parametrize('time_axis', ['x', 'y'])
@pytest.mark.parametrize('wave_low, wave_hi, expected_edges', [
    pytest.param([1., 1.6], [1.3, 2.], [1., 1.3, 1.6, 2.], id='gapped'),
    pytest.param([1., 1.5], [1.5, 2.], [1., 1.5, 2.], id='contiguous'),
])
def test_drift_plot_marks_all_unique_bin_edges(
        monkeypatch, time_axis, wave_low, wave_hi, expected_edges):
    """Show both ends of gapped bins without duplicating shared boundaries."""
    monkeypatch.setattr(plots_s4.plt, 'savefig', lambda *args, **kwargs: None)
    monkeypatch.setattr(plots_s4.plt, 'pause', lambda *args, **kwargs: None)
    wave = np.linspace(1., 2., 12)
    spectrum = xr.DataArray(np.ones((4, 12)), dims=('time', 'x'))
    meta = SimpleNamespace(
        inst='nircam', wave_min=1., wave_max=2., n_int=4,
        time_axis=time_axis, vmin=.95, vmax=1.05,
        wave=(np.array(wave_low) + np.array(wave_hi))/2,
        wave_low=np.array(wave_low), wave_hi=np.array(wave_hi),
        nspecchan=2, maed_s4=1., outputdir='', hide_plots=False,
    )
    try:
        plots_s4.lc_driftcorr(meta, wave, spectrum,
                              optmask=xr.zeros_like(spectrum, dtype=bool))

        axis = plots_s4.plt.figure(4101).axes[0]
        secondary = axis.child_axes[0]
        ticks = (secondary.get_xticks() if time_axis == 'y' else
                 secondary.get_yticks())
        np.testing.assert_allclose(ticks, expected_edges)
        segments = np.array(axis.collections[-1].get_segments())
        wave_axis = 0 if time_axis == 'y' else 1
        np.testing.assert_allclose(segments[:, 0, wave_axis], expected_edges)
    finally:
        plots_s4.plt.close(4101)


def test_sum_reads_propagates_rescaled_flux_errors_and_variances():
    """Missing reads reduce information even when flux is rescaled."""
    flux = np.array([[10., 10., 30., 70.],
                     [20., 20., 999., 90.],
                     [40., 40., 40., 40.],
                     [50., 50., 50., 50.]])
    err = np.repeat([[1.], [2.], [3.], [4.]], 4, axis=1)
    mask = np.array([[False, True, False, True],
                     [False, False, True, True],
                     [False, True, False, False],
                     [False, False, False, False]])
    spec = xr.Dataset(
        {'optspec': (['time', 'x'], flux),
         'opterr': (['time', 'x'], err),
         'optmask': (['time', 'x'], mask),
         'stdspec': (['time', 'x'], 2*flux),
         'stdvar': (['time', 'x'], 4*err**2)},
        coords={'time': np.arange(4, dtype=float), 'x': np.arange(4)},
    )
    for key in ('centroid_x', 'centroid_y', 'guess', 'scandir'):
        spec[key] = (['time'], np.zeros(4))
    lc = xr.Dataset(
        {'data': (['time'], np.ones(4)),
         'centroid_x': spec.centroid_x,
         'centroid_y': spec.centroid_y,
         'scandir': spec.scandir},
        coords={'time': spec.time},
    )
    meta = SimpleNamespace(nreads=2, correctDrift=False)

    spec, lc, meta = wfc3.sum_reads(spec, lc, meta)

    expected_flux = [[30., 40., 60., np.nan], [90., 100., 90., 90.]]
    expected_err = [[np.sqrt(5), 4., 2., np.nan], [5., 8., 5., 5.]]
    expected_stdvar = [[20., 64., 16., np.nan], [100., 256., 100., 100.]]
    np.testing.assert_allclose(spec.optspec.values, expected_flux)
    np.testing.assert_allclose(spec.opterr.values, expected_err)
    np.testing.assert_allclose(spec.stdspec.values, 2*np.array(expected_flux))
    np.testing.assert_allclose(spec.stdvar.values, expected_stdvar)
    np.testing.assert_array_equal(spec.optmask.values,
                                  [[False, False, False, True],
                                   [False, False, False, False]])
    np.testing.assert_allclose(spec.time.values, [0.5, 2.5])
    np.testing.assert_allclose(lc.time.values, [0.5, 2.5])
    assert spec.sizes['time'] == lc.sizes['time'] == 2
    assert meta.nreads == 1
    assert meta.n_int == 2


def test_sum_reads_averages_covariates_from_unmasked_reads():
    """A padded read must not leave NaN centroids on recovered exposures."""
    mask = np.array([[True, True], [False, False],
                     [False, False], [False, False]])
    covariates = {
        'centroid_x': [np.nan, 5.0, 10.0, 12.0],
        'centroid_y': [np.nan, 20.0, 30.0, 32.0],
        'centroid_sx': [np.nan, 2.0, 4.0, 6.0],
        'centroid_sy': [np.nan, 3.0, 5.0, 7.0],
    }
    spec = xr.Dataset(
        {'optspec': (['time', 'x'], np.ones((4, 2))),
         'opterr': (['time', 'x'], np.ones((4, 2))),
         'optmask': (['time', 'x'], mask),
         'stdspec': (['time', 'x'], np.ones((4, 2))),
         'stdvar': (['time', 'x'], np.ones((4, 2)))},
        coords={'time': [0.0, 2.0, 10.0, 14.0], 'x': [0, 1]},
    )
    lc = xr.Dataset(
        {'data': (['time'], np.ones(4))},
        coords={'time': spec.time},
    )
    for name, values in covariates.items():
        spec[name] = (['time'], values)
        lc[name] = (['time'], values)

    spec, lc, _ = wfc3.sum_reads(
        spec, lc, SimpleNamespace(nreads=2, correctDrift=False)
    )

    for dataset in (spec, lc):
        np.testing.assert_allclose(dataset.centroid_x.values, [5.0, 11.0])
        np.testing.assert_allclose(dataset.centroid_y.values, [20.0, 31.0])
        np.testing.assert_allclose(dataset.centroid_sx.values, [2.0, 5.0])
        np.testing.assert_allclose(dataset.centroid_sy.values, [3.0, 6.0])


def test_highpassfilt_matches_boxcar_convolution_with_extend_boundary():
    """The S4 high-pass helper should match its documented boxcar smoothing."""
    signal = np.array([1.0, 2.0, 10.0, 2.0, 1.0])
    width = 3

    result = drift.highpassfilt(signal, width)

    expected = convolve(signal, Box1DKernel(width), boundary='extend')
    np.testing.assert_allclose(result, expected)


def test_spec1d_measures_integer_spectral_drifts_and_sign_convention():
    """Protect the S4 drift sign convention with known pixel shifts."""
    base = np.exp(-0.5*((np.arange(80)-40)/5)**2)
    input_shifts = np.array([0, 2, -3])
    spectra = np.vstack([np.roll(base, shift) for shift in input_shifts])
    meta = SimpleNamespace(
        drift_postclip=None,
        n_int=3,
        drift_iref=0,
        drift_preclip=0,
        sub_continuum=False,
        sub_mean=False,
        drift_range=10,
        verbose=False,
        isplots_S4=0,
        nplots=0,
        drift_hw=6,
    )

    drift1d, driftwidth, driftmask = drift.spec1D(
        spectra, meta, RecordingLog()
    )

    np.testing.assert_allclose(drift1d, input_shifts, atol=5e-3)
    assert np.all(driftwidth > 0)
    np.testing.assert_array_equal(driftmask, [False, False, False])


def test_get_outliers_flags_noisy_spectral_column_and_returns_plot_payload():
    """Verify MAED-based S4 column flagging on a synthetic noisy curve."""
    nints = 20
    nwave = 15
    wave = np.linspace(1.0, 2.0, nwave)
    optspec = np.ones((nints, nwave))
    opterr = np.full_like(optspec, 0.01)
    optmask = np.zeros_like(optspec, dtype=bool)
    noisy_col = 7
    optspec[:, noisy_col] = 1 + 0.08*((-1)**np.arange(nints))
    spec = SimpleNamespace(
        wave_1d=_Values(wave),
        optspec=_Values(optspec),
        opterr=_Values(opterr),
        optmask=_Values(optmask),
        x=np.arange(nwave),
    )
    meta = SimpleNamespace(
        wave_min=wave[0],
        wave_max=wave[-1],
        inst='nircam',
        maed_box_width=5,
        maed_sigma=3,
        maxiters=3,
    )

    flagged, pp = outliers.get_outliers(meta, spec)

    np.testing.assert_array_equal(flagged, [noisy_col])
    assert pp['maed'][noisy_col] > 1e5
    assert pp['x'][-1] == nwave - 1
    assert pp['x_maed_outliers'].tolist() == [noisy_col]
    assert set(pp) == {
        'x', 'x_mask', 'x_maed_outliers', 'x_dev_outliers', 'maed', 'dev',
        'masked_maed', 'masked_dev', 'smoothed_maed', 'residual_maed',
        'smoothed_dev', 'residual_dev'
    }


def test_compute_wavelength_bins_builds_native_bins_and_pixel_bins():
    """S4 wavelength bin helper should preserve native and pixel-bin logic."""
    wave = np.array([1.0, 1.1, 1.2, 1.3, 1.4])
    native_meta = SimpleNamespace(wave_input=None, nspecchan=None,
                                  npixelbins=None, wave_min=1.1,
                                  wave_max=1.3, wave_low=None, wave_hi=None)

    native = s4_genLC.compute_wavelength_bins(
        native_meta, wave, RecordingLog()
    )

    np.testing.assert_allclose(native.wave, [1.1, 1.2, 1.3])
    np.testing.assert_allclose(native.wave_low, [1.05, 1.15, 1.25])
    np.testing.assert_allclose(native.wave_hi, [1.15, 1.25, 1.35])
    assert native.nspecchan == 3

    pixel_meta = SimpleNamespace(wave_input=None, nspecchan=None,
                                 npixelbins=2, npixelshift=0, wave_min=1.0,
                                 wave_max=1.4, wave_low=None, wave_hi=None)
    pixel = s4_genLC.compute_wavelength_bins(pixel_meta, wave, RecordingLog())

    np.testing.assert_allclose(pixel.wave_low, [0.95])
    np.testing.assert_allclose(pixel.wave_hi, [1.15])
    np.testing.assert_allclose(pixel.wave, [1.05])
    assert pixel.nspecchan == 1


@pytest.mark.parametrize('shift,expected_low,expected_hi,expected_wave', [
    pytest.param(0, [2.5, 5.5], [5.5, 8.5], [4.0, 7.0], id='unshifted'),
    pytest.param(1, [3.5, 6.5], [6.5, 9.5], [5.0, 8.0], id='shift-right'),
    pytest.param(-1, [1.5, 4.5], [4.5, 7.5], [3.0, 6.0], id='shift-left'),
])
def test_compute_wavelength_bins_shifts_both_pixel_range_endpoints(
        shift, expected_low, expected_hi, expected_wave):
    """A pixel shift moves the whole bandpass, including the final bin."""
    wave = np.arange(1.0, 13.0)
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=3,
                           npixelshift=shift, wave_min=3.0, wave_max=8.0,
                           wave_low=None, wave_hi=None)

    result = s4_genLC.compute_wavelength_bins(meta, wave, RecordingLog())

    np.testing.assert_allclose(result.wave_low, expected_low)
    np.testing.assert_allclose(result.wave_hi, expected_hi)
    np.testing.assert_allclose(result.wave, expected_wave)
    assert result.nspecchan == 2


@pytest.mark.parametrize('wave_max', [9.0, 10.0])
def test_compute_wavelength_bins_discards_partial_final_pixel_bin(wave_max):
    """Retain complete pixel bins when one or two selected samples remain."""
    wave = np.arange(1.0, 13.0)
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=3,
                           npixelshift=0, wave_min=3.0, wave_max=wave_max,
                           wave_low=None, wave_hi=None)

    result = s4_genLC.compute_wavelength_bins(meta, wave, RecordingLog())

    # Keep samples 3--8 in two bins; the trailing samples 9/10 are excluded.
    np.testing.assert_allclose(result.wave_low, [2.5, 5.5])
    np.testing.assert_allclose(result.wave_hi, [5.5, 8.5])
    np.testing.assert_allclose(result.wave, [4.0, 7.0])
    assert result.nspecchan == 2


def test_compute_wavelength_bins_uses_midpoints_on_nonuniform_grid():
    """Pixel-bin boundaries fall between adjacent detector pixels."""
    wave = np.array([1.0, 1.2, 1.5, 1.9, 2.4, 3.0,
                     3.7, 4.5, 5.4, 6.4, 7.5, 8.7])
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=3,
                           npixelshift=0, wave_min=1.5, wave_max=4.5,
                           wave_low=None, wave_hi=None)

    result = s4_genLC.compute_wavelength_bins(meta, wave, RecordingLog())

    np.testing.assert_allclose(result.wave_low, [1.35, 2.7])
    np.testing.assert_allclose(result.wave_hi, [2.7, 4.95])
    np.testing.assert_allclose(result.wave, [2.025, 3.825])
    for wave_low, wave_hi in zip(result.wave_low, result.wave_hi):
        pixels = wave[(wave >= wave_low) & (wave < wave_hi)]
        assert pixels.size == meta.npixelbins
    assert result.nspecchan == 2


@pytest.mark.parametrize('wave', [[], [1.0]], ids=['empty', 'single-sample'])
def test_compute_wavelength_bins_rejects_undersized_native_grid(wave):
    """Reject native grids without a neighboring wavelength for bin widths."""
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=None,
                           wave_min=1.0, wave_max=1.4,
                           wave_low=None, wave_hi=None)

    with pytest.raises(ValueError, match='at least two wavelength samples'):
        s4_genLC.compute_wavelength_bins(meta, np.array(wave), RecordingLog())


@pytest.mark.parametrize('wave_min,expected_wave,expected_low,expected_hi', [
    pytest.param(1.0, [1.0, 1.4], [0.8, 1.2], [1.2, 1.6], id='both-samples'),
    pytest.param(1.4, [1.4], [1.2], [1.6], id='one-selected-sample'),
])
def test_compute_wavelength_bins_uses_two_sample_native_grid(
        wave_min, expected_wave, expected_low, expected_hi):
    """Use both input samples for widths even when only one is selected."""
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=None,
                           wave_min=wave_min, wave_max=1.4,
                           wave_low=None, wave_hi=None)

    result = s4_genLC.compute_wavelength_bins(
        meta, np.array([1.0, 1.4]), RecordingLog()
    )

    np.testing.assert_allclose(result.wave, expected_wave)
    np.testing.assert_allclose(result.wave_low, expected_low)
    np.testing.assert_allclose(result.wave_hi, expected_hi)
    assert result.nspecchan == len(expected_wave)


def test_compute_wavelength_bins_allows_single_sample_with_explicit_edges():
    """Explicit edges define widths independently of input sample count."""
    meta = SimpleNamespace(wave_input=None, nspecchan=1, npixelbins=None,
                           wave_min=1.0, wave_max=1.0,
                           wave_low=[0.9], wave_hi=[1.1])

    result = s4_genLC.compute_wavelength_bins(
        meta, np.array([1.0]), RecordingLog()
    )

    np.testing.assert_allclose(result.wave, [1.0])
    np.testing.assert_allclose(result.wave_low, [0.9])
    np.testing.assert_allclose(result.wave_hi, [1.1])
    assert result.nspecchan == 1


def test_compute_wavelength_bins_respects_explicit_edges_and_warnings():
    """Explicit S4 wavelength edges should override mismatched nspecchan."""
    log = RecordingLog()
    meta = SimpleNamespace(wave_input=None, nspecchan=3, npixelbins=None,
                           wave_min=1.0, wave_max=1.4,
                           wave_low=[1.0, 1.2], wave_hi=[1.2, 1.4])

    result = s4_genLC.compute_wavelength_bins(
        meta, np.array([1.0, 1.2, 1.4]), log
    )

    np.testing.assert_allclose(result.wave, [1.1, 1.3])
    assert result.nspecchan == 2
    assert any('differs from the size' in message for message in log.messages)


def test_compute_wavelength_bins_reads_edges_from_input_file(tmp_path):
    """S4 wavelength bins should support two-column edge files."""
    wave_file = tmp_path/'wave_bins.txt'
    np.savetxt(wave_file, np.array([[1.0, 1.2], [1.2, 1.5]]))
    log = RecordingLog()
    meta = SimpleNamespace(wave_input=str(wave_file), nspecchan=None,
                           npixelbins=None, wave_min=1.0, wave_max=1.5,
                           wave_low=None, wave_hi=None)

    result = s4_genLC.compute_wavelength_bins(
        meta, np.array([1.0, 1.2, 1.5]), log
    )

    np.testing.assert_allclose(result.wave_low, [1.0, 1.2])
    np.testing.assert_allclose(result.wave_hi, [1.2, 1.5])
    np.testing.assert_allclose(result.wave, [1.1, 1.35])
    assert result.nspecchan == 2
    assert 'input file' in log.messages[0]


def test_compute_wavelength_bins_raises_when_pixel_range_is_missing():
    """Pixel-defined bins should fail when bounds are outside data."""
    meta = SimpleNamespace(wave_input=None, nspecchan=None, npixelbins=2,
                           npixelshift=0, wave_min=0.9, wave_max=2.0,
                           wave_low=None, wave_hi=None)

    with pytest.raises(ValueError, match='No wavelengths'):
        s4_genLC.compute_wavelength_bins(
            meta, np.array([1.0, 1.1]), RecordingLog()
        )


def test_compute_spectral_lightcurve_averages_masked_columns_and_errors():
    """S4 binning accounts for missing columns in flux and uncertainty."""
    optspec = np.array([[10.0, 12.0, 14.0],
                        [20.0, 22.0, 24.0]])
    opterr = np.array([[1.0, 2.0, 3.0],
                       [2.0, 4.0, 6.0]])
    optmask = np.array([[False, True, False],
                        [False, False, False]])

    lc_data, lc_err, lc_mask = s4_genLC.compute_spectral_lightcurve(
        optspec, opterr, optmask, np.array([0, 1, 2]), return_mask=True
    )

    np.testing.assert_allclose(lc_data, [24*56/102, 22.0])
    np.testing.assert_allclose(lc_err, [np.sqrt(10)*56/102, np.sqrt(56)/3])
    np.testing.assert_array_equal(lc_mask, [False, False])


def test_compute_spectral_lightcurve_masks_fully_masked_integrations():
    """Fully masked bandpasses should produce masked flux and errors."""
    optspec = np.array([[10.0, 12.0], [20.0, 22.0]])
    opterr = np.array([[1.0, 2.0], [2.0, 4.0]])
    optmask = np.array([[True, True], [False, True]])

    lc_data, lc_err, lc_mask = s4_genLC.compute_spectral_lightcurve(
        optspec, opterr, optmask, np.array([0, 1]), return_mask=True
    )

    np.testing.assert_array_equal(np.ma.getmaskarray(lc_data), [True, False])
    np.testing.assert_array_equal(np.ma.getmaskarray(lc_err), [True, False])
    assert lc_data[1] == pytest.approx(20.0)
    assert lc_err[1] == pytest.approx(2.0)
    np.testing.assert_array_equal(lc_mask, [True, False])


@pytest.mark.parametrize('t0', [61287.1873, 61287.3, 61287.2173 + 5.3588,
                                61287.1873 - 68*5.3588])
def test_s4cal_shift_t0_to_window_keeps_or_moves_t0_into_window(t0):
    """t0 should end up within half a period of the mean observation time."""
    time = np.linspace(61287.0473, 61287.3870, 100)
    period = 5.3588

    shifted = s4cal.shift_t0_to_window(t0, period, time)

    assert abs(shifted - np.mean(time)) <= period/2
    assert (shifted - t0)/period == pytest.approx(
        round((shifted - t0)/period))


def test_s4cal_shift_t0_to_window_does_not_move_t0_already_in_window():
    """Regression test: t0 earlier than the mean time was shifted an orbit."""
    time = np.linspace(61287.0473, 61287.3870, 100)

    shifted = s4cal.shift_t0_to_window(61287.1873, 5.3588, time)

    assert shifted == pytest.approx(61287.1873)


@pytest.fixture
def run_s4cal_photometry(tmp_path, monkeypatch):
    time = np.arange(31, dtype=float)

    def run(t0, base_dur=None, rejected=None, inc=90, t23=2,
            exclude_time_ranges=None, time_offset=0, spectroscopy=False,
            seen_masks=None, spectral_mask=None):
        flux = 100.0 + time
        for center, level in zip(np.atleast_1d(t0), [90, 80, 70]):
            flux[center-2:center+3] = [level + 8, level - 1, level,
                                       level + 1, level + 8]
        if spectroscopy:
            wavelengths = np.arange(5, dtype=float) + 1
            spectra = flux[:, None] * (1 + wavelengths[None, :] / 10)
            optmask = np.zeros(spectra.shape, dtype=bool)
            optmask[8, 0] = True
            if spectral_mask is not None:
                optmask |= spectral_mask
            spec = xr.Dataset(
                {'optspec': (('time', 'wavelength'), spectra),
                 'optmask': (('time', 'wavelength'), optmask),
                 'wave_1d': ('wavelength', wavelengths)},
                coords={'time': time + time_offset})
            spec.optspec.attrs.update(flux_units='electron', time_units='days',
                                      wave_units='micron')
        else:
            spec = xr.Dataset(
                {'aplev': ('time', flux), 'wave_1d': ('wavelength', [2.0])},
                coords={'time': time + time_offset})
            spec.aplev.attrs.update(flux_units='electron', time_units='days')
        spec.wave_1d.attrs['wave_units'] = 'micron'

        (tmp_path / 'S4cal_test.ecf').write_text(
            f'topdir {str(tmp_path)!r}\ninputdir Stage3\noutputdir Stage4cal\n'
            f't0 {t0!r}\nperiod 10\nbase_dur {base_dur!r}\n'
            f'time_offset {time_offset}\n'
            f'exclude_time_ranges {exclude_time_ranges!r}\n'
            f'rprs 0.1\nars 5\ninc {inc}\nt14 4\nt23 {t23}\n'
            'isplots_S4cal 2\nverbose False\n')
        s3_meta = MetaClass(topdir=tmp_path, outputdir='Stage3', s3_logname='',
                            filename_S3_SpecData='input.h5',
                            photometry=not spectroscopy)
        monkeypatch.setattr(s4cal.xrio, 'readXR', lambda *args: spec)
        if rejected is None:
            rejected = np.zeros(time.size, dtype=bool)

        def reject(data, *args, mask=None, **kwargs):
            if mask is not None:
                if seen_masks is not None:
                    seen_masks.append(np.copy(mask))
                return mask | (rejected[:, None] if data.ndim == 2
                               else rejected)
            return np.zeros(data.shape, dtype=bool)

        monkeypatch.setattr(s4cal, 'sigrej', reject)
        selections = []

        def record_plot(optspec, times, meta, *args, **kwargs):
            selections.append((np.flatnonzero(meta.baseline_mask),
                               np.flatnonzero(meta.occultation_mask)))
            return None, None

        monkeypatch.setattr(s4cal, 'plot_whitelc', record_plot)
        monkeypatch.setattr(s4cal, 'plot_stellarSpec', lambda *args: None)
        _, _, result = s4cal.medianCalSpec(
            'test', ecf_path=tmp_path, s3_meta=s3_meta)
        return result, selections, flux

    return run


def test_s4cal_multiple_events_keep_times_and_exclude_all_from_baselines(
        run_s4cal_photometry):
    result, selections, flux = run_s4cal_photometry([5, 15, 25])
    expected_baseline = np.r_[0:3, 8:13, 18:23, 28:31]
    np.testing.assert_array_equal(result.time.values, [5, 15, 25])
    np.testing.assert_allclose(result.ecl_flux.values.ravel(), [90, 80, 70])
    np.testing.assert_allclose(result.base_flux.values.ravel(),
                               np.median(flux[expected_baseline]))
    for center, (baseline, occultation) in zip([5, 15, 25], selections,
                                               strict=True):
        np.testing.assert_array_equal(baseline, expected_baseline)
        np.testing.assert_array_equal(occultation,
                                      [center-1, center, center+1])


@pytest.mark.parametrize('base_dur, expected_baseline', [
    (None, np.r_[0:13, 18:31]),
    (3, np.r_[10:13, 18:21]),
])
def test_s4cal_scalar_t0_includes_baseline_boundaries(
        run_s4cal_photometry, base_dur, expected_baseline):
    result, selections, flux = run_s4cal_photometry(15, base_dur)
    [(baseline, occultation)] = selections
    np.testing.assert_array_equal(result.time.values, [15])
    np.testing.assert_array_equal(baseline, expected_baseline)
    np.testing.assert_array_equal(occultation, [14, 15, 16])
    assert result.base_flux.item() == np.median(flux[expected_baseline])
    assert result.base_ferr.item() == pytest.approx(
        np.std(flux[expected_baseline]) / np.sqrt(expected_baseline.size))
    assert result.ecl_flux.item() == 90


@pytest.mark.parametrize('base_dur, rejected', [
    (0, None),  # No samples in the baseline window.
    (None, np.abs(np.arange(31) - 15) > 2),  # All baseline samples flagged.
])
def test_s4cal_reports_empty_baseline(
        run_s4cal_photometry, base_dur, rejected):
    with pytest.raises(ValueError, match=r'No usable baseline data.*t0=15'):
        run_s4cal_photometry(15, base_dur, rejected)


def test_s4cal_grazing_occultation_saves_baseline_and_warns(
        run_s4cal_photometry):
    # This inclination gives an impact parameter between 1 - rprs and 1 + rprs.
    with pytest.warns(UserWarning, match='Grazing occultation') as warnings:
        result, selections, flux = run_s4cal_photometry(15, inc=78.5, t23=None)

    assert len(warnings) == 1
    [(baseline, occultation)] = selections
    np.testing.assert_array_equal(baseline, np.r_[0:13, 18:31])
    assert occultation.size == 0
    assert result.base_flux.item() == np.median(flux[baseline])
    assert np.isfinite(result.base_ferr.item())
    for name in ('ecl_flux', 'ecl_fstd', 'ecl_ferr'):
        assert np.isnan(result[name].item())


@pytest.mark.parametrize('spectroscopy', [False, True])
def test_s4cal_excludes_time_ranges_from_clipping_and_spectra(
        run_s4cal_photometry, spectroscopy):
    seen_masks = []
    result, selections, flux = run_s4cal_photometry(
        15, exclude_time_ranges=[[0, 2], [15, 15], [17, 18]],
        time_offset=60000, spectroscopy=spectroscopy, seen_masks=seen_masks)
    [(baseline, occultation)] = selections
    expected_baseline = np.r_[3:13, 19:31]
    np.testing.assert_array_equal(baseline, expected_baseline)
    np.testing.assert_array_equal(occultation, [14, 16])
    expected_excluded = np.isin(np.arange(31), [0, 1, 2, 15, 17, 18])
    if spectroscopy:
        np.testing.assert_array_equal(seen_masks[0][:, 1], expected_excluded)
        assert seen_masks[0][8, 0]  # Stage 3's spectral mask is retained.
        np.testing.assert_allclose(result.ecl_flux.values[:, 0],
                                   90 * (1 + np.arange(1, 6) / 10))
    else:
        np.testing.assert_array_equal(seen_masks[0], expected_excluded)
        assert result.base_flux.item() == np.median(flux[expected_baseline])
        assert result.ecl_flux.item() == 90
        assert result.ecl_ferr.item() == pytest.approx(1 / np.sqrt(2))


def test_s4cal_single_exclusion_and_empty_selections(run_s4cal_photometry):
    result, selections, flux = run_s4cal_photometry(
        15, exclude_time_ranges=[0, 2])
    np.testing.assert_array_equal(selections[0][0], np.r_[3:13, 18:31])
    assert result.base_flux.item() == np.median(flux[selections[0][0]])
    with pytest.raises(ValueError, match='No usable in-occultation data'):
        run_s4cal_photometry(15, exclude_time_ranges=[14, 16])
    with pytest.raises(ValueError, match='No usable baseline data'):
        run_s4cal_photometry(15, exclude_time_ranges=[0, 30])


def test_s4cal_exclusions_apply_to_each_local_baseline(run_s4cal_photometry):
    result, selections, flux = run_s4cal_photometry(
        [5, 15, 25], base_dur=3, exclude_time_ranges=[[0, 1], [19, 20]])
    expected = [np.array([2, 8, 9, 10]), np.array([10, 11, 12, 18]),
                np.array([21, 22, 28, 29, 30])]
    for i, (baseline, _) in enumerate(selections):
        np.testing.assert_array_equal(baseline, expected[i])
        assert result.base_flux.values[0, i] == np.median(flux[expected[i]])


@pytest.mark.parametrize('ranges', [[2, 1], [[1, 2, 3]], [1],
                                    [[1, float('nan')]], 'bad'])
def test_s4cal_rejects_invalid_exclusion_ranges(ranges):
    with pytest.raises(ValueError, match='exclude_time_ranges'):
        s4cal.excluded_time_mask(np.arange(4), ranges)


def test_s4cal_spectral_stderr_counts_usable_samples_per_wavelength(
        run_s4cal_photometry):
    spectral_mask = np.zeros((31, 5), dtype=bool)
    spectral_mask[14, 1] = True
    spectral_mask[14:17, 2] = True
    spectral_mask[:13, 3] = True
    spectral_mask[18:, 3] = True
    result, _, _ = run_s4cal_photometry(
        15, exclude_time_ranges=[0, 2], spectroscopy=True,
        spectral_mask=spectral_mask)

    # Stage 3 also masks time 8 at the first wavelength. Empty channels
    # have no standard error, represented by NaN.
    base_count = np.array([22, 23, 23, np.nan, 23])
    ecl_count = np.array([3, 2, np.nan, 3, 3])
    np.testing.assert_allclose(
        result.base_ferr.values[:, 0],
        result.base_fstd.values[:, 0] / np.sqrt(base_count))
    np.testing.assert_allclose(
        result.ecl_ferr.values[:, 0],
        result.ecl_fstd.values[:, 0] / np.sqrt(ecl_count))
    assert np.isnan(result.base_ferr.values[3, 0])
    assert np.isnan(result.ecl_ferr.values[2, 0])


def test_s4cal_photometric_stderr_excludes_clipped_samples(
        run_s4cal_photometry):
    rejected = np.isin(np.arange(31), [8, 14])
    result, _, _ = run_s4cal_photometry(
        15, exclude_time_ranges=[0, 2], rejected=rejected)
    assert result.base_ferr.item() == pytest.approx(
        result.base_fstd.item() / np.sqrt(22))
    assert result.ecl_ferr.item() == pytest.approx(
        result.ecl_fstd.item() / np.sqrt(2))
