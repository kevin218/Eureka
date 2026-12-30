"""Focused tests of the Stage 3 spectral reduction with synthetic data."""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from astropy.io import fits

from eureka.lib import readECF, util
from eureka.S3_data_reduction import (background, miri, nircam, niriss,
                                      nirspec, optspex, s3_meta, s3_reduce,
                                      wfc3)
from eureka.S3_data_reduction.s3_meta import S3MetaClass

LOG = SimpleNamespace(writelog=lambda *args, **kwargs: None)


def _cube(flux, **kwargs):
    """Wrap a data cube in a Stage 3 Dataset."""
    dims = ('time', 'y', 'x')
    values = dict(flux=flux, err=np.ones(flux.shape), v0=np.ones(flux.shape),
                  mask=np.zeros(flux.shape, dtype=bool))
    values.update(kwargs)
    data = xr.Dataset({key: (dims, np.array(value))
                       for key, value in values.items()},
                      coords={dim: np.arange(n)
                              for dim, n in zip(dims, flux.shape)})
    data.flux.attrs.update(flux_units='ELECTRONS', time_units='BMJD_TDB')
    return data


def _write_nircam_segments(tmp_path, nseg=2, nint=6, ny=24, nx=80, bg=100.,
                           yc=12.0, rxr_blank=0, trace_dip=False):
    """Create tiny synthetic NIRCam calints segments for Stage 3 tests."""
    stage2 = tmp_path / 'Stage2'
    stage2.mkdir()
    y = np.arange(ny)[:, None]
    prof = np.exp(-0.5*((y-yc)/1.2)**2)/(1.2*np.sqrt(2*np.pi))
    trace = prof*np.full((1, nx), 2000.)
    times = 60000. + np.arange(nseg*nint)*1e-3
    rng = np.random.default_rng(0)
    for seg in range(nseg):
        cube = np.repeat((trace+bg)[None], nint, axis=0)
        if rxr_blank > 0:
            cube[:, :, :rxr_blank] = bg
            cube[:, :, -rxr_blank:] = bg
        if trace_dip:
            cube = cube + rng.normal(0., 1., cube.shape)
            cube[nint//2, int(round(yc))] += 5000.
        hdr = fits.PrimaryHDU().header
        hdr['TELESCOP'] = 'JWST'
        hdr['INSTRUME'] = 'NIRCAM'
        hdr['DETECTOR'] = 'NRCALONG'
        hdr['FILTER'] = 'F444W'
        hdr['PUPIL'] = 'GRISMR'
        hdr['EXP_TYPE'] = 'NRC_TSGRISM'
        hdr['INTSTART'] = seg*nint + 1
        hdr['INTEND'] = (seg+1)*nint
        hdr['EFFINTTM'] = 1.0
        hdr['SUBSTRT1'] = 1
        hdr['SUBSTRT2'] = 1
        hdr['SUBSIZE1'] = nx
        hdr['SUBSIZE2'] = ny
        hdr['EXPSTART'] = times[0]
        hdr['EXPEND'] = times[-1]
        hdr['SUBARRAY'] = 'SUBGRISM64'
        sci = fits.ImageHDU(cube.astype('f8'), name='SCI')
        sci.header['BUNIT'] = 'DN/s'
        sci.header['DISPAXIS'] = 1
        sci.header['PIXAR_SR'] = 2e-13
        err = fits.ImageHDU(np.full(cube.shape, 10., dtype='f8'), name='ERR')
        v0 = fits.ImageHDU(np.full(cube.shape, 25., dtype='f8'),
                           name='VAR_RNOISE')
        dq = fits.ImageHDU(np.zeros(cube.shape, dtype='i4'), name='DQ')
        wave = fits.ImageHDU(np.repeat(np.linspace(4., 5., nx)[None], ny, 0),
                             name='WAVELENGTH')
        col = fits.Column(name='int_mid_BJD_TDB', format='D',
                          array=times[seg*nint:(seg+1)*nint])
        int_times = fits.BinTableHDU.from_columns([col], name='INT_TIMES')
        hdul = fits.HDUList([fits.PrimaryHDU(header=hdr), sci, err, v0, dq,
                             wave, int_times])
        hdul.writeto(stage2 / f'jw0-seg00{seg+1}_calints.fits')
    return times


def _run_s3_synthetic(tmp_path, monkeypatch, ny=24, nx=80, **overrides):
    """Run Stage 3 on synthetic segments in tmp_path without saving output."""
    monkeypatch.setenv('CRDS_PATH', str(tmp_path / 'crds'))
    monkeypatch.setenv('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
    monkeypatch.setattr(readECF.crds, 'get_context_name',
                        lambda observatory: 'jwst_1234.pmap')
    params = dict(
        topdir=f'{tmp_path}/', inputdir='Stage2', outputdir='Stage3',
        suffix='calints', ncpu=1, nfiles=1, max_memory=0.5,
        indep_batches=False, calibrated_spectra=False, gain=1,
        ywindow=[0, ny], xwindow=[0, nx], src_pos_type='gaussian',
        record_ypos=False, dqmask=True, expand=1, ff_outlier=False,
        bg_thresh=[5, 5], bg_hw=5, bg_deg=0, bg_method='median', p3thresh=5,
        spec_hw=4, fittype='meddata', median_thresh=10, window_len=7,
        p7thresh=10, curvature=None, isplots_S3=0, nplots=1, hide_plots=True,
        save_output=False, verbose=False,
    )
    params.update(overrides)
    ecf = tmp_path / 'S3_syn.ecf'
    ecf.write_text(''.join(
        f'{k} {str(v).replace(" ", "")}\n' for k, v in params.items()
    ))
    return s3_reduce.reduce('syn', ecf_path=str(tmp_path))


def test_wfc3_subpixel_drift_correction_aligns_frames():
    """The integer and sub-pixel shifts should together remove the drift."""
    pytest.importorskip('image_registration')
    ny = nx = 40
    y, x = np.mgrid[:ny, :nx]
    offsets = np.array([[0, 0], [0.4, 0], [1.4, -0.7]])
    flux = np.array([1e3*np.exp(-0.5*((y-20-dy)**2+(x-20-dx)**2)/9)
                     for dx, dy in offsets])
    data = _cube(flux, variance=np.zeros(flux.shape), bg=np.zeros(flux.shape),
                 flatmask=np.zeros(flux.shape, dtype=bool))
    data['scandir'] = (['time'], np.zeros(3, dtype=int))
    meta = SimpleNamespace(verbose=False, n_int=3, nreads=1, ncpu=1,
                           files_per_batch=1, firstFile=False, subnx=nx,
                           subny=ny, subdata_ref=[flux[:1]],
                           subdiffmask_ref=[np.zeros((1, ny, nx), dtype=bool)])
    data, meta, _ = wfc3.correct_drift2D(data, meta, LOG, 0)
    np.testing.assert_allclose(data.centroid_x.values, offsets[:, 0],
                               atol=0.02)
    for frame in data.flux.values:
        assert np.sum(frame*x)/np.sum(frame) == pytest.approx(20, abs=0.05)
        assert np.sum(frame*y)/np.sum(frame) == pytest.approx(20, abs=0.05)


def test_row_by_row_background_runs_for_every_batch(tmp_path, monkeypatch):
    """Row-by-row background subtraction must apply to all segments."""
    _write_nircam_segments(tmp_path, nseg=2, nint=4, bg=100., rxr_blank=12)
    spec, _ = _run_s3_synthetic(tmp_path, monkeypatch, bg_row_by_row=True,
                                bg_x1=12, bg_x2=68)
    seg1 = np.median(spec.stdspec.values[:4, 20:60])
    seg2 = np.median(spec.stdspec.values[4:, 20:60])
    assert seg1 == pytest.approx(2000., rel=0.02)
    assert seg2 == pytest.approx(2000., rel=0.02)


@pytest.mark.parametrize('inst, scale', [(nircam, 1e9*2e-13),
                                         (miri, 1e9*2e-13), (nirspec, 1e9)])
def test_calibrated_spectra_squares_variance_conversion(inst, scale):
    """The variance should scale as the square of the flux conversion."""
    flux = np.full((1, 2, 2), 1e-6)
    data = _cube(flux, err=3*flux, v0=9*flux**2)
    data.attrs['shdr'] = {'PIXAR_SR': 2e-13}
    meta = SimpleNamespace(verbose=False, cutoff=1e-4)
    data = inst.calibrated_spectra(data, meta, LOG)
    np.testing.assert_allclose(data.flux.values, 1e-6*scale)
    np.testing.assert_allclose(data.v0.values, data.err.values**2)


def test_niriss_calibrated_spectra_squares_variance_conversion(tmp_path):
    """NIRISS calibrated_spectra should square the flux conversion for v0."""
    photfile = tmp_path / 'photom.fits'
    cols = [
        fits.Column(name='filter', format='8A', array=['CLEAR']),
        fits.Column(name='pupil', format='8A', array=['GR700XD']),
        fits.Column(name='order', format='I', array=[1]),
        fits.Column(name='nelem', format='I', array=[2]),
        fits.Column(name='photmj', format='D', array=[2e-5]),
        fits.Column(name='wavelength', format='2D', array=[[0.8, 2.8]]),
        fits.Column(name='relresponse', format='2D', array=[[1.0, 1.0]]),
    ]
    fits.HDUList([
        fits.PrimaryHDU(),
        fits.BinTableHDU.from_columns(cols, name='PHOTOM'),
    ]).writeto(photfile)
    flux = np.full((1, 2, 2, 1), 10.0)
    dims = ('time', 'y', 'x', 'order')
    data = xr.Dataset(
        dict(flux=(dims, flux.copy()), err=(dims, 3*flux),
             v0=(dims, 9*flux**2)),
        coords={'order': [1]},
        attrs={'mhdr': {'FILTER': 'CLEAR', 'PUPIL': 'GR700XD'}},
    )
    data['wave_1d'] = (('x', 'order'), np.array([[1.0], [2.0]]))
    meta = SimpleNamespace(photfile=str(photfile), orders=[1], verbose=False)
    data = niriss.calibrated_spectra(data, meta, LOG)
    np.testing.assert_allclose(data.flux.values, 10.0 * 1e3 * 2e-5)
    np.testing.assert_allclose(data.v0.values, data.err.values**2)


def test_single_niriss_order_is_selected_by_label():
    """Reducing only order 2 should not return the data of order 1."""
    flux = np.zeros((2, 20, 4, 2))
    flux[:, 5, :, 0] = 1.
    flux[:, 12, :, 1] = 2.
    dims = ('time', 'y', 'x', 'order')
    data = xr.Dataset(
        {key: (dims, value) for key, value in dict(
            flux=flux, err=flux, v0=flux, bg=flux, dq=flux.astype(int),
            mask=np.zeros(flux.shape, dtype=bool)).items()},
        coords={'order': [1, 2]})
    data['medflux'] = (dims[1:], flux[0])
    data['trace'] = (['x', 'order'], np.tile([5., 12.], (4, 1)))
    data['wave_1d'] = (['x', 'order'], np.full((4, 2), 0.8))
    meta = SimpleNamespace(orders=[2], all_orders=[1, 2], src_ypos=[10],
                           spec_hw=1, bg_hw=2, verbose=False)
    data, meta = niriss.straighten_trace(data, meta, LOG, 0)
    apdata = niriss.cut_aperture(data, meta, LOG)[0]
    assert apdata.shape == (2, 3, 4, 1)
    np.testing.assert_array_equal(apdata[:, 1, :, 0], 2.)


def test_background_error_is_computed_per_column():
    """The sky error should not depend on the number of integrations."""
    flux = np.random.default_rng(0).normal(100., 5., (40, 30, 20))
    meta = SimpleNamespace(
        bg_deg=0, skip_bg=False, inst='nircam', bg_dir='CxC', verbose=False,
        ncpu=1, int_start=0, n_int=40, bg_y1=10, bg_y2=20, p3thresh=10,
        bg_method='std', suffix='calints', orders=None, src_ypos=15)
    data = background.BGsubtraction(_cube(flux), meta, LOG, 0)
    assert np.median(data.skyerr) == pytest.approx(5/np.sqrt(20), rel=0.05)
    assert np.std(data.skylev.values) == pytest.approx(5/np.sqrt(20), rel=0.1)


def test_default_windows_include_last_row_and_column(monkeypatch):
    """Auto-populated windows and NIRISS default ywindow use the full frame."""
    class _FakeModel:
        def __init__(self, shape):
            self.data = np.zeros(shape)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv('CRDS_SERVER_URL', 'https://jwst-crds.stsci.edu')
    monkeypatch.setattr(readECF.crds, 'get_context_name',
                        lambda observatory: 'jwst_1234.pmap')
    monkeypatch.setattr(s3_meta, 'JwstDataModel',
                        lambda _: _FakeModel((2, 256, 2048)))
    niriss_meta = S3MetaClass(inst='niriss', photometry=False, topdir='/',
                              spec_hw=12, bg_hw=17, bg_thresh=[5, 5],
                              window_len=13, p7thresh=7, segment_list=['x'])
    niriss_meta.set_NIRISS_defaults()
    niriss_meta.set_defaults()
    assert niriss_meta.ywindow == [0, 256]

    monkeypatch.setattr(s3_meta, 'JwstDataModel',
                        lambda _: _FakeModel((2, 32, 220)))
    nircam_meta = S3MetaClass(inst='nircam', photometry=False, topdir='/',
                              bg_thresh=[5, 5], segment_list=['x'],
                              ywindow=[0, None], xwindow=[0, None])
    nircam_meta.set_defaults()
    assert nircam_meta.ywindow == [0, 32]
    assert nircam_meta.xwindow == [0, 220]


def test_read_time_keeps_last_integration(tmp_path):
    """A segment should get one time stamp for each integration."""
    np.savetxt(tmp_path/'times.csv', np.arange(10.))
    meta = SimpleNamespace(topdir=str(tmp_path), time_file='times.csv',
                           firstFile=False)
    data = SimpleNamespace(attrs={'intstart': 4, 'intend': 8})
    np.testing.assert_array_equal(util.read_time(meta, data, LOG),
                                  [4, 5, 6, 7])


def test_bg_y1_clamped_to_zero_when_bg_hw_exceeds_src_ypos(tmp_path,
                                                           monkeypatch):
    """Background outlier rejection must not wrap around onto the trace."""
    _write_nircam_segments(tmp_path, nseg=1, nint=30, yc=5.0, trace_dip=True)
    masked_trace = []
    orig_flag_bg = nircam.flag_bg

    def _spy_flag_bg(data, meta, log):
        out = orig_flag_bg(data, meta, log)
        masked_trace.append((meta.bg_y1, int(out.mask.values[:, 5].sum())))
        return out

    monkeypatch.setattr(nircam, 'flag_bg', _spy_flag_bg)
    _run_s3_synthetic(tmp_path, monkeypatch, bg_hw=8, spec_hw=4)
    assert masked_trace == [(0, 0)]


def test_testing_s3_processes_last_segment(tmp_path, monkeypatch):
    """testing_S3=True should reduce only the last segment."""
    times = _write_nircam_segments(tmp_path, nseg=2, nint=4)
    spec, _ = _run_s3_synthetic(tmp_path, monkeypatch, testing_S3=True)
    np.testing.assert_allclose(spec.time.values, times[4:], rtol=0, atol=1e-6)


@pytest.mark.parametrize('expand', [2, 5])
def test_supersampling_conserves_flux_and_position(expand):
    """Supersampling should not change the flux or the centroid."""
    y = np.arange(32)
    profile = np.exp(-0.5*((y-10.3)/2)**2)
    data = np.repeat(profile[np.newaxis, :, np.newaxis], 3, axis=2)
    fine = util.supersample(data.copy(), expand, 'flux', axis=1)[0, :, 0]
    fine_y = (np.arange(32*expand)+0.5)/expand - 0.5
    assert np.sum(fine) == pytest.approx(np.sum(profile), rel=1e-3)
    assert np.sum(fine*fine_y)/np.sum(fine) == pytest.approx(10.3, abs=0.01)


@pytest.mark.skipif(importlib.util.find_spec('pywt') is None,
                    reason='PyWavelets is not installed')
@pytest.mark.parametrize('ny', [11, 60])
@pytest.mark.parametrize('method', [optspex.profile_wavelet,
                                    optspex.profile_wavelet2D])
def test_wavelet_profiles_are_normalized(method, ny):
    """The wavelet profiles should be finite and normalized."""
    y = np.arange(ny)[:, np.newaxis]
    data = np.exp(-0.5*((y-ny//2)/2)**2)*np.ones((1, 200))
    profile = method(data, np.zeros(data.shape, dtype=bool), 'bior5.5', 3)
    np.testing.assert_allclose(np.sum(profile, axis=0), 1.)


@pytest.mark.parametrize('spec_hw, expected', [
    ([10, 14, 2], [10, 12, 14]), ([10, 15, 2], [10, 12, 14]),
    ([0.1, 0.3, 0.1], [0.1, 0.2, 0.3])])
def test_aperture_list_does_not_exceed_stop(spec_hw, expected):
    """Aperture lists should include stop but never go past it."""
    meta = S3MetaClass(photometry=False, spec_hw=spec_hw, bg_hw=5, expand=1)
    meta.setup_aperture_radii()
    np.testing.assert_allclose(meta.spec_hw_range, expected)
