"""Focused tests of the Stage 3 aperture photometry with synthetic images."""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
from photutils.aperture import EllipticalAperture

from eureka.lib import apphot
from eureka.S3_data_reduction import nircam

CENTER = 50


def _image(background=20., flux=1e5, width=3., ny=101, nx=101):
    """Make a star at the center of an image with a uniform background."""
    y, x = np.mgrid[:ny, :nx]
    star = np.exp(-0.5*((y-ny//2)**2+(x-nx//2)**2)/width**2)
    return flux*star/star.sum() + background


def _dataset(flux, err):
    """Wrap a stack of images in a Stage 3 photometry Dataset."""
    ntime, ny, nx = flux.shape
    dims = ('time', 'y', 'x')
    data = xr.Dataset({'flux': (dims, flux.copy()), 'err': (dims, err),
                       'mask': (dims, np.zeros(flux.shape, dtype=bool)),
                       'medflux': (dims[1:], np.median(flux, axis=0))})
    for key in ['aplev', 'aperr', 'nappix', 'skylev', 'skyerr', 'nskypix',
                'nskyideal', 'status', 'betaper']:
        data[key] = (['time'], np.zeros(ntime))
    data['centroid_x'] = (['time'], np.full(ntime, float(nx//2)))
    data['centroid_y'] = (['time'], np.full(ntime, float(ny//2)))
    return data


def _meta(**kwargs):
    """Set the photometry parameters."""
    values = dict(moving_centroid=False, expand=1, photap=12, skyin=16,
                  skyout=24, aperture_shape='circle', minskyfrac=0.1,
                  skip_apphot_bg=False, bg_method='mean', betahw=None,
                  photap_b=None, photap_theta=0, aperture_edge='center')
    values.update(kwargs)
    return SimpleNamespace(**values)


@pytest.mark.parametrize('shape', ['circle', 'hexagon'])
def test_poet_sky_annulus_excludes_pixels_outside_skyout(shape):
    """Only pixels between skyin and skyout should set the sky level."""
    image = _image()
    y, x = np.mgrid[:101, :101]
    image[np.hypot(y-CENTER, x-CENTER) > 24.5] += 1000.
    data = apphot.apphot(_dataset(image[None], np.ones((1, 101, 101))),
                         _meta(aperture_shape=shape), 0)
    assert data.skylev.values[0] == pytest.approx(20., abs=0.1)
    assert data.aplev.values[0] == pytest.approx(1e5, rel=2e-3)


@pytest.mark.parametrize('method', ['median', 'meanerr'])
@pytest.mark.parametrize('ny', [101, 160])
def test_oneoverf_correction_removes_background_once(method, ny):
    """A uniform background should be zero across all rows after 1/f."""
    image = _image(background=50., flux=1e6, ny=ny, nx=2048)[None]
    data = _dataset(image, np.ones(image.shape))
    meta = SimpleNamespace(xwindow=[0, 2048], oneoverf_corr=method,
                           oneoverf_dist=100, verbose=False)
    log = SimpleNamespace(writelog=lambda *args, **kwargs: None)
    data = nircam.do_oneoverf_corr(data, meta, 0, 1024, log)
    np.testing.assert_allclose(data.flux.values[0, :, :900], 0, atol=1e-6)


@pytest.mark.parametrize('method', ['poet', 'photutils', 'optimal'])
def test_photometry_errors_match_scatter(method):
    """Reported errors should include the error on the total sky flux."""
    rng = np.random.default_rng(42)
    ntime, sigma = 400, 5.
    flux = _image() + rng.normal(0, sigma, (ntime, 101, 101))
    data = _dataset(flux, np.full(flux.shape, sigma))
    data['medflux'].values = _image(background=0.)
    meta = _meta(photap=10, skyin=12, skyout=14)
    profile = None
    for i in range(ntime):
        if method == 'poet':
            data = apphot.apphot(data, meta, i)
        elif method == 'photutils':
            data = apphot.photutils_apphot(data, meta, i)
        else:
            data, profile = apphot.optphot(data, meta, i, profile)
    scatter = np.std(data.aplev.values, ddof=1)
    assert np.median(data.aperr.values) == pytest.approx(scatter, rel=0.12)


def test_optimal_rectangular_sky_annulus_uses_half_widths():
    """The optimal and photutils methods should use the same sky region."""
    image = _image(width=4.)[None]
    meta = dict(aperture_shape='rectangle', photap=14, photap_b=14)
    data = _dataset(image, np.ones(image.shape))
    reference = apphot.photutils_apphot(data.copy(deep=True), _meta(**meta),
                                        0)
    result, _ = apphot.optphot(data, _meta(**meta), 0, None)
    assert result.nskypix.values[0] == reference.nskypix.values[0]
    assert result.skylev.values[0] == pytest.approx(20., abs=0.1)


@pytest.mark.parametrize('theta', [0, 30, 45, 90])
def test_exact_weights_of_rotated_ellipse(theta):
    """Exact pixel weights should agree with photutils for any rotation."""
    y, x = np.mgrid[:41, :41]
    weights = np.vectorize(lambda xpx, ypx: apphot.circle_overlap(
        xpx, ypx, [20, 20], 12, 6, theta))(x, y)
    aperture = EllipticalAperture((20, 20), 12, 6, theta=np.deg2rad(theta))
    expected = aperture.to_mask(method='exact').to_image((41, 41))
    np.testing.assert_allclose(weights, expected, atol=2e-3)


def test_poet_noise_pixel_aperture_adds_photap_once():
    """The aperture radius should be photap + sqrt(beta) without mutating."""
    image = _image(background=20.)
    original = image.copy()
    sub = image[CENTER-20:CENTER+21, CENTER-20:CENTER+21] - 20.
    beta = np.sum(sub)**2/np.sum(sub**2)
    data = apphot.apphot(_dataset(image[None], np.ones((1, 101, 101))),
                         _meta(photap=5, betahw=20, skyin=35, skyout=45), 0)
    assert data.betaper.values[0] == pytest.approx(5+np.sqrt(beta), rel=1e-3)
    np.testing.assert_array_equal(data.flux.values[0], original)
