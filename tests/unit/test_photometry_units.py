"""Focused tests of the Stage 3 aperture photometry with synthetic images."""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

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
