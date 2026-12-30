"""Focused tests of the Stage 3 spectral reduction with synthetic data."""
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from eureka.S3_data_reduction import wfc3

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
