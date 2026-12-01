"""Numerical regression tests requiring neither VMEC nor network access."""

from functools import partial
import re

import numpy as np
import pytest

from qic import Qic
from qic.to_vmec_fast import _to_Fourier_fast
from qic.util import to_Fourier


@pytest.mark.parametrize('order', ['r1', 'r2', 'r3'])
@pytest.mark.parametrize('asymmetric', [False, True])
def test_surface_matches_reference(order, asymmetric):
    q = Qic.from_paper('r1 section 5.1', nphi=31, order=order,
                       sigma0=0.15 if asymmetric else 0)
    theta = np.array([0, .3, 1.4, 3.2, 5.9])
    phi = np.linspace(-.1, 2 * np.pi / q.nfp + .1, 23)
    for r in [0, .015, .07]:
        reference = q.Frenet_to_cylindrical(r, theta=theta, phi=phi, parallel=False)
        actual = q.Frenet_to_cylindrical_fast(r, theta=theta, phi=phi)
        for result, expected in zip(actual, reference):
            np.testing.assert_allclose(result, expected, atol=3e-12, rtol=3e-12)


def test_half_helicity_and_fallback():
    # Rotate a smooth frame by half a turn per field period to exercise a
    # signed antiperiodic frame independently of the online database.
    q = Qic.from_paper('r1 section 5.1', nphi=51, order='r2')
    q.flag_half = True
    angle = q.phi * q.nfp / 2
    c, s = np.cos(angle), np.sin(angle)
    for component in ['R', 'phi', 'z']:
        normal = getattr(q, f'normal_{component}_spline')(q.phi)
        binormal = getattr(q, f'binormal_{component}_spline')(q.phi)
        setattr(q, f'normal_{component}_spline', q.convert_to_spline(
            normal * c + binormal * s, half_period=True))
        setattr(q, f'binormal_{component}_spline', q.convert_to_spline(
            binormal * c - normal * s, half_period=True))
    for suffix in ['1c', '1s', '20', '2c', '2s']:
        x, y = getattr(q, f'X{suffix}_untwisted'), getattr(q, f'Y{suffix}_untwisted')
        setattr(q, f'X{suffix}_untwisted', x * c + y * s)
        setattr(q, f'Y{suffix}_untwisted', y * c - x * s)
    theta = np.array([.3, 1.1, 4.7])
    period = 2 * np.pi / q.nfp
    phi = np.array([-.02, 0, .01, period - .02, period + .01, 2 * np.pi - .01])
    reference = q.Frenet_to_cylindrical(.02, theta=theta, phi=phi, parallel=False)
    for maxiter in [0, 12]:
        actual = q.Frenet_to_cylindrical_fast(.02, theta=theta, phi=phi, maxiter=maxiter)
        for result, expected in zip(actual, reference):
            np.testing.assert_allclose(result, expected, atol=3e-12, rtol=3e-12)


def test_callable_frame_and_resolution():
    q = Qic.from_paper('r1 section 5.1', nphi=31)
    original = q.normal_phi_spline
    q.normal_phi_spline = lambda phi: original(phi)
    reference = q.Frenet_to_cylindrical(.04, ntheta=7, nphi=24, parallel=False)
    actual = q.Frenet_to_cylindrical_fast(.04, ntheta=7, nphi=24)
    for result, expected in zip(actual, reference):
        assert result.shape == (7, 24)
        np.testing.assert_allclose(result, expected, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize('shape', [(8, 10), (9, 11), (20, 31)])
@pytest.mark.parametrize('lasym', [False, True])
def test_fft_conventions(shape, lasym):
    rng = np.random.default_rng(42)
    R, Z = rng.normal(size=(2,) + shape)
    # Include aliased modes and Nyquist modes to match legacy behavior.
    args = (R, Z, 3, shape[0] + 1, shape[1], lasym)
    for actual, expected in zip(_to_Fourier_fast(*args), to_Fourier(*args)):
        np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=2e-14)


@pytest.mark.parametrize('asymmetric', [False, True])
def test_vmec_file_and_attributes(tmp_path, asymmetric):
    q = Qic.from_paper('r1 section 5.1', nphi=31, order='r3',
                       sigma0=.15 if asymmetric else 0)
    q.Frenet_to_cylindrical = partial(q.Frenet_to_cylindrical, parallel=False)
    # Include optional namelist settings as well as forced asymmetric output
    # so the readable writer is checked against every conditional section.
    params = {'ntor': 9, 'mpol': 4, 'lasym': True, 'lbsubs': True,
              'pre_niter': 3, 'delt': .8, 'precon_thresh': 1e-25}
    original_params = dict(params)
    reference, actual = tmp_path / 'input.reference', tmp_path / 'input.fast'
    q.to_vmec(reference, r=.03, params=dict(params), ntheta=12, B_scale=1.2,
              extra_comments='regression')
    coefficients = [np.copy(getattr(q, key)) for key in ['RBC', 'RBS', 'ZBC', 'ZBS']]
    q.to_vmec_fast(actual, r=.03, params=params, ntheta=12, B_scale=1.2,
                   extra_comments='regression')
    assert params == original_params
    for key, expected in zip(['RBC', 'RBS', 'ZBC', 'ZBS'], coefficients):
        np.testing.assert_allclose(getattr(q, key), expected, atol=3e-12, rtol=3e-12)

    def parse(path):
        settings, modes = [], {}
        pattern = r'([RZ][BCS]{2})\(([-\d]+),(\d+)\)\s*=\s*([+\-\d.eE]+)'
        for line in path.read_text().splitlines():
            if line.startswith('!'):
                continue
            matches = re.findall(pattern, line)
            if matches:
                modes.update({(key, int(n), int(m)): float(value)
                              for key, n, m, value in matches})
            else:
                settings.append(line)
        return settings, modes

    settings, modes = parse(reference)
    fast_settings, fast_modes = parse(actual)
    assert settings == fast_settings
    for key in modes.keys() | fast_modes.keys():
        assert fast_modes.get(key, 0) == pytest.approx(modes.get(key, 0), abs=3e-12)
    # Default params must also work and a new radius must rebuild the surface.
    q.to_vmec_fast(actual, r=.01, params=params, ntheta=12)
    assert not np.allclose(q.RBC, coefficients[0])
    q.to_vmec_fast(actual, r=.01, ntheta=12)
    assert actual.read_text().endswith('/\n')


def test_invalid_grids_and_tolerance():
    q = Qic.from_paper('r1 section 5.1', nphi=31)
    for kwargs in [{'theta': []}, {'phi': [np.nan]}, {'tol': 0}]:
        with pytest.raises(ValueError):
            q.Frenet_to_cylindrical_fast(.01, **kwargs)
