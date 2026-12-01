"""Numerical regression tests requiring neither VMEC nor network access."""

from functools import partial
import re

import numpy as np
import pytest

from qic import Qic
from qic.Frenet_to_cylindrical_fast import _wrap_angle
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


def test_local_components_match_cartesian_geometry():
    """The simplification must hold in every quadrant, not only for A > 0."""
    rng = np.random.default_rng(42)
    phi0, target = rng.uniform(-6 * np.pi, 6 * np.pi, size=(2, 10000))
    a, b = rng.normal(size=(2, phi0.size))
    # Include the axes and both sides of atan2's cut at negative A.
    a[:6] = [1, -1, 0, 0, -1, -1]
    b[:6] = [0, 0, 1, -1, 1e-15, -1e-15]
    x = a * np.cos(phi0) - b * np.sin(phi0)
    y = a * np.sin(phi0) + b * np.cos(phi0)
    cartesian_residual = _wrap_angle(np.arctan2(y, x) - target)
    local_residual = _wrap_angle(phi0 - target + np.arctan2(b, a))
    np.testing.assert_allclose(_wrap_angle(local_residual - cartesian_residual),
                               0, atol=2e-14, rtol=0)
    np.testing.assert_allclose(np.hypot(a, b), np.hypot(x, y), atol=2e-15, rtol=2e-15)


@pytest.mark.parametrize('maxiter', [0, 12])
def test_angle_seams_and_multiple_turns(maxiter):
    q = Qic.from_paper('r1 section 5.1', nphi=31)
    # Exercise Cartesian's +/-pi cut, full turns, and field-period boundaries.
    centers = np.array([-6 * np.pi, -np.pi, 0, 2 * np.pi / q.nfp,
                        np.pi, 2 * np.pi, 6 * np.pi])
    phi = (centers[:, None] + [-1e-10, 0, 1e-10]).ravel()
    principal_phi = _wrap_angle(phi)
    theta = [.3, 1.3, 4.7]
    reference = q.Frenet_to_cylindrical(.04, theta=theta, phi=principal_phi, parallel=False)
    actual = q.Frenet_to_cylindrical_fast(.04, theta=theta, phi=phi, maxiter=maxiter)
    np.testing.assert_allclose(actual[:2], reference[:2], atol=3e-12, rtol=3e-12)
    # phi0 itself follows the caller's turn; compare its offset from the target.
    np.testing.assert_allclose(actual[2] - phi, reference[2] - principal_phi,
                               atol=3e-12, rtol=3e-12)


def _circular_axis():
    """Exact circular-axis frame, with X=r*cos(theta) and Y=r*sin(theta)."""
    q = Qic.from_paper('r1 section 5.1', nfp=1, nphi=31)
    for name, value in [
        ('R0_func', 1.), ('Z0_func', 0.),
        ('normal_R_spline', -1.), ('normal_phi_spline', 0.), ('normal_z_spline', 0.),
        ('binormal_R_spline', 0.), ('binormal_phi_spline', 0.), ('binormal_z_spline', 1.),
        ('tangent_R_spline', 0.), ('tangent_phi_spline', 1.), ('tangent_z_spline', 0.),
    ]:
        setattr(q, name, q.convert_to_spline(np.full(q.nphi, value)))
    q.X1c_untwisted = np.ones(q.nphi)
    q.X1s_untwisted = q.Y1c_untwisted = np.zeros(q.nphi)
    q.Y1s_untwisted = np.ones(q.nphi)
    return q


def test_near_cylindrical_axis_has_valid_geometry():
    q = _circular_axis()
    r = 1 - 1e-12
    R, Z, phi0 = q.Frenet_to_cylindrical_fast(r, theta=[0.], phi=[0.])
    np.testing.assert_allclose(R, 1 - r, atol=5e-16, rtol=0)
    np.testing.assert_allclose(Z, 0, atol=1e-16)
    np.testing.assert_allclose(phi0, 0, atol=1e-16)


@pytest.mark.parametrize('r, message', [(1., 'undefined toroidal angle'),
                                       (2., 'angular branch cut')])
def test_singular_and_opposite_ray_are_rejected(r, message):
    q = _circular_axis()
    # At r=1, theta=0 the surface reaches R=0. At r=2 it is opposite the
    # target for every phi0 in the reference bracket; Brent can mistake the
    # +/-pi residual jump for a root, although the actual angle is pi away.
    with pytest.raises(RuntimeError, match=message):
        q.Frenet_to_cylindrical_fast(r, theta=[0.], phi=[0.])


@pytest.mark.parametrize('r', [1., 2.])
def test_original_conversion_rejects_invalid_angle(r):
    q = _circular_axis()
    with pytest.raises(RuntimeError):
        q.Frenet_to_cylindrical(r, theta=[0.], phi=[0.], parallel=False)


def test_original_conversion_handles_multiple_turns():
    q = Qic.from_paper('r1 section 5.1', nphi=31)
    phi = np.array([-6 * np.pi - .01, -np.pi, .01, np.pi, 6 * np.pi + .01])
    kwargs = {'theta': [.3, 1.3, 4.7], 'parallel': False}
    reference = q.Frenet_to_cylindrical_reference(.04, phi=_wrap_angle(phi), **kwargs)
    actual = q.Frenet_to_cylindrical(.04, phi=phi, **kwargs)
    np.testing.assert_allclose(actual[:2], reference[:2], atol=3e-12, rtol=3e-12)
    np.testing.assert_allclose(actual[2] - phi, reference[2] - _wrap_angle(phi),
                               atol=3e-12, rtol=3e-12)


def test_reference_keeps_original_branch_cut_failure():
    q = _circular_axis()
    R, Z, phi0 = q.Frenet_to_cylindrical_reference(2., theta=[0.], phi=[0.], parallel=False)
    # This point is at azimuth pi, although the old solver claims a root near
    # phi0=0 for target zero. The archived reference deliberately preserves it.
    assert R[0, 0] == pytest.approx(1.)
    assert abs(phi0[0, 0]) < 1e-12
    assert np.cos(phi0[0, 0] + np.pi) < 0
