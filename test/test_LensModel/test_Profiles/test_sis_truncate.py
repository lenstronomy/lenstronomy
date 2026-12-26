__author__ = "sibirrer"

from lenstronomy.LensModel.Profiles.sis_truncate import SIS_truncate

import numpy as np
import numpy.testing as npt
import pytest


class TestSIS_truncate(object):
    """Tests the Gaussian methods."""

    def setup_method(self):
        self.SIS = SIS_truncate()

    def test_function(self):
        x = 1
        y = 0
        phi_E = 1.0
        r_trunc = 2
        values = self.SIS.function(x, y, phi_E, r_trunc)
        assert values == 1
        x = np.array([0])
        y = np.array([0])
        phi_E = 1.0
        values = self.SIS.function(x, y, phi_E, r_trunc)
        assert values[0] == 0

        x = np.array([2, 3, 4])
        y = np.array([1, 1, 1])
        values = self.SIS.function(x, y, phi_E, r_trunc)
        npt.assert_almost_equal(values[0], 2.2221359549995796, decimal=9)
        npt.assert_almost_equal(values[1], 2.8245553203367586, decimal=9)
        assert values[2] == 3

    def test_derivatives(self):
        x = 1
        y = 2
        phi_E = 1.0
        r_trunc = 2
        f_x, f_y = self.SIS.derivatives(x, y, phi_E, r_trunc)
        npt.assert_almost_equal(f_x, 0.39442719099991586, decimal=9)
        npt.assert_almost_equal(f_y, 0.78885438199983171, decimal=9)
        x = np.array([0])
        y = np.array([0])
        f_x, f_y = self.SIS.derivatives(x, y, phi_E, r_trunc)
        assert f_x[0] == 0
        assert f_y[0] == 0

        x = np.array([1, 3, 4])
        y = np.array([2, 1, 1])
        values = self.SIS.derivatives(x, y, phi_E, r_trunc)
        npt.assert_almost_equal(values[0][0], 0.39442719099991586, decimal=9)
        npt.assert_almost_equal(values[1][0], 0.78885438199983171, decimal=9)
        npt.assert_almost_equal(values[0][1], 0.39736659610102748, decimal=9)
        npt.assert_almost_equal(values[1][1], 0.13245553203367583, decimal=9)

    def test_hessian(self):
        x = 1
        y = 0
        phi_E = 1.0
        r_trunc = 2
        f_xx, f_xy, f_yx, f_yy = self.SIS.hessian(x, y, phi_E, r_trunc)
        assert f_xx == 0
        assert f_yy == 1
        assert f_xy == 0
        npt.assert_almost_equal(f_xy, f_yx, decimal=8)
        x = np.array([1, 3, 4])
        y = np.array([2, 1, 1])
        values = self.SIS.hessian(x, y, phi_E, r_trunc)
        npt.assert_almost_equal(values[0][0], 0.21554175279993265, decimal=9)
        npt.assert_almost_equal(values[3][0], -0.3211145618000168, decimal=9)
        npt.assert_almost_equal(values[1][0], -0.3577708763999663, decimal=9)
        npt.assert_almost_equal(values[0][1], -0.43675444679663239, decimal=9)
        npt.assert_almost_equal(values[3][1], 0.06920997883030823, decimal=9)
        npt.assert_almost_equal(values[1][1], -0.18973665961010272, decimal=9)

    def test_hessian_shifted_center(self):
        # one point in each of the three radial regimes
        x = np.array([0.5, 1.2, 3.0])
        y = np.array([0.3, 0.6, 1.0])
        center_x, center_y = 1.0, -1.0
        hessian = self.SIS.hessian(x, y, theta_E=1.0, r_trunc=1.0)
        hessian_shifted = self.SIS.hessian(
            x + center_x,
            y + center_y,
            theta_E=1.0,
            r_trunc=1.0,
            center_x=center_x,
            center_y=center_y,
        )
        npt.assert_allclose(hessian_shifted, hessian, atol=1e-10)

    def test_truncation_boundaries(self):
        r = np.array([1.0, 2.0])
        zeros = np.zeros_like(r)
        values = self.SIS.function(r, zeros, theta_E=1.0, r_trunc=1.0)
        npt.assert_allclose(values, [1.0, 1.5])
        f_xx, _, _, _ = self.SIS.hessian(r, zeros, theta_E=1.0, r_trunc=1.0)
        npt.assert_allclose(f_xx, [-1.0, 0.0])


if __name__ == "__main__":
    pytest.main()
