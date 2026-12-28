__author__ = "sibirrer"

from lenstronomy.LensModel.Profiles.shapelet_pot_polar import PolarShapelets

import numpy as np
import numpy.testing as npt
import pytest


class TestCartShapelets(object):
    """Tests the Gaussian methods."""

    def setup_method(self):
        self.polarShapelets = PolarShapelets()

    def test_function(self):
        x = np.array([1])
        y = np.array([2])
        beta = 1.0
        coeffs = (1.0, 1.0)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values[0], -0.046311501189135587, decimal=8)

        x = 1.0
        y = 2.0
        beta = 1.0
        coeffs = (1.0, 1.0)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values, -0.046311501189135587, decimal=8)

        x = np.array([0])
        y = np.array([0])
        beta = 1.0
        coeffs = (0, 1.0)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values[0], 0, decimal=8)

        coeffs = (1, 1.0, 0, 0, 1, 1)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values[0], 0, decimal=8)

        coeffs = (1, 1.0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values[0], 0, decimal=8)

        coeffs = (0.0, 0.0, 0, 0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        values = self.polarShapelets.function(x, y, coeffs, beta)
        npt.assert_almost_equal(values[0], 0, decimal=8)

    def test_derivatives(self):
        """

        :return:
        """
        beta = 1.0
        coeffs = [1, 0, 0, 1.0, 0, 0, 0, 0]
        kwargs_lens1 = {"coeffs": coeffs, "beta": beta}

        x1 = 1.0
        y1 = 2.0
        f_x1, f_y1 = self.polarShapelets.derivatives(x1, y1, **kwargs_lens1)
        x2 = np.array([1.0])
        y2 = np.array([2.0])
        f_x2, f_y2 = self.polarShapelets.derivatives(x2, y2, **kwargs_lens1)
        assert f_x1 == f_x2[0]
        npt.assert_almost_equal(f_x1, -0.046311501189135601, decimal=8)
        npt.assert_almost_equal(f_y1, -0.092623002378271174, decimal=8)

        x3 = np.array([1.0, 0])
        y3 = np.array([2.0, 0])
        f_x3, f_y3 = self.polarShapelets.derivatives(x3, y3, **kwargs_lens1)
        assert f_x1 == f_x3[0]

    def test_derivatives_numerical(self):
        # the deflection must be the gradient of the potential
        x = np.array([1.0, 0.3, -0.7])
        y = np.array([0.5, -0.8, 1.2])
        kwargs = {"coeffs": [0.3, -0.2, 0.5, 0.1, 0.4, -0.6], "beta": 1.3}
        h = 1e-5
        f = self.polarShapelets.function

        f_x, f_y = self.polarShapelets.derivatives(x, y, **kwargs)
        f_x_num = (f(x + h, y, **kwargs) - f(x - h, y, **kwargs)) / (2 * h)
        f_y_num = (f(x, y + h, **kwargs) - f(x, y - h, **kwargs)) / (2 * h)

        npt.assert_almost_equal(f_x, f_x_num, decimal=6)
        npt.assert_almost_equal(f_y, f_y_num, decimal=6)

    def test_hessian_numerical(self):
        # the Hessian must be the gradient of the deflection
        x = np.array([1.0, 0.3, -0.7])
        y = np.array([0.5, -0.8, 1.2])
        kwargs = {"coeffs": [0.3, -0.2, 0.5, 0.1, 0.4, -0.6], "beta": 1.3}
        h = 1e-5
        alpha = self.polarShapelets.derivatives

        f_xx, f_xy, f_yx, f_yy = self.polarShapelets.hessian(x, y, **kwargs)

        f_xx_num = (alpha(x + h, y, **kwargs)[0] - alpha(x - h, y, **kwargs)[0]) / (
            2 * h
        )

        f_xy_num = (alpha(x, y + h, **kwargs)[0] - alpha(x, y - h, **kwargs)[0]) / (
            2 * h
        )

        f_yy_num = (alpha(x, y + h, **kwargs)[1] - alpha(x, y - h, **kwargs)[1]) / (
            2 * h
        )

        npt.assert_almost_equal(f_xx, f_xx_num, decimal=6)
        npt.assert_almost_equal(f_xy, f_xy_num, decimal=6)
        npt.assert_almost_equal(f_yx, f_xy, decimal=8)
        npt.assert_almost_equal(f_yy, f_yy_num, decimal=6)

    def test_hessian(self):
        beta = 1.0
        coeffs = [1, 1, 0, 1.0, 0, 0, 0, 0]
        kwargs_lens1 = {"coeffs": coeffs, "beta": beta}

        x1 = np.array([1.0, 2])
        y1 = np.array([1, 1])
        f_xx, f_xy, f_yx, f_yy = self.polarShapelets.hessian(x1, y1, **kwargs_lens1)
        npt.assert_almost_equal(f_xx[0], 0.0, decimal=8)
        npt.assert_almost_equal(f_yy[0], 0.41510749742059466, decimal=8)
        npt.assert_almost_equal(f_xy[0], 0.20755374871029739, decimal=8)
        npt.assert_almost_equal(f_xy, f_yx, decimal=8)


if __name__ == "__main__":
    pytest.main()
