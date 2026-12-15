from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.LightModel.Profiles.linear import Linear, LinearEllipse
import lenstronomy.Util.util as util
import numpy as np
import numpy.testing as npt
import pytest


class TestLinear(object):
    def setup_method(self):
        self.linear = Linear()
        self.ellipse = LinearEllipse()

    def test_function(self):
        amp = 1
        k = 1
        x = np.array([0, 1])
        y = np.array([0, 0])
        flux_true = np.array([amp, amp + k])
        flux = self.linear.function(x, y, amp=amp, k=k)
        flux_ellipse = self.ellipse.function(x, y, amp=amp, k=k, e1=0, e2=0)
        npt.assert_almost_equal(flux_ellipse, flux, decimal=6)
        npt.assert_almost_equal(flux, flux_true, decimal=5)

    def test_relative_slope(self):
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.zeros(4)
        flux_true = np.array([2.0, 1.0, 0.0, 0.0])
        flux = self.linear.function(x, y, amp=2, k=-0.5)
        flux_ellipse = self.ellipse.function(x, y, amp=2, k=-0.5, e1=0, e2=0)
        npt.assert_almost_equal(flux, flux_true, decimal=8)
        npt.assert_almost_equal(flux_ellipse, flux_true, decimal=8)

    def test_scalar_and_zero_amp(self):
        flux = self.linear.function(0.3, 0.4, amp=2, k=-0.5)
        npt.assert_almost_equal(flux, 1.5, decimal=8)
        flux = self.linear.function(3.0, 4.0, amp=2, k=-0.5)
        npt.assert_almost_equal(flux, 0, decimal=8)
        x, y = np.array([0.0, 1.0]), np.zeros(2)
        npt.assert_array_equal(self.linear.function(x, y, amp=0, k=-0.5), np.zeros(2))

    @pytest.mark.parametrize(
        "profile, kwargs",
        [("LINEAR", {}), ("LINEAR_ELLIPSE", {"e1": 0.1, "e2": -0.2})],
    )
    def test_linear_in_amp(self, profile, kwargs):
        # the linear solver scales the amp=1 response
        light_model = LightModel([profile])
        x, y = util.make_grid(num_pix=20, delta_pix=0.2)
        kwargs = {"k": -0.7, **kwargs}
        flux = light_model.surface_brightness(x, y, [{"amp": 3.0, **kwargs}])
        response, n = light_model.functions_split(x, y, [{"amp": 1.0, **kwargs}])
        assert n == 1
        npt.assert_almost_equal(flux, 3 * response[0], decimal=8)

    @pytest.mark.parametrize("amp, k", [(1, -0.5), (2, -1), (3, -0.8)])
    def test_total_flux(self, amp, k):
        delta_pix = 0.02
        x, y = util.make_grid(num_pix=300, delta_pix=delta_pix)
        e1, e2 = 0.1, -0.2

        flux = self.linear.total_flux(amp, k)
        flux_grid = np.sum(self.linear.function(x, y, amp, k)) * delta_pix**2
        npt.assert_allclose(flux, flux_grid, rtol=1e-3)

        flux_ellipse = self.ellipse.total_flux(amp, k, e1=e1, e2=e2)
        flux_grid = np.sum(self.ellipse.function(x, y, amp, k, e1, e2)) * delta_pix**2
        npt.assert_allclose(flux_ellipse, flux_grid, rtol=1e-3)

    @pytest.mark.parametrize("k", [0, 1])
    def test_total_flux_not_finite(self, k):
        assert self.linear.total_flux(amp=1, k=k) == np.inf
        assert self.ellipse.total_flux(amp=1, k=k) == np.inf
