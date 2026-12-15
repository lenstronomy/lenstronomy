from lenstronomy.LightModel.Profiles.linear import Linear, LinearEllipse
import numpy as np
import numpy.testing as npt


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

    def test_function_scalar_input(self):
        # a single point used to raise a TypeError on the f[f < 0] = 0 clamp
        x, y = 0.5, 0.2
        amp, k = 1, -0.3
        flux = self.linear.function(x, y, amp=amp, k=k)
        npt.assert_almost_equal(flux, amp + k * np.hypot(x, y), decimal=8)

    def test_function_zero_amp(self):
        # used to raise ZeroDivisionError on k / amp
        x = np.array([0, 1, 2])
        y = np.zeros_like(x)
        flux = self.linear.function(x, y, amp=0, k=-0.5)
        npt.assert_almost_equal(flux, np.array([0, 0, 0]), decimal=8)
        npt.assert_almost_equal(self.linear.total_flux(0, -0.5), 0, decimal=8)

    def test_total_flux(self):
        amp = 1
        k = 1
        total_flux = self.linear.total_flux(amp, k, center_x=0, center_y=0)
        total_flux_ellipse = self.ellipse.total_flux(amp, k, center_x=0, center_y=0)
        npt.assert_almost_equal(total_flux_ellipse, total_flux, decimal=6)

    def test_total_flux_matches_numerical_integral(self):
        # the profile is amp + k*r, cut off where that reaches zero at r = amp/|k|
        for amp, k in [(1, -0.5), (2, -1), (3, -2)]:
            r_max = amp / abs(k)
            total_flux = self.linear.total_flux(amp, k)
            npt.assert_almost_equal(total_flux, np.pi * amp**3 / (3 * k**2), decimal=10)
            npt.assert_almost_equal(
                self.ellipse.total_flux(amp, k, e1=0, e2=0), total_flux, decimal=6
            )

            n = 2001
            extent = 1.1 * r_max
            x = np.linspace(-extent, extent, n)
            dx = x[1] - x[0]
            xx, yy = np.meshgrid(x, x)
            flux_grid = self.linear.function(xx, yy, amp=amp, k=k)
            npt.assert_almost_equal(
                flux_grid.sum() * dx**2, total_flux, decimal=2
            )

    def test_total_flux_diverges_without_cutoff(self):
        # k >= 0 leaves the profile growing outward, so the flux is infinite
        assert np.isinf(self.linear.total_flux(1, 1))
        assert np.isinf(self.linear.total_flux(1, 0))
