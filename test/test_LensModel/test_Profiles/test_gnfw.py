__author__ = "sibirrer"


from lenstronomy.LensModel.Profiles.nfw import NFW
from lenstronomy.LensModel.Profiles.gnfw import GNFW

import numpy as np
import numpy.testing as npt
import pytest


class TestGNFW(object):
    """This class tests the generalized NFW profile."""

    def setup_method(self):
        self.nfw = NFW()
        self.gnfw = GNFW()
        self.gnfw_trapezoidal = GNFW(trapezoidal_integration=True)

    def test_function(self):
        """Tests `GNFW.function()`"""
        x = 1.5
        y = 2
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        values_nfw = self.nfw.function(x, y, Rs, alpha_Rs_nfw)

        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        values_gnfw = self.gnfw.function(x, y, Rs, alpha_Rs, gamma_in)
        npt.assert_almost_equal(values_nfw, values_gnfw, decimal=3)

        values_gnfw_trapezoidal = self.gnfw_trapezoidal.function(
            x, y, Rs, alpha_Rs, gamma_in
        )
        npt.assert_almost_equal(values_nfw, values_gnfw_trapezoidal, decimal=4)

        # test for array of values
        x = np.linspace(0.5, 10, 10)
        y = np.ones_like(x)

        values_nfw = self.nfw.function(x, y, Rs, alpha_Rs_nfw)
        values_gnfw = self.gnfw.function(x, y, Rs, alpha_Rs, gamma_in)
        npt.assert_almost_equal(values_nfw, values_gnfw, decimal=4)

        # test for really small Rs
        Rs = 0.00000001
        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        values_nfw = self.nfw.function(x, y, Rs, alpha_Rs_nfw)
        values_gnfw = self.gnfw.function(x, y, Rs, alpha_Rs, gamma_in)
        npt.assert_almost_equal(values_nfw, values_gnfw, decimal=10)

    def test_derivatives(self):
        """Tests `GNFW.derivatives()`"""
        x = np.array([1.5])
        y = np.array([2])
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        f_x_nfw, f_y_nfw = self.nfw.derivatives(x, y, Rs, alpha_Rs_nfw)

        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        f_x_gnfw, f_y_gnfw = self.gnfw.derivatives(x, y, Rs, alpha_Rs, gamma_in)

        npt.assert_almost_equal(f_x_nfw, f_x_gnfw, decimal=8)
        npt.assert_almost_equal(f_y_nfw, f_y_gnfw, decimal=8)

        f_x_gnfwt, f_y_gnfwt = self.gnfw_trapezoidal.derivatives(
            x, y, Rs, alpha_Rs, gamma_in
        )
        npt.assert_almost_equal(f_x_nfw, f_x_gnfwt, decimal=4)
        npt.assert_almost_equal(f_y_nfw, f_y_gnfwt, decimal=4)

        # test for really small Rs
        Rs = 0.00000001
        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        f_x_nfw, f_y_nfw = self.nfw.derivatives(x, y, Rs, alpha_Rs_nfw)
        f_x_gnfw, f_y_gnfw = self.gnfw.derivatives(x, y, Rs, alpha_Rs, gamma_in)
        npt.assert_almost_equal(f_x_nfw, f_x_gnfw, decimal=5)
        npt.assert_almost_equal(f_y_nfw, f_y_gnfw, decimal=5)

    def test_hessian(self):
        """Tests `GNFW.hessian()`"""
        x = np.linspace(0.5, 10, 10)
        y = x * 0.0
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        f_xx_nfw, f_xy_nfw, _, f_yy_nfw = self.nfw.hessian(x, y, Rs, alpha_Rs_nfw)

        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        f_xx_gnfw, f_xy_gnfw, _, f_yy_gnfw = self.gnfw.hessian(
            x, y, Rs, alpha_Rs, gamma_in
        )

        npt.assert_almost_equal(f_xx_nfw, f_xx_gnfw, decimal=8)
        npt.assert_almost_equal(f_yy_nfw, f_yy_gnfw, decimal=8)
        npt.assert_almost_equal(f_xy_nfw, f_xy_gnfw, decimal=8)

        f_xx_gnfwt, f_xy_gnfwt, _, f_yy_gnfwt = self.gnfw_trapezoidal.hessian(
            x, y, Rs, alpha_Rs, gamma_in
        )
        npt.assert_almost_equal(f_xx_nfw, f_xx_gnfwt, decimal=4)
        npt.assert_almost_equal(f_yy_nfw, f_yy_gnfwt, decimal=4)
        npt.assert_almost_equal(f_xy_nfw, f_xy_gnfwt, decimal=4)

        # test for really small Rs
        Rs = 0.00000001
        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        f_xx_nfw, f_xy_nfw, _, f_yy_nfw = self.nfw.hessian(x, y, Rs, alpha_Rs_nfw)
        f_xx_gnfw, f_xy_gnfw, _, f_yy_gnfw = self.gnfw.hessian(
            x, y, Rs, alpha_Rs, gamma_in
        )

        npt.assert_almost_equal(f_xx_nfw, f_xx_gnfw, decimal=2)
        npt.assert_almost_equal(f_yy_nfw, f_yy_gnfw, decimal=2)
        npt.assert_almost_equal(f_xy_nfw, f_xy_gnfw, decimal=2)

    def test_density(self):
        """Tests `GNFW.density()`"""
        R = 2
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        density_nfw = self.nfw.density(R, Rs, rho0)
        density_gnfw = self.gnfw.density(R, Rs, rho0, gamma_in)
        density_gnfwt = self.gnfw_trapezoidal.density(R, Rs, rho0, gamma_in)

        npt.assert_almost_equal(density_nfw, density_gnfw, decimal=10)
        npt.assert_almost_equal(density_nfw, density_gnfwt, decimal=6)

    def test_density_lens(self):
        """Tests `GNFW.density_lens()`"""
        R = 2
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        density_nfw = self.nfw.density_lens(R, Rs, alpha_Rs_nfw)

        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        density_gnfw = self.gnfw.density_lens(R, Rs, alpha_Rs, gamma_in)
        density_gnfwt = self.gnfw_trapezoidal.density_lens(R, Rs, alpha_Rs, gamma_in)

        npt.assert_almost_equal(density_nfw, density_gnfw, decimal=9)
        npt.assert_almost_equal(density_nfw, density_gnfwt, decimal=6)

    def test_density_2d(self):
        """Tests `GNFW.density_2d_lens()`"""
        x = np.array([1.5])
        y = np.array([2])
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        kappa_nfw = self.nfw.density_2d(x, y, Rs, rho0)
        kappa_gnfw = self.gnfw.density_2d(x, y, Rs, rho0, gamma_in)
        kappa_gnfwt = self.gnfw_trapezoidal.density_2d(x, y, Rs, rho0, gamma_in)
        npt.assert_almost_equal(kappa_nfw, kappa_gnfw, decimal=10)
        npt.assert_almost_equal(kappa_nfw, kappa_gnfwt, decimal=5)

    def test_mass_3d(self):
        """Tests `GNFW.mass_3d()`"""
        r = 2
        Rs = 1.0
        rho0 = 1
        gamma_in = 1

        mass_3d_nfw = self.nfw.mass_3d(r, Rs, rho0)
        mass_3d_gnfw = self.gnfw.mass_3d(r, Rs, rho0, gamma_in)

        npt.assert_almost_equal(mass_3d_nfw, mass_3d_gnfw, decimal=10)

    def test_mass_3d_lens(self):
        """Tests `GNFW.mass_3d_lens()`"""
        r = 2
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1

        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        mass_3d_nfw = self.nfw.mass_3d_lens(r, Rs, alpha_Rs_nfw)

        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)
        mass_3d_gnfw = self.gnfw.mass_3d_lens(r, Rs, alpha_Rs, gamma_in)

        npt.assert_almost_equal(mass_3d_nfw, mass_3d_gnfw, decimal=8)

    def test_2d_grid_and_gradient_consistency(self):
        """Tests 2D array inputs and numerical gradient of `GNFW.function()`."""
        Rs = 5.0
        rho0 = 0.1
        gamma_in = 1.0
        alpha_Rs_nfw = self.nfw.rho02alpha(rho0, Rs)
        alpha_Rs = self.gnfw.rho02alpha(rho0, Rs, gamma_in)

        axis = np.linspace(-3.0, 3.0, 5)
        xx, yy = np.meshgrid(axis, axis)

        pot_gnfw = self.gnfw.function(xx, yy, Rs, alpha_Rs, gamma_in)
        pot_nfw = self.nfw.function(xx, yy, Rs, alpha_Rs_nfw)
        assert pot_gnfw.shape == xx.shape
        npt.assert_almost_equal(pot_gnfw, pot_nfw, decimal=4)

        fx_g, fy_g = self.gnfw.derivatives(xx, yy, Rs, alpha_Rs, gamma_in)
        fx_n, fy_n = self.nfw.derivatives(xx, yy, Rs, alpha_Rs_nfw)
        assert fx_g.shape == xx.shape
        assert fy_g.shape == xx.shape
        npt.assert_almost_equal(fx_g, fx_n, decimal=6)
        npt.assert_almost_equal(fy_g, fy_n, decimal=6)

        # Verify grad(psi) == derivatives for non-NFW inner slopes
        eps = 1e-4
        x0, y0 = 1.2, -0.8
        for g_in in (0.5, 1.5):
            a_rs = self.gnfw.rho02alpha(rho0, Rs, g_in)
            fx, fy = self.gnfw.derivatives(x0, y0, Rs, a_rs, g_in)
            psi_x = self.gnfw.function(
                np.array([x0 - eps, x0 + eps]), np.array([y0, y0]), Rs, a_rs, g_in
            )
            psi_y = self.gnfw.function(
                np.array([x0, x0]), np.array([y0 - eps, y0 + eps]), Rs, a_rs, g_in
            )
            npt.assert_almost_equal((psi_x[1] - psi_x[0]) / (2 * eps), fx, decimal=5)
            npt.assert_almost_equal((psi_y[1] - psi_y[0]) / (2 * eps), fy, decimal=5)


if __name__ == "__main__":
    pytest.main()
