__author__ = "dgilman", "sibirrer"

from lenstronomy.LensModel.Profiles.cnfw import CNFW
from lenstronomy.LensModel.Profiles.nfw import NFW

import numpy as np
import numpy.testing as npt
import pytest


class Testcnfw(object):
    """Tests the Gaussian methods."""

    def setup_method(self):
        self.cn = CNFW()
        self.n = NFW()

    def test_pot(self):
        # this test requires that the CNFW profile with a very small core results in the potential of the NFW profile
        pot1 = self.cn.function(x=2, y=0, Rs=1, alpha_Rs=1, r_core=0.001)
        pot2 = self.n.function(x=2, y=0, Rs=1, alpha_Rs=1)
        npt.assert_almost_equal(pot1 / pot2, 1, decimal=3)

    def _kappa_integrand(self, x, y, Rs, m0, r_core):
        return 2 * np.pi * x * self.cn.density_2d(x, y, Rs, m0, r_core)

    def test_derivatives(self):
        Rs = 10.0
        rho0 = 1.0
        r_core = 7.0

        R = np.linspace(0.1 * Rs, 4 * Rs, 1000)

        alpha_Rs = self.cn._rho2alpha(rho0, Rs, r_core)
        alpha = self.cn.alpha_r(R, Rs, rho0, r_core)
        alpha_theory = self.cn.mass_2d(R, Rs, rho0, r_core) / np.pi / R
        alpha_derivatives = self.cn.derivatives(R, 0, Rs, alpha_Rs, r_core)[0]

        npt.assert_almost_equal(alpha_derivatives / alpha_theory, 1)
        npt.assert_almost_equal(alpha / alpha_theory, 1)
        npt.assert_almost_equal(alpha / alpha_derivatives, 1)

    def test_mass_3d(self):
        Rs = 10.0
        rho0 = 1.0
        r_core = 7.0

        R = np.linspace(0.1 * Rs, 4 * Rs, 1000)
        alpha_Rs = self.cn._rho2alpha(rho0, Rs, r_core)
        m3d = self.cn.mass_3d(R, Rs, rho0, r_core)
        m3d_lens = self.cn.mass_3d_lens(R, Rs, alpha_Rs, r_core)
        npt.assert_almost_equal(m3d, m3d_lens, decimal=8)

    def test_mproj(self):
        Rs = 10.0
        r_core = 0.7 * Rs
        Rmax = np.linspace(0.6 * Rs, 1.1 * Rs, 1000)
        dr = Rmax[1] - Rmax[0]
        m0 = 1

        m2d = self.cn.mass_2d(Rmax, Rs, m0, r_core)
        integrand = np.gradient(m2d, dr)
        kappa_integrand = self._kappa_integrand(Rmax, 0, Rs, m0, r_core)

        mean_diff = np.absolute(kappa_integrand - integrand) * len(Rmax) ** -1

        npt.assert_almost_equal(mean_diff, 0, decimal=3)

    def test_GF(self):
        x_array = np.array([0.5, 0.8, 1.2])
        b = 0.7
        Garray = self.cn._G(x_array, b)
        Farray = self.cn._F(x_array, b)
        for i in range(0, len(x_array)):
            npt.assert_almost_equal(Farray[i], self.cn._F(x_array[i], b))
            npt.assert_almost_equal(Garray[i], self.cn._G(x_array[i], b))

    def test_G_at_core_radius(self):
        # _G has a separate branch for X == b; it must match the general one next to it
        for b in [0.2, 0.7, 1.5, 3.0]:
            x_array = np.array([b * (1 - 1e-5), b, b * (1 + 1e-5)])
            Garray = self.cn._G(x_array, b)
            npt.assert_almost_equal(Garray[1], Garray[0], decimal=5)
            npt.assert_almost_equal(Garray[1], Garray[2], decimal=5)
            npt.assert_almost_equal(self.cn._G(b, b), Garray[0], decimal=5)

    def test_F_at_scale_radius(self):
        # X == 1 must give the limit of _F, as NFW.F(1) = 1/3, and leave X untouched
        for b in [0.1, 0.5, 2.0, 3.0]:
            x_array = np.array([1 - 1e-5, 1.0, 1 + 1e-5])
            Farray = self.cn._F(x_array, b)
            npt.assert_array_equal(x_array, [1 - 1e-5, 1.0, 1 + 1e-5])
            npt.assert_almost_equal(Farray[1], Farray[0], decimal=5)
            npt.assert_almost_equal(Farray[1], Farray[2], decimal=5)
            npt.assert_almost_equal(self.cn._F(1.0, b), Farray[0], decimal=5)

        kwargs = {"Rs": 1.2, "alpha_Rs": 1.0, "r_core": 0.6}
        f_array = self.cn.hessian(np.array([1.2]), np.array([0.0]), **kwargs)
        f_scalar = self.cn.hessian(1.2, 0.0, **kwargs)
        f_near = self.cn.hessian(1.2 * (1 + 1e-5), 0.0, **kwargs)
        for i in range(4):
            npt.assert_almost_equal(f_array[i][0], f_scalar[i], decimal=8)
            npt.assert_almost_equal(f_scalar[i], f_near[i], decimal=5)

    def test_gamma(self):
        Rs = 10.0
        rho0 = 1.0
        r_core = 0.7 * Rs

        R = np.array([0.5 * Rs, 0.8 * Rs, 1.1 * Rs])

        g1_array, g2_array = self.cn.cnfw_gamma(R, Rs, rho0, r_core, R, 0.6 * Rs)
        for i in range(0, len(R)):
            g1, g2 = self.cn.cnfw_gamma(R[i], Rs, rho0, r_core, R[i], 0.6 * Rs)
            npt.assert_almost_equal(g1_array[i], g1)
            npt.assert_almost_equal(g2_array[i], g2)


if __name__ == "__main__":
    pytest.main()
