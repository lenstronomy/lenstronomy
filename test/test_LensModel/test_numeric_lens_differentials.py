__author__ = "sibirrer"

import numpy as np
import pytest
import numpy.testing as npt

from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.Util import param_util, util


class TestNumerics(object):
    """Tests the source model routines."""

    def setup_method(self):
        self.lensModel = LensModel(["GAUSSIAN_POTENTIAL"])
        self.kwargs = [
            {
                "amp": 1.0 / 4.0,
                "sigma_x": 2.0,
                "sigma_y": 2.0,
                "center_x": 0.0,
                "center_y": 0.0,
            }
        ]

    def test_kappa(self):
        x, y = 1.0, 1.0
        output = self.lensModel.kappa(x, y, self.kwargs)
        output_num = self.lensModel.kappa(x, y, self.kwargs, diff=0.00001)
        npt.assert_almost_equal(output_num, output, decimal=5)

    def test_gamma(self):
        x, y = 1.0, 2.0
        output1, output2 = self.lensModel.gamma(x, y, self.kwargs)
        output1_num, output2_num = self.lensModel.gamma(x, y, self.kwargs, diff=0.00001)
        npt.assert_almost_equal(output1_num, output1, decimal=5)
        npt.assert_almost_equal(output2_num, output2, decimal=5)

    def test_magnification(self):
        x, y = 1.0, 1.0
        output = self.lensModel.magnification(x, y, self.kwargs)
        output_num = self.lensModel.magnification(x, y, self.kwargs, diff=0.00001)
        npt.assert_almost_equal(output_num, output, decimal=5)

    def test_differentials(self):
        x, y = util.make_grid(num_pix=10, delta_pix=0.5)
        f_xx, f_xy, f_yx, f_yy = self.lensModel.hessian(x, y, self.kwargs)
        f_xx_num, f_xy_num, f_yx_num, f_yy_num = self.lensModel.hessian(
            x, y, self.kwargs, diff=0.00001
        )

        npt.assert_almost_equal(f_xy_num, f_yx_num, decimal=5)
        npt.assert_almost_equal(f_xx_num, f_xx, decimal=5)
        npt.assert_almost_equal(f_xy_num, f_xy, decimal=5)
        npt.assert_almost_equal(f_yx_num, f_yx, decimal=5)
        npt.assert_almost_equal(f_yy_num, f_yy, decimal=5)

    def test_flexion(self):
        lensModel = LensModel(lens_model_list=["FLEXION"])
        g1, g2, g3, g4 = 0.01, 0.02, 0.03, 0.04
        kwargs = [{"g1": g1, "g2": g2, "g3": g3, "g4": g4}]
        f_xxx, f_xxy, f_xyy, f_yyy = lensModel.flexion(
            x=1.0, y=1.0, kwargs=kwargs, diff=0.0001
        )
        npt.assert_almost_equal(f_xxx, g1, decimal=2)
        npt.assert_almost_equal(f_xxy, g2, decimal=2)
        npt.assert_almost_equal(f_xyy, g3, decimal=2)
        npt.assert_almost_equal(f_yyy, g4, decimal=2)

        f_xxx, f_xxy, f_xyy, f_yyy = lensModel.flexion(
            x=1.0, y=1.0, kwargs=kwargs, diff=0.0001, hessian_diff=0.001
        )
        npt.assert_almost_equal(f_xxx, g1, decimal=2)
        npt.assert_almost_equal(f_xxy, g2, decimal=2)
        npt.assert_almost_equal(f_xyy, g3, decimal=2)
        npt.assert_almost_equal(f_yyy, g4, decimal=2)


class TestNumericsProfile(object):
    """Tests the second derivatives of various lens models."""

    def setup_method(self):
        pass

    def assert_differentials(
        self, lens_model, kwargs, potential=True, diff=0.000001, decimal=3
    ):
        x = np.linspace(start=0.1, stop=5.5, num=10)
        y = np.zeros_like(x)
        if isinstance(lens_model, list):
            lensModel = LensModel(lens_model)
        else:
            lensModel = lens_model
        f_xx, f_xy, f_yx, f_yy = lensModel.hessian(x, y, [kwargs])
        f_xx_num, f_xy_num, f_yx_num, f_yy_num = lensModel.hessian(
            x, y, [kwargs], diff=diff
        )

        npt.assert_almost_equal(f_xx, f_xx_num, decimal=decimal)
        npt.assert_almost_equal(f_yy, f_yy_num, decimal=decimal)
        npt.assert_almost_equal(f_xy, f_xy_num, decimal=decimal)

        if potential is True:
            f_x, f_y = lensModel.alpha(x, y, [kwargs])
            f_x_num, f_y_num = lensModel.alpha(x, y, [kwargs], diff=diff)

            npt.assert_almost_equal(f_x, f_x_num, decimal=decimal)
            npt.assert_almost_equal(f_y, f_y_num, decimal=decimal)

        y = np.linspace(start=0.1, stop=5.5, num=10)
        x = np.zeros_like(y)

        f_xx, f_xy, f_yx, f_yy = lensModel.hessian(x, y, [kwargs])
        f_xx_num, f_xy_num, f_yx_num, f_yy_num = lensModel.hessian(
            x, y, [kwargs], diff=diff
        )

        npt.assert_almost_equal(f_xx, f_xx_num, decimal=decimal)
        npt.assert_almost_equal(f_yy, f_yy_num, decimal=decimal)
        npt.assert_almost_equal(f_xy, f_xy_num, decimal=decimal)

        if potential is True:
            f_x, f_y = lensModel.alpha(x, y, [kwargs])
            f_x_num, f_y_num = lensModel.alpha(x, y, [kwargs], diff=diff)

            npt.assert_almost_equal(f_x, f_x_num, decimal=decimal)
            npt.assert_almost_equal(f_y, f_y_num, decimal=decimal)

    def test_gaussian(self):
        lens_model = ["GAUSSIAN_POTENTIAL"]
        kwargs = {
            "amp": 1.0 / 4.0,
            "sigma_x": 2.0,
            "sigma_y": 2.0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        self.assert_differentials(lens_model, kwargs)
        kwargs = {
            "amp": 1.0 / 4.0,
            "sigma_x": 20.0,
            "sigma_y": 20.0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        self.assert_differentials(lens_model, kwargs)
        kwargs = {
            "amp": 1.0 / 4.0,
            "sigma_x": 2.0,
            "sigma_y": 2.0,
            "center_x": 2.0,
            "center_y": 2.0,
        }
        self.assert_differentials(lens_model, kwargs)

    def test_gausian_kappa(self):
        kwargs = {"amp": 1.0 / 4.0, "sigma": 2.0, "center_x": 0.0, "center_y": 0.0}
        lens_model = ["GAUSSIAN"]
        self.assert_differentials(lens_model, kwargs)

    def test_gausian_ellipse_kappa(self):
        kwargs = {
            "amp": 1.0,
            "sigma": 1.0,
            "e1": 0.1,
            "e2": -0.1,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["GAUSSIAN_ELLIPSE_KAPPA"]
        self.assert_differentials(lens_model, kwargs)

    def test_gausian_ellipse_potential(self):
        kwargs = {
            "amp": 1.0,
            "sigma": 2.0,
            "e1": 0.1,
            "e2": -0.1,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["GAUSSIAN_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_external_shear(self):
        kwargs = {"gamma1": 0.1, "gamma2": -0.1}
        lens_model = ["SHEAR"]
        self.assert_differentials(lens_model, kwargs)

    def test_reduce_shear(self):
        kwargs = {"gamma1": 0.1, "gamma2": -0.1}
        lens_model = ["SHEAR_REDUCED"]
        self.assert_differentials(lens_model, kwargs)

    def test_hessian(self):
        kwargs = {
            "f_xx": 0.1,
            "f_yy": -0.1,
            "f_xy": 0.1,
            "f_yx": 0.1,
            "ra_0": 10,
            "dec_0": 10,
        }
        lens_model = ["HESSIAN"]
        self.assert_differentials(lens_model, kwargs)

    def test_mass_sheet(self):
        kwargs = {"kappa": 0.1}
        lens_model = ["CONVERGENCE"]
        self.assert_differentials(lens_model, kwargs)

    def test_sis(self):
        kwargs = {"theta_E": 0.5}
        lens_model = ["SIS"]
        self.assert_differentials(lens_model, kwargs)

    def test_flexion(self):
        kwargs = {"g1": 0.01, "g2": -0.01, "g3": 0.001, "g4": 0}
        lens_model = ["FLEXION"]
        self.assert_differentials(lens_model, kwargs)

    def test_nfw(self):
        kwargs = {"alpha_Rs": 0.1, "Rs": 5.0}
        lens_model = ["NFW"]
        self.assert_differentials(lens_model, kwargs)

    def test_tnfw(self):
        kwargs = {"alpha_Rs": 0.1, "Rs": 5.0, "r_trunc": 7}
        lens_model = ["TNFW"]
        self.assert_differentials(lens_model, kwargs)

        kwargs = {"Rs": 2.0, "alpha_Rs": 1.0, "r_trunc": 7}
        lens_model = ["TNFW"]
        self.assert_differentials(lens_model, kwargs)

    def test_tnfw_ellipse(self):
        lens_model = ["TNFW_ELLIPSE_POTENTIAL"]

        kwargs = {"alpha_Rs": 0.1, "Rs": 1.0, "r_trunc": 7, "e1": 0, "e2": 0}
        self.assert_differentials(lens_model, kwargs)

        kwargs = {"alpha_Rs": 0.1, "Rs": 1.0, "r_trunc": 7, "e1": 0.1, "e2": -0.02}
        self.assert_differentials(lens_model, kwargs)

        kwargs = {"Rs": 0.5, "alpha_Rs": 1.0, "r_trunc": 100, "e1": 0.1, "e2": -0.02}
        self.assert_differentials(lens_model, kwargs)

    def test_nfw_ellipse(self):
        kwargs = {"alpha_Rs": 0.1, "Rs": 5.0, "e1": 0.04, "e2": -0.04}
        lens_model = ["NFW_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_nfw_ellipse_gauss_dec(self):
        kwargs = {"alpha_Rs": 0.1, "Rs": 5.0, "e1": 0.04, "e2": -0.04}
        lens_model = ["NFW_ELLIPSE_GAUSS_DEC"]
        self.assert_differentials(lens_model, kwargs)

    def test_ctnfw_gauss_dec(self):
        kwargs = {"rho_s": 5, "r_s": 5.0, "r_trunc": 10.0, "r_core": 0.3, "a": 2}
        lens_model = ["CTNFW_GAUSS_DEC"]
        self.assert_differentials(lens_model, kwargs)

    def test_point_mass(self):
        kwargs = {"theta_E": 2.0}
        lens_model = ["POINT_MASS"]
        self.assert_differentials(lens_model, kwargs)

    def test_radial_interpolation(self):
        lens_model = ["RADIAL_INTERPOL"]
        mass_sheet = LensModel(lens_model_list=["CONVERGENCE"])
        kwargs_convergence = [{"kappa": 0.5}]
        r_bin = np.linspace(start=0, stop=6, num=100)
        r_bin = np.logspace(start=-3, stop=1, num=100)
        kappa_r_sis = mass_sheet.kappa(r_bin, 0, kwargs=kwargs_convergence)
        kwargs = {"r_bin": r_bin, "kappa_r": kappa_r_sis}
        self.assert_differentials(lens_model, kwargs, diff=0.01, decimal=3)

    def test_sersic(self):
        kwargs = {"n_sersic": 0.5, "R_sersic": 1.5, "k_eff": 0.3}
        lens_model = ["SERSIC"]
        self.assert_differentials(lens_model, kwargs)

    def test_sersic_ellipse_gauss_dec(self):
        kwargs = {"n_sersic": 1.0, "R_sersic": 2.0, "k_eff": 1.0, "e1": 0.04, "e2": 0.0}
        lens_model = ["SERSIC_ELLIPSE_GAUSS_DEC"]
        self.assert_differentials(lens_model, kwargs)

    def test_sersic_ellipse_pot(self):
        kwargs = {
            "n_sersic": 2.0,
            "R_sersic": 0.5,
            "k_eff": 0.3,
            "e1": 0.04,
            "e2": -0.0,
        }
        lens_model = ["SERSIC_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_shapelets_pot_2(self):
        kwargs = {"coeffs": [0, 1, 2, 3, 4, 5], "beta": 0.3}
        lens_model = ["SHAPELETS_CART"]
        self.assert_differentials(lens_model, kwargs)

    def test_shapelets_pot_polar(self):
        lens_model = ["SHAPELETS_POLAR"]
        kwargs = {"coeffs": [0, 1, 2, 3, 4, 5], "beta": 0.3}
        self.assert_differentials(lens_model, kwargs)

        kwargs = {
            "coeffs": [0, 1, 2, 3, 4, 5],
            "beta": 1.0,
            "center_x": 0.4,
            "center_y": -0.7,
        }
        self.assert_differentials(lens_model, kwargs)

    def test_sis_truncate(self):
        kwargs = {"theta_E": 0.5, "r_trunc": 2.0}
        lens_model = ["SIS_TRUNCATED"]
        self.assert_differentials(lens_model, kwargs)
        kwargs = {"theta_E": 0.5, "r_trunc": 2.0, "center_x": 0.4, "center_y": -0.7}
        self.assert_differentials(lens_model, kwargs)

    def test_spep(self):
        kwargs = {"theta_E": 0.5, "gamma": 1.9, "e1": 0.04, "e2": -0.1}
        lens_model = ["SPEP"]
        self.assert_differentials(lens_model, kwargs)

    def test_spp(self):
        kwargs = {"theta_E": 0.5, "gamma": 1.9}
        lens_model = ["SPP"]
        self.assert_differentials(lens_model, kwargs)

    def test_PJaffe(self):
        kwargs = {"sigma0": 1.0, "Ra": 0.2, "Rs": 2.0}
        lens_model = ["PJAFFE"]
        self.assert_differentials(lens_model, kwargs)

    def test_PJaffe_ellipse(self):
        kwargs = {"sigma0": 1.0, "Ra": 0.2, "Rs": 2.0, "e1": 0.04, "e2": -0.0}
        lens_model = ["PJAFFE_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_Hernquist(self):
        kwargs = {"sigma0": 1.0, "Rs": 1.5}
        lens_model = ["HERNQUIST"]
        self.assert_differentials(lens_model, kwargs)

    def test_Hernquist_ellipse(self):
        kwargs = {"sigma0": 1.0, "Rs": 1.5, "e1": 0.04, "e2": -0.0}
        lens_model = ["HERNQUIST_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_NIE(self):
        kwargs = {"theta_E": 2.0, "e1": 0.1, "e2": 0.0, "s_scale": 0.04}
        lens_model = ["NIE"]
        self.assert_differentials(lens_model, kwargs)

    def test_NIE_simple(self):
        kwargs = {"b": 2.0, "q": 0.3, "s": 0.04}
        lens_model = ["NIE_SIMPLE"]
        self.assert_differentials(lens_model, kwargs)

    def test_EPL(self):
        kwargs = {"theta_E": 2.0, "e1": 0.1, "e2": 0.0, "gamma": 2.13}
        lens_model = ["EPL"]
        self.assert_differentials(lens_model, kwargs)

    def test_EPL_Q_PHI(self):
        kwargs = {"theta_E": 2.0, "q": 0.9, "phi": 0.1, "gamma": 2.13}
        lens_model = ["EPL_Q_PHI"]
        self.assert_differentials(lens_model, kwargs)

    def test_EPL_BOXYDISKY(self):
        kwargs = {"theta_E": 2.0, "e1": 0.1, "e2": 0.2, "gamma": 2.13, "a4_a": 0.1}
        lens_model = ["EPL_BOXYDISKY"]
        self.assert_differentials(lens_model, kwargs)

    def test_EPL_BOXYDISKY_ELL(self):
        kwargs = {"theta_E": 2.0, "e1": 0.1, "e2": 0.2, "gamma": 2.13, "a4_a": 0.1}
        lens_model = ["EPL_BOXYDISKY_ELL"]
        self.assert_differentials(lens_model, kwargs)

    def test_EPL_numba(self):
        kwargs = {"theta_E": 2.0, "e1": 0.1, "e2": 0.0, "gamma": 2.13}
        lens_model = ["EPL_NUMBA"]
        self.assert_differentials(lens_model, kwargs)

    def test_coreBurk(self):
        kwargs = {"Rs": 2, "alpha_Rs": 1, "r_core": 0.4}
        lens_model = ["coreBURKERT"]
        self.assert_differentials(lens_model, kwargs)
        kwargs = {"Rs": 2, "alpha_Rs": 1, "r_core": 5}
        self.assert_differentials(lens_model, kwargs)

    def test_cnfw(self):
        kwargs = {"Rs": 5.5, "alpha_Rs": 1.0, "r_core": 0.5}
        lens_model = ["CNFW"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_cnfw_ellipse(self):
        kwargs = {"alpha_Rs": 0.1, "Rs": 5.0, "r_core": 0.1, "e1": 0.04, "e2": -0.04}
        lens_model = ["CNFW_ELLIPSE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_cored_density(self):
        kwargs = {"sigma0": 0.1, "r_core": 8}
        lens_model = ["CORED_DENSITY"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_2(self):
        kwargs = {"sigma0": 0.1, "r_core": 8}
        lens_model = ["CORED_DENSITY_2"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_exp(self):
        kwargs = {"kappa_0": 0.1, "theta_c": 8}
        lens_model = ["CORED_DENSITY_EXP"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_mst(self):
        kwargs = {"lambda_approx": 1.1, "r_core": 8}
        lens_model = ["CORED_DENSITY_MST"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_2_mst(self):
        kwargs = {"lambda_approx": 1.1, "r_core": 8}
        lens_model = ["CORED_DENSITY_2_MST"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_exp_mst(self):
        kwargs = {"lambda_approx": 1.1, "r_core": 8}
        lens_model = ["CORED_DENSITY_EXP_MST"]
        self.assert_differentials(lens_model, kwargs)

    def test_cored_density_uldm_mst(self):
        kwargs = {"lambda_approx": 0.9, "r_core": 8}
        lens_model = ["CORED_DENSITY_ULDM_MST"]
        self.assert_differentials(lens_model, kwargs)

    def test_uldm(self):
        kwargs = {"kappa_0": 0.1, "theta_c": 5, "slope": 7.5}
        lens_model = ["ULDM"]
        self.assert_differentials(lens_model, kwargs)

    def test_const_mag_positive(self):
        kwargs = {"mu_r": 1, "mu_t": 10, "parity": 1, "phi_G": 0.1}
        lens_model = ["CONST_MAG"]
        self.assert_differentials(lens_model, kwargs)

    def test_const_mag_negative(self):
        kwargs = {"mu_r": 1, "mu_t": 10, "parity": -1, "phi_G": 0.1}
        lens_model = ["CONST_MAG"]
        self.assert_differentials(lens_model, kwargs)

    def test_nie_potential(self):
        kwargs = {"theta_E": 2.0, "theta_c": 1.0, "e1": 0.1, "e2": 0.1}
        lens_model = ["NIE_POTENTIAL"]
        self.assert_differentials(lens_model, kwargs)

    def test_shift(self):
        kwargs = {"alpha_x": 1, "alpha_y": -1}
        lens_model = ["SHIFT"]
        self.assert_differentials(lens_model, kwargs)

    def test_perturber_model(self):

        lensModel = LensModel(
            lens_model_list=["PERTURBER"],
            profile_kwargs_list=[{"profile": "SIS", "ra_0": 10, "dec_0": 10}],
        )
        kwargs_sis = {"theta_E": 1, "center_x": 0, "center_y": 0}
        self.assert_differentials(
            lens_model=lensModel, kwargs=kwargs_sis, potential=True
        )

    def test_multipole(self):
        kwargs = {"m": 4, "a_m": 0.05, "phi_m": 0.1, "center_x": 0.0, "center_y": 0.0}
        lens_model = ["MULTIPOLE"]
        self.assert_differentials(lens_model, kwargs, potential=True)
        kwargs = {"m": 2, "a_m": 0.1, "phi_m": 0.05, "center_x": 0.0, "center_y": 0.0}
        lens_model = ["MULTIPOLE"]
        self.assert_differentials(lens_model, kwargs, potential=True)
        kwargs = {
            "m": 3,
            "a_m": 0.07,
            "phi_m": 0.0,
            "center_x": -0.01,
            "center_y": -0.5,
        }
        lens_model = ["MULTIPOLE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "m": 1,
            "a_m": 0.1,
            "phi_m": 0.3,
            "center_x": 0.0,
            "center_y": 0.0,
            "r_E": 1.0,
        }
        lens_model = ["MULTIPOLE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_multipole_ell(self):
        kwargs = {
            "m": 4,
            "a_m": 0.05,
            "varphi_m": 0.1,
            "q": 0.6,
            "phi_ref": np.pi / 13,
            "center_x": 0.01,
            "center_y": 0.5,
        }
        lens_model = ["MULTIPOLE_ELL"]
        self.assert_differentials(lens_model, kwargs, potential=True)
        kwargs = {
            "m": 3,
            "a_m": 0.07,
            "varphi_m": 0.2,
            "q": 0.5,
            "phi_ref": np.pi / 11,
            "center_x": -0.01,
            "center_y": -0.5,
            "r_E": 1.0,
        }
        lens_model = ["MULTIPOLE_ELL"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "m": 1,
            "a_m": 0.1,
            "varphi_m": 0.3,
            "q": 0.5,
            "phi_ref": np.pi / 7,
            "center_x": 0.0,
            "center_y": 0.0,
            "r_E": 1.0,
        }
        lens_model = ["MULTIPOLE_ELL"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_elli_slice(self):
        kwargs = {
            "a": 2.0,
            "b": 1.0,
            "psi": 90 * np.pi / 180.0,
            "sigma_0": 5.0,
            "center_x": 1.0,
            "center_y": 0.0,
        }
        lens_model = ["ElliSLICE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "a": 2.0,
            "b": 1.0,
            "psi": 89 * np.pi / 180.0,
            "sigma_0": 5.0,
            "center_x": 1.0,
            "center_y": 0.01,
        }
        lens_model = ["ElliSLICE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_curved_arc_const(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "direction": 0.0,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
        }
        lens_model = ["CURVED_ARC_CONST"]
        self.assert_differentials(lens_model, kwargs, potential=False)
        kwargs = {
            "tangential_stretch": 4.0,
            "direction": 0.5,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
        }
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_curved_arc_const_MST(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 0.9,
            "direction": 0.0,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
        }
        lens_model = ["CURVED_ARC_CONST_MST"]
        self.assert_differentials(lens_model, kwargs, potential=False)
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 1.1,
            "direction": 0.5,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
        }
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_curved_arc_spp(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 0.9,
            "direction": 0.5,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
        }
        lens_model = ["CURVED_ARC_SPP"]
        self.assert_differentials(lens_model, kwargs)

    def test_curved_arc_spt(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 0.9,
            "direction": 0.5,
            "curvature": 0.5,
            "center_x": 0,
            "center_y": 0,
            "gamma1": 0.1,
            "gamma2": -0.2,
        }
        lens_model = ["CURVED_ARC_SPT"]
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_curved_arc_sis_mst(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 1,
            "direction": 0.5,
            "curvature": 0.2,
            "center_x": 0,
            "center_y": 0,
        }
        lens_model = ["CURVED_ARC_SIS_MST"]
        self.assert_differentials(lens_model, kwargs)

    def test_curved_arc_tan_diff(self):
        kwargs = {
            "tangential_stretch": 4.0,
            "radial_stretch": 1,
            "direction": 0.5,
            "dtan_dtan": 0.1,
            "curvature": 0.2,
            "center_x": 0,
            "center_y": 0,
        }
        lens_model = ["CURVED_ARC_TAN_DIFF"]
        self.assert_differentials(lens_model, kwargs)

    def test_splcore(self):
        kwargs = {
            "sigma0": 1.0,
            "gamma": 3,
            "r_core": 0.1,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["SPL_CORE"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {
            "sigma0": 1.0,
            "gamma": 2.0,
            "r_core": 0.1,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["SPL_CORE"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {
            "sigma0": 1.0,
            "gamma": 2.5,
            "r_core": 0.1,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["SPL_CORE"]
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_pdpl(self):
        kwargs = {"alpha_Rs": 1.2, "Rs": 0.8, "gamma_inner": 2.3, "gamma_outer": 3.15}
        lens_model = ["PSEUDO_DPL"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 1.2, "Rs": 0.8, "gamma_inner": 0.3, "gamma_outer": 3.15}
        lens_model = ["PSEUDO_DPL"]
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_cse(self):
        kwargs = {"a": 2, "s": 1.0, "e1": 0, "e2": 0, "center_x": 0.0, "center_y": 0.0}
        lens_model = ["CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "a": 2,
            "s": 1.0,
            "e1": 0.3,
            "e2": 0,
            "center_x": 1.0,
            "center_y": 2.0,
        }
        lens_model = ["CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "a": 2,
            "s": 1.0,
            "e1": -0.3,
            "e2": 0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "a": 2,
            "s": 1.0,
            "e1": 0.0,
            "e2": 0.3,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_nfw_cse(self):
        kwargs = {
            "alpha_Rs": 1,
            "Rs": 1,
            "e1": 0,
            "e2": 0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["NFW_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "alpha_Rs": 1,
            "Rs": 0.5,
            "e1": 0.2,
            "e2": 0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["NFW_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "alpha_Rs": 2,
            "Rs": 0.5,
            "e1": 0,
            "e2": 0.4,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["NFW_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_hernquist_cse(self):
        kwargs = {
            "sigma0": 1,
            "Rs": 1,
            "e1": 0,
            "e2": 0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["HERNQUIST_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "sigma0": 1,
            "Rs": 0.5,
            "e1": 0.2,
            "e2": 0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["HERNQUIST_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

        kwargs = {
            "sigma0": 2,
            "Rs": 5,
            "e1": 0,
            "e2": 0.4,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["HERNQUIST_ELLIPSE_CSE"]
        self.assert_differentials(lens_model, kwargs, potential=True)

    def test_TNFWC(self):
        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 0.1, "r_trunc": 200.0}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 0.1, "r_trunc": 5.0}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 0.9, "r_trunc": 5.0}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 2.1, "r_trunc": 5.0}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 12.1, "r_trunc": 5.0}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

        kwargs = {"alpha_Rs": 4.0, "Rs": 2.0, "r_core": 12.1, "r_trunc": 0.5}
        lens_model = ["TNFWC"]
        self.assert_differentials(lens_model, kwargs, potential=False)

    def test_epl_m3m4(self):

        kwargs = {
            "theta_E": 2.0,
            "e1": 0.1,
            "e2": 0.2,
            "gamma": 2.13,
            "a4_a": 0.1,
            "delta_phi_m4": 0.2,
            "a3_a": -0.2,
            "delta_phi_m3": -0.3,
        }
        lens_model = ["EPL_MULTIPOLE_M3M4"]
        self.assert_differentials(lens_model, kwargs)

    def test_epl_m1m3m4(self):

        kwargs = {
            "theta_E": 2.0,
            "e1": 0.1,
            "e2": 0.2,
            "gamma": 2.13,
            "a1_a": 0.1,
            "delta_phi_m1": -0.2,
            "a4_a": 0.1,
            "delta_phi_m4": 0.2,
            "a3_a": -0.2,
            "delta_phi_m3": -0.3,
        }
        lens_model = ["EPL_MULTIPOLE_M1M3M4"]
        self.assert_differentials(lens_model, kwargs)

    def test_epl_m3m4_ell(self):

        kwargs = {
            "theta_E": 2.0,
            "e1": 0.1,
            "e2": 0.2,
            "gamma": 2.13,
            "a4_a": 0.1,
            "delta_phi_m4": 0.2,
            "a3_a": -0.2,
            "delta_phi_m3": -0.3,
            "center_x": 0.01,
            "center_y": -0.01,
        }
        lens_model = ["EPL_MULTIPOLE_M3M4_ELL"]
        self.assert_differentials(lens_model, kwargs)

    def test_epl_m1m3m4_ell(self):

        kwargs = {
            "theta_E": 2.0,
            "e1": 0.1,
            "e2": 0.2,
            "gamma": 2.13,
            "a1_a": 0.1,
            "delta_phi_m1": -0.2,
            "a4_a": 0.1,
            "delta_phi_m4": 0.2,
            "a3_a": -0.2,
            "delta_phi_m3": -0.3,
        }
        lens_model = ["EPL_MULTIPOLE_M1M3M4_ELL"]
        self.assert_differentials(lens_model, kwargs)

    def test_greenboschnfw(self):

        lens_model = ["GreenBoschNFW"]
        kwargs = {
            "f_b": 0.1,
            "c_s": 1.0,
            "Rs": 1.5,
            "rho0ang": 10.0,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        self.assert_differentials(lens_model, kwargs, diff=2e-3, decimal=1)

    def test_bpl(self):

        kwargs = {
            "b": 2.5,
            "a": 2.1,
            "a_c": 0.9,
            "r_c": 2.5,
            "e1": 0.1,
            "e2": 0.2,
            "center_x": 0.0,
            "center_y": 0.0,
            "target_precision": 1e-5,
            "maxiter": 2000,
        }
        lens_model = ["BPL"]
        self.assert_differentials(lens_model, kwargs, diff=2e-3, decimal=1)

        kwargs = {
            "b": 1.2,
            "a": 1.1,
            "a_c": 2.1,
            "r_c": 0.4,
            "e1": 0.2,
            "e2": 0.1,
            "center_x": 0.0,
            "center_y": 0.0,
            "target_precision": 1e-5,
            "maxiter": 2000,
        }
        lens_model = ["BPL"]
        self.assert_differentials(lens_model, kwargs, diff=2e-3, decimal=1)

        kwargs = {
            "b": 1.2,
            "a": 1.1,
            "a_c": 2.1,
            "r_c": 0.4,
            "e1": 0.2,
            "e2": 0.1,
            "center_x": 0.0,
            "center_y": 0.0,
            "target_precision": 1e-5,
            "maxiter": 1000,
        }
        lens_model = ["BPL"]
        self.assert_differentials(lens_model, kwargs, diff=1e-6, decimal=3)

        kwargs = {
            "b": 2.5,
            "a": 2.1,
            "a_c": 0.9,
            "r_c": 2.5,
            "e1": 0.1,
            "e2": 0.2,
            "center_x": 0.0,
            "center_y": 0.0,
            "target_precision": 1e-12,
            "maxiter": 4000,
        }
        lens_model = ["BPL"]
        self.assert_differentials(lens_model, kwargs, diff=1e-6, decimal=3)

        kwargs = {
            "b": 2.5,
            "a": 2.1,
            "a_c": 0.9,
            "r_c": 2.5,
            "e1": 0.1,
            "e2": 0.2,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        lens_model = ["BPL"]
        self.assert_differentials(lens_model, kwargs, diff=2e-3, decimal=1)


def test_gnfw_ellipse_gauss_dec_precision():
    # high precision at radii much larger than the smallest Gaussian components
    lens_model = LensModel(["GNFW_ELLIPSE_GAUSS_DEC"])
    kwargs = [{"Rs": 10.0, "alpha_Rs": 2.0, "gamma_in": 1.4, "e1": 0.1, "e2": -0.07}]
    x, y = np.array([1.0, 0.7, -0.2]), np.array([0.1, -0.7, 1.0])
    npt.assert_allclose(
        lens_model.hessian(x, y, kwargs),
        lens_model.hessian(x, y, kwargs, diff=1e-4),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "lens_model, kwargs",
    [
        ("NFW_ELLIPSE_POTENTIAL", {"alpha_Rs": 1.0}),
        ("TNFW_ELLIPSE_POTENTIAL", {"alpha_Rs": 1.0, "r_trunc": 8.0}),
        ("CNFW_ELLIPSE_POTENTIAL", {"alpha_Rs": 1.0, "r_core": 0.5}),
        ("HERNQUIST_ELLIPSE_POTENTIAL", {"sigma0": 1.0}),
    ],
)
def test_elliptical_potential_round_off(lens_model, kwargs):
    # positions of several arc seconds, where a small step is dominated by round-off
    x, y = np.random.RandomState(42).uniform(1, 10, size=(2, 1000))
    # exclude points within 2e-3 of r_/Rs = 1, where (1 - F(X))/(X^2 - 1) in Hernquist
    # loses digits before finite differencing and causes platform-dependent libm rounding
    x_, y_ = param_util.transform_e1e2_square_average(x, y, 0.1, -0.07, 0, 0)
    mask = np.abs(np.hypot(x_, y_) / 5.0 - 1.0) > 2e-3
    x, y = x[mask], y[mask]
    lens_model = LensModel([lens_model])
    kwargs = [{"Rs": 5.0, "e1": 0.1, "e2": -0.07, **kwargs}]
    npt.assert_allclose(
        lens_model.hessian(x, y, kwargs),
        lens_model.hessian(x, y, kwargs, diff=1e-4),
        atol=5e-6,
    )


def test_cnfw_ellipse_potential_uses_diff():
    from lenstronomy.LensModel.Profiles.cnfw_ellipse_potential import (
        CNFWEllipsePotential,
    )

    profile = CNFWEllipsePotential()
    assert profile._diff == 1e-6
    h_default = np.array(profile.hessian(1.0, 0.5, 5.0, 1.0, 0.5, 0.1, -0.07))
    profile._diff = 0.1
    h_large = np.array(profile.hessian(1.0, 0.5, 5.0, 1.0, 0.5, 0.1, -0.07))
    assert np.max(np.abs(h_default - h_large)) > 1e-4
