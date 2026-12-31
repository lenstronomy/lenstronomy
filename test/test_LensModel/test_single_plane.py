__author__ = "sibirrer"

import numpy as np
import numpy.testing as npt
import pytest
from lenstronomy.LensModel.single_plane import SinglePlane
from lenstronomy.LensModel.Profiles.sis import SIS
import unittest

try:
    import fastell4py

    bool_test = True
except:
    bool_test = False


class TestLensModel(object):
    """Tests the source model routines."""

    def setup_method(self):
        self.lensModel = SinglePlane(["GAUSSIAN_POTENTIAL"])
        self.kwargs = [
            {
                "amp": 1.0,
                "sigma_x": 2.0,
                "sigma_y": 2.0,
                "center_x": 0.0,
                "center_y": 0.0,
            }
        ]

    def test_potential(self):
        output = self.lensModel.potential(x=1.0, y=1.0, kwargs=self.kwargs)
        assert output == 0.77880078307140488 / (8 * np.pi)

    def test_alpha(self):
        output1, output2 = self.lensModel.alpha(x=1.0, y=1.0, kwargs=self.kwargs)
        assert output1 == -0.19470019576785122 / (8 * np.pi)
        assert output2 == -0.19470019576785122 / (8 * np.pi)

    def test_hessian(self):
        f_xx, f_xy, f_yx, f_yy = self.lensModel.hessian(
            x=1.0, y=1.0, kwargs=self.kwargs
        )
        npt.assert_almost_equal(f_xx, -0.00581, decimal=6)
        npt.assert_almost_equal(f_xy, 0.001937, decimal=6)
        npt.assert_almost_equal(f_yx, 0.001937, decimal=6)
        npt.assert_almost_equal(f_yy, -0.00581, decimal=6)

    def test_ray_shooting(self):
        delta_x, delta_y = self.lensModel.ray_shooting(x=1.0, y=1.0, kwargs=self.kwargs)
        assert delta_x == 1 + 0.19470019576785122 / (8 * np.pi)
        assert delta_y == 1 + 0.19470019576785122 / (8 * np.pi)

    def test_mass_2d(self):
        lensModel = SinglePlane(["GAUSSIAN"])
        kwargs = [{"amp": 1.0, "sigma": 2.0, "center_x": 0.0, "center_y": 0.0}]
        output = lensModel.mass_2d(r=1, kwargs=kwargs)
        npt.assert_almost_equal(output, 0.11750309741540453, decimal=9)

    def test_density(self):
        theta_E = 1
        r = 1
        lensModel = SinglePlane(lens_model_list=["SIS"])
        density = lensModel.density(r=r, kwargs=[{"theta_E": theta_E}])
        sis = SIS()
        density_model = sis.density_lens(r=r, theta_E=theta_E)
        npt.assert_almost_equal(density, density_model, decimal=8)

    def test_bool_list(self):
        lensModel = SinglePlane(["SPEP", "SHEAR"])
        kwargs = [
            {
                "theta_E": 1,
                "gamma": 2,
                "e1": 0.1,
                "e2": -0.1,
                "center_x": 0,
                "center_y": 0,
            },
            {"gamma1": 0.01, "gamma2": -0.02},
        ]
        alphax_1, alphay_1 = lensModel.alpha(1, 1, kwargs, k=0)
        alphax_1_list, alphay_1_list = lensModel.alpha(1, 1, kwargs, k=[0])
        npt.assert_almost_equal(alphax_1, alphax_1_list, decimal=5)
        npt.assert_almost_equal(alphay_1, alphay_1_list, decimal=5)

        alphax_1_1, alphay_1_1 = lensModel.alpha(1, 1, kwargs, k=0)
        alphax_1_2, alphay_1_2 = lensModel.alpha(1, 1, kwargs, k=1)
        alphax_full, alphay_full = lensModel.alpha(1, 1, kwargs, k=None)
        npt.assert_almost_equal(alphax_1_1 + alphax_1_2, alphax_full, decimal=5)
        npt.assert_almost_equal(alphay_1_1 + alphay_1_2, alphay_full, decimal=5)

    def test_init(self):
        lens_model_list = [
            "TNFW",
            "TRIPLE_CHAMELEON",
            "SHEAR_GAMMA_PSI",
            "CURVED_ARC_CONST",
            "NFW_MC",
            "NFW_MC_ELLIPSE_POTENTIAL",
            "ARC_PERT",
            "MULTIPOLE",
            "MULTIPOLE_ELL",
            "CURVED_ARC_SPP",
        ]
        lensModel = SinglePlane(lens_model_list=lens_model_list)
        assert lensModel.func_list[0].param_names[0] == "Rs"

        lens_model_list = ["PERTURBER"]
        profile_kwargs_list = [{"profile": "EPL", "ra_0": 0.1, "dec_0": -0.1}]
        lens_model = SinglePlane(
            lens_model_list=lens_model_list, profile_kwargs_list=profile_kwargs_list
        )
        kwargs_lens = [
            {
                "theta_E": 1.2,
                "gamma": 1.7,
                "e1": 0.2,
                "e2": -0.07,
                "center_x": 0,
                "center_y": 0,
            }
        ]
        alpha_x, alpha_y = lens_model.alpha(0.1, -0.1, kwargs_lens)
        npt.assert_almost_equal(alpha_x, 0, decimal=10)
        npt.assert_almost_equal(alpha_y, 0, decimal=10)

    def test_alpha_scaling(self):
        """Test the behavior of scaling the deflection angle :return:"""
        x, y = 1, 0
        kwargs_lens = [{"theta_E": 1, "center_x": 0, "center_y": 0}]
        lens_model = SinglePlane(lens_model_list=["SIS"])
        alpha_x, alpha_y = lens_model.alpha(x, y, kwargs_lens)

        alpha_scaling = 0.5
        lens_model.change_redshift_scaling(alpha_scaling=alpha_scaling)
        alpha_x_scaled, alpha_y_scaled = lens_model.alpha(x, y, kwargs_lens)
        npt.assert_almost_equal(alpha_x_scaled, alpha_x * alpha_scaling)
        npt.assert_almost_equal(alpha_y_scaled, alpha_y * alpha_scaling)


class TestRaise(unittest.TestCase):
    def test_raise(self):
        """Check whether raises occurs if fastell4py is not installed.

        :return:
        """
        if bool_test is False:
            with self.assertRaises(ImportError):
                SinglePlane(lens_model_list=["PEMD"])
            with self.assertRaises(ImportError):
                SinglePlane(lens_model_list=["SPEMD"])
        else:
            SinglePlane(lens_model_list=["PEMD", "SPEMD"])


def test_alpha_scaling_of_single_lens():
    lens_model = SinglePlane(["SIS"], alpha_scaling=0.5)
    kwargs = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}]
    for func in [lens_model.potential, lens_model.alpha, lens_model.hessian]:
        npt.assert_allclose(func(1.0, 0.5, kwargs, k=0), func(1.0, 0.5, kwargs))


if __name__ == "__main__":
    pytest.main("-k TestLensModel")
