__author__ = "sibirrer"


import lenstronomy.Util.analysis_util as analysis_util
import lenstronomy.Util.util as util
from lenstronomy.LightModel.Profiles.gaussian import Gaussian, GaussianEllipse
import pytest
import numpy.testing as npt
import numpy as np
import unittest


class TestCorrelation(object):
    def setup_method(self):
        pass

    def test_radial_profile(self):
        x_grid, y_grid = util.make_grid(num_pix=20, delta_pix=1)
        profile = Gaussian()
        light_grid = profile.function(x_grid, y_grid, amp=1.0, sigma=5)
        I_r, r = analysis_util.radial_profile(
            light_grid, x_grid, y_grid, center_x=0, center_y=0, n=None
        )
        assert I_r[0] == 0

    def test_ellipticities(self):
        x_grid, y_grid = util.make_grid(num_pix=200, delta_pix=1)
        e1, e2 = 0.0, 0.1
        profile = GaussianEllipse()
        I_xy = profile.function(x_grid, y_grid, amp=1, sigma=10, e1=e1, e2=e2)
        e1_out, e2_out = analysis_util.ellipticities(I_xy, x_grid, y_grid)
        print(e1_out, e2_out)
        npt.assert_almost_equal(e1_out, e1, decimal=3)
        npt.assert_almost_equal(e2_out, e2, decimal=3)

        e1, e2 = 0.1, 0.0
        profile = GaussianEllipse()
        I_xy = profile.function(
            x_grid, y_grid, amp=100, sigma=10, e1=e1, e2=e2, center_x=1, center_y=-1
        )
        e1_out, e2_out = analysis_util.ellipticities(I_xy, x_grid, y_grid)
        print(e1_out, e2_out)
        npt.assert_almost_equal(e1_out, e1, decimal=3)
        npt.assert_almost_equal(e2_out, e2, decimal=3)

    def test_half_light_radius(self):
        x_grid, y_grid = util.make_grid(num_pix=10, delta_pix=1)
        lens_light = np.zeros_like(x_grid)
        r_half = analysis_util.half_light_radius(
            lens_light, x_grid, y_grid, center_x=0, center_y=0
        )
        assert r_half == -1

    @pytest.mark.parametrize(
        "light, expected",
        [
            ([4.0, 3.0, 0.0, 0.0], 0.0),
            ([3.0, 3.0, 0.0, -2.0], 0.25),
            ([0.0, 1.0, 2.0, 0.0], 0.252),
            ([0.0, 0.0, 0.0, 1.0], 1.0),
        ],
    )
    def test_half_light_radius_grid(self, light, expected):
        # Sample radii in steps of 1 / 500, requiring strictly over half the flux.
        x = np.array([1.0, 1.25, 1.251, 2.0])
        y = np.full_like(x, -2.0)
        image = np.array(light)
        radius = analysis_util.half_light_radius(
            image, x, y, center_x=1.0, center_y=-2.0
        )
        assert radius == expected
        npt.assert_array_equal(image, light)

    def test_bic_model(self):
        bic = analysis_util.bic_model(0, np.e, 1)
        npt.assert_almost_equal(bic, 1, decimal=8)

    def test_azimuthalAverage(self):
        num_pix = 101
        x_grid, y_grid = util.make_grid(num_pix=num_pix, delta_pix=1)
        e1, e2 = 0.0, 0.0
        profile = GaussianEllipse()
        kwargs_profile = {"amp": 1, "sigma": 50, "e1": e1, "e2": e2}
        I_xy = profile.function(x_grid, y_grid, **kwargs_profile)
        I_xy = util.array2image(I_xy)
        I_r, r_new = analysis_util.azimuthal_average(I_xy, center=None)
        # r = np.linspace(start=0.5, stop=len(I_r) + 0.5, num=len(I_r))

        # r = np.linspace(start=1, stop=len(I_r), num=len(I_r))
        # npt.assert_almost_equal(r_new, r, decimal=5)
        I_r_true = profile.function(0, r_new, **kwargs_profile)
        # I_r_true_new = profile.function(0, r, **kwargs_profile)
        npt.assert_almost_equal(I_r / I_r_true, 1, decimal=2)

        r = np.sqrt(x_grid**2 + y_grid**2)
        r_max = np.max(r)
        I_xy = np.sin(r / r_max * (2 * np.pi))
        I_xy = util.array2image(I_xy)
        I_r, r_new = analysis_util.azimuthal_average(I_xy, center=None)
        I_r_true = np.sin(r_new / r_max * (2 * np.pi))
        # import matplotlib.pyplot as plt
        # plt.plot(r_new, I_r_true, label='true', alpha=0.5)
        # plt.plot(r_new, I_r, label='computed r old', alpha=0.5)
        # plt.legend()
        # plt.show()

        npt.assert_almost_equal(I_r[10:], I_r_true[10:], decimal=1)

    def test_azimuthal_average_non_square(self):
        for ny, nx in [(61, 101), (101, 61)]:
            y, x = np.indices((ny, nx))
            r = np.hypot(x - (nx - 1) / 2.0, y - (ny - 1) / 2.0)
            # a ring around the image center fills exactly one radial bin
            image = (r.astype(int) == 10).astype(float)
            I_r, _ = analysis_util.azimuthal_average(image)
            npt.assert_almost_equal(np.max(I_r), 1, decimal=8)
            npt.assert_almost_equal(np.sum(I_r), 1, decimal=8)

    def test_profile_center(self):
        kwargs_list = [{"center_x": 1, "center_y": 0}]
        center_x, center_y = analysis_util.profile_center(kwargs_list=kwargs_list)
        assert center_x == 1
        assert center_y == 0


class TestRaise(unittest.TestCase):
    def test_raise(self):
        with self.assertRaises(ValueError):
            kwargs_list = [{}]
            analysis_util.profile_center(kwargs_list=kwargs_list)


if __name__ == "__main__":
    pytest.main()
