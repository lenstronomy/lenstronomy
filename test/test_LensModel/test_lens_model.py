__author__ = "sibirrer"

import numpy as np
import numpy.testing as npt
import pytest
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.MultiPlane.multi_plane import MultiPlane
from lenstronomy.LensModel.Profiles.nfw import NFW
from lenstronomy.LensModel.Profiles.tnfw import TNFW
from lenstronomy.Util.util import make_grid

import unittest


class TestLensModel(object):
    """Tests the source model routines."""

    def setup_method(self):
        self.lensModel = LensModel(["GAUSSIAN_POTENTIAL"])
        self.kwargs = [
            {
                "amp": 1.0,
                "sigma_x": 2.0,
                "sigma_y": 2.0,
                "center_x": 0.0,
                "center_y": 0.0,
            }
        ]

    def test_init(self):
        lens_model_list = [
            "FLEXION",
            "SIS_TRUNCATED",
            "SERSIC",
            "SERSIC_ELLIPSE_KAPPA",
            "SERSIC_ELLIPSE_GAUSS_DEC",
            "NFW_ELLIPSE_GAUSS_DEC",
            "SERSIC_ELLIPSE_POTENTIAL",
            "CTNFW_GAUSS_DEC",
            "PJAFFE",
            "PJAFFE_ELLIPSE_POTENTIAL",
            "HERNQUIST_ELLIPSE_POTENTIAL",
            "INTERPOL",
            "INTERPOL_SCALED",
            "SHAPELETS_POLAR",
            "DIPOLE",
            "GAUSSIAN_ELLIPSE_KAPPA",
            "GAUSSIAN_ELLIPSE_POTENTIAL",
            "GNFW",
            "GNFW_ELLIPSE_GAUSS_DEC",
            "MULTI_GAUSSIAN",
            "MULTI_GAUSSIAN_ELLIPSE_KAPPA",
            "MULTI_GAUSSIAN_ELLIPSE_POTENTIAL",
            "CHAMELEON",
            "DOUBLE_CHAMELEON",
        ]

        lensModel = LensModel(lens_model_list)
        assert len(lensModel.lens_model_list) == len(lens_model_list)

        lens_model_list = ["NFW"]
        lensModel = LensModel(lens_model_list)
        x, y = 0.2, 1
        kwargs = [{"alpha_Rs": 1, "Rs": 0.5, "center_x": 0, "center_y": 0}]
        value = lensModel.potential(x, y, kwargs)
        nfw_interp = NFW(interpol=True)
        value_interp_lookup = nfw_interp.function(x, y, **kwargs[0])
        npt.assert_almost_equal(value, value_interp_lookup, decimal=4)

        lensModel = LensModel(lens_model_list, z_source_convention=5, z_lens=0.2)
        assert lensModel.z_source == 5

    def test_use_jax(self):
        try:
            import jax

            jax.config.update("jax_enable_x64", True)
            from jaxtronomy.LensModel.Profiles.nfw import NFW as NFW_jax
            from jaxtronomy.LensModel.Profiles.tnfw import TNFW as TNFW_jax

            test_jax = True
        except:
            test_jax = False
        if test_jax:
            x = np.array([1.0, 2.0])
            y = np.array([1.5, 2.5])
            kwargs_lens = [
                {"Rs": 0.5, "alpha_Rs": 0.7},
                {"Rs": 0.5, "alpha_Rs": 0.7, "r_trunc": 0.9},
            ]

            # Tests that the jaxtronomy profiles are being used
            lensModel = LensModel(["NFW", "TNFW"], use_jax=True)
            assert isinstance(lensModel.lens_model.func_list[0], NFW_jax)
            assert isinstance(lensModel.lens_model.func_list[1], TNFW_jax)

            # Tests that the result is converted back from jax array to np array
            result = lensModel.potential(x, y, kwargs_lens)
            assert isinstance(result, np.ndarray)
            result = lensModel.potential(x, y, kwargs_lens, k=1)
            assert isinstance(result, np.ndarray)

            resultx, resulty = lensModel.ray_shooting(x, y, kwargs_lens)
            assert isinstance(resultx, np.ndarray) and isinstance(resulty, np.ndarray)

            fxx, fxy, fyx, fyy = lensModel.hessian(x, y, kwargs_lens)
            assert isinstance(fxx, np.ndarray)
            assert isinstance(fxy, np.ndarray)
            assert isinstance(fyx, np.ndarray)
            assert isinstance(fyy, np.ndarray)

            # Tests other options for use_jax
            lensModel = LensModel(["NFW", "TNFW"], use_jax=[True, False])
            assert isinstance(lensModel.lens_model.func_list[0], NFW_jax)
            assert isinstance(lensModel.lens_model.func_list[1], TNFW)

            lensModel = LensModel(["NFW", "TNFW"], use_jax=False)
            assert isinstance(lensModel.lens_model.func_list[0], NFW)
            assert isinstance(lensModel.lens_model.func_list[1], TNFW)

            # Tests use_jax for multiplane
            lensModel = LensModel(
                ["NFW", "TNFW"],
                lens_redshift_list=[1, 1],
                z_source=1.3,
                multi_plane=True,
                use_jax=True,
            )
            assert isinstance(
                lensModel.lens_model.multi_plane_base.func_list[0], NFW_jax
            )
            assert isinstance(
                lensModel.lens_model.multi_plane_base.func_list[1], TNFW_jax
            )

            # Tests that the result is converted back from jax array to np array
            result = lensModel.arrival_time(x, y, kwargs_lens)
            assert isinstance(result, np.ndarray)

            resultx, resulty = lensModel.ray_shooting(x, y, kwargs_lens)
            assert isinstance(resultx, np.ndarray) and isinstance(resulty, np.ndarray)

            fxx, fxy, fyx, fyy = lensModel.hessian(x, y, kwargs_lens)
            assert isinstance(fxx, np.ndarray)
            assert isinstance(fxy, np.ndarray)
            assert isinstance(fyx, np.ndarray)
            assert isinstance(fyy, np.ndarray)

            lensModel = LensModel(
                ["NFW", "TNFW"],
                lens_redshift_list=[1, 1],
                z_source=1.3,
                multi_plane=True,
                use_jax=[False, True],
            )
            assert isinstance(lensModel.lens_model.multi_plane_base.func_list[0], NFW)
            assert isinstance(
                lensModel.lens_model.multi_plane_base.func_list[1], TNFW_jax
            )

            lensModel = LensModel(
                ["NFW", "TNFW"],
                lens_redshift_list=[1, 1],
                z_source=1.3,
                multi_plane=True,
                use_jax=False,
            )
            assert isinstance(lensModel.lens_model.multi_plane_base.func_list[0], NFW)
            assert isinstance(lensModel.lens_model.multi_plane_base.func_list[1], TNFW)

    def test_info(self):
        lens_model_list = [
            "FLEXION",
            "SIS_TRUNCATED",
            "SERSIC",
            "SERSIC_ELLIPSE_KAPPA",
            "SERSIC_ELLIPSE_GAUSS_DEC",
            "NFW_ELLIPSE_GAUSS_DEC",
            "SERSIC_ELLIPSE_POTENTIAL",
            "CTNFW_GAUSS_DEC",
            "PJAFFE",
            "PJAFFE_ELLIPSE_POTENTIAL",
            "HERNQUIST_ELLIPSE_POTENTIAL",
            "INTERPOL",
            "INTERPOL_SCALED",
            "SHAPELETS_POLAR",
            "DIPOLE",
            "GAUSSIAN_ELLIPSE_KAPPA",
            "GAUSSIAN_ELLIPSE_POTENTIAL",
            "MULTI_GAUSSIAN",
            "MULTI_GAUSSIAN_ELLIPSE_KAPPA",
            "MULTI_GAUSSIAN_ELLIPSE_POTENTIAL",
            "CHAMELEON",
            "DOUBLE_CHAMELEON",
            "GreenBoschNFW",
        ]
        lens_model = LensModel(lens_model_list=lens_model_list)
        lens_model.info()

        # Testing the multiplane version
        lens_model2 = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            lens_redshift_list=[0.5] * len(lens_model_list),
            z_source=1.5,
        )
        lens_model2.info()

    def test_kappa(self):
        lensModel = LensModel(lens_model_list=["CONVERGENCE"])
        kappa_ext = 0.5
        kwargs = [{"kappa": kappa_ext}]
        output = lensModel.kappa(x=1.0, y=1.0, kwargs=kwargs)
        assert output == kappa_ext

    def test_potential(self):
        output = self.lensModel.potential(x=1.0, y=1.0, kwargs=self.kwargs)
        npt.assert_almost_equal(output, 0.77880078307140488 / (8 * np.pi), decimal=8)
        # assert output == 0.77880078307140488/(8*np.pi)

    def test_alpha(self):
        output1, output2 = self.lensModel.alpha(x=1.0, y=1.0, kwargs=self.kwargs)
        npt.assert_almost_equal(output1, -0.19470019576785122 / (8 * np.pi), decimal=8)
        npt.assert_almost_equal(output2, -0.19470019576785122 / (8 * np.pi), decimal=8)
        # assert output1 == -0.19470019576785122/(8*np.pi)
        # assert output2 == -0.19470019576785122/(8*np.pi)

        output1_diff, output2_diff = self.lensModel.alpha(
            x=1.0, y=1.0, kwargs=self.kwargs, diff=0.00001
        )
        npt.assert_almost_equal(output1_diff, output1, decimal=5)
        npt.assert_almost_equal(output2_diff, output2, decimal=5)

    def test_gamma(self):
        lensModel = LensModel(lens_model_list=["SHEAR"])
        gamma1, gamm2 = 0.1, -0.1
        kwargs = [{"gamma1": gamma1, "gamma2": gamm2}]
        e1_out, e2_out = lensModel.gamma(x=1.0, y=1.0, kwargs=kwargs)
        assert e1_out == gamma1
        assert e2_out == gamm2

        output1, output2 = self.lensModel.gamma(x=1.0, y=1.0, kwargs=self.kwargs)
        assert output1 == 0
        assert output2 == 0.048675048941962805 / (8 * np.pi)

    def test_magnification(self):
        output = self.lensModel.magnification(x=1.0, y=1.0, kwargs=self.kwargs)
        assert output == 0.98848384784633392

    def test_flexion(self):
        lensModel = LensModel(lens_model_list=["CONVERGENCE", "FLEXION"])
        g1, g2, g3, g4 = 0.01, 0.02, 0.03, 0.04
        kwargs = [{"kappa": 0.1}, {"g1": g1, "g2": g2, "g3": g3, "g4": g4}]
        f_xxx, f_xxy, f_xyy, f_yyy = lensModel.flexion(
            x=100.0, y=100.0, kwargs=kwargs, hessian_diff=False
        )
        npt.assert_almost_equal(f_xxx, g1, decimal=8)
        npt.assert_almost_equal(f_xxy, g2, decimal=8)
        npt.assert_almost_equal(f_xyy, g3, decimal=8)
        npt.assert_almost_equal(f_yyy, g4, decimal=8)

        f_xxx, f_xxy, f_xyy, f_yyy = lensModel.flexion(
            x=100.0, y=100.0, kwargs=kwargs, diff=0.0001, hessian_diff=True
        )
        npt.assert_almost_equal(f_xxx, g1, decimal=4)
        npt.assert_almost_equal(f_xxy, g2, decimal=4)
        npt.assert_almost_equal(f_xyy, g3, decimal=4)
        npt.assert_almost_equal(f_yyy, g4, decimal=4)

    def test_ray_shooting(self):
        delta_x, delta_y = self.lensModel.ray_shooting(x=1.0, y=1.0, kwargs=self.kwargs)
        npt.assert_almost_equal(
            delta_x, 1 + 0.19470019576785122 / (8 * np.pi), decimal=8
        )
        npt.assert_almost_equal(
            delta_y, 1 + 0.19470019576785122 / (8 * np.pi), decimal=8
        )
        # assert delta_x == 1 + 0.19470019576785122/(8*np.pi)
        # assert delta_y == 1 + 0.19470019576785122/(8*np.pi)

    def test_arrival_time(self):
        z_lens = 0.5
        z_source = 1.5
        x_image, y_image = 1.0, 0.0
        lensModel = LensModel(
            lens_model_list=["SIS"],
            multi_plane=True,
            lens_redshift_list=[z_lens],
            z_source=z_source,
        )
        kwargs = [{"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0}]
        arrival_time_mp = lensModel.arrival_time(x_image, y_image, kwargs)
        lensModel_sp = LensModel(
            lens_model_list=["SIS"], z_source=z_source, z_lens=z_lens
        )
        arrival_time_sp = lensModel_sp.arrival_time(x_image, y_image, kwargs)
        npt.assert_almost_equal(arrival_time_sp, arrival_time_mp, decimal=8)

    def test_fermat_potential(self):
        z_lens = 0.5
        z_source = 1.5
        x_image, y_image = 1.0, 0.0
        lensModel = LensModel(
            lens_model_list=["SIS"],
            multi_plane=True,
            lens_redshift_list=[z_lens],
            z_lens=z_lens,
            z_source=z_source,
        )
        kwargs = [{"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0}]
        fermat_pot = lensModel.fermat_potential(x_image, y_image, kwargs)
        arrival_time = lensModel.arrival_time(x_image, y_image, kwargs)
        arrival_time_from_fermat_pot = lensModel._lensCosmo.time_delay_units(fermat_pot)
        npt.assert_almost_equal(arrival_time_from_fermat_pot, arrival_time, decimal=8)

    def test_curl(self):
        z_lens_list = [0.2, 0.8]
        z_source = 1.5
        lensModel = LensModel(
            lens_model_list=["SIS", "SIS"],
            multi_plane=True,
            lens_redshift_list=z_lens_list,
            z_source=z_source,
        )
        kwargs = [
            {"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0},
            {"theta_E": 0.0, "center_x": 0.0, "center_y": 0.2},
        ]

        curl = lensModel.curl(x=1, y=1, kwargs=kwargs)
        assert curl == 0

        kwargs = [
            {"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0},
            {"theta_E": 1.0, "center_x": 0.0, "center_y": 0.2},
        ]

        curl = lensModel.curl(x=1, y=1, kwargs=kwargs)
        assert curl != 0

    def test_hessian_differentials(self):
        """Routine to test the private numerical differentials, both cross and square
        methods in the infinitesimal regime."""
        lens_model = LensModel(lens_model_list=["SIS"])
        kwargs = [{"theta_E": 1, "center_x": 0.01, "center_y": 0}]
        x, y = make_grid(num_pix=10, delta_pix=0.2)
        diff = 0.0000001
        f_xx_sq, f_xy_sq, f_yx_sq, f_yy_sq = lens_model.hessian(
            x, y, kwargs, diff=diff, diff_method="square"
        )
        f_xx_cr, f_xy_cr, f_yx_cr, f_yy_cr = lens_model.hessian(
            x, y, kwargs, diff=diff, diff_method="cross"
        )
        f_xx, f_xy, f_yx, f_yy = lens_model.hessian(x, y, kwargs, diff=None)
        npt.assert_almost_equal(f_xx_cr, f_xx, decimal=5)
        npt.assert_almost_equal(f_xy_cr, f_xy, decimal=5)
        npt.assert_almost_equal(f_yx_cr, f_yx, decimal=5)
        npt.assert_almost_equal(f_yy_cr, f_yy, decimal=5)

        npt.assert_almost_equal(f_xx_sq, f_xx, decimal=5)
        npt.assert_almost_equal(f_xy_sq, f_xy, decimal=5)
        npt.assert_almost_equal(f_yx_sq, f_yx, decimal=5)
        npt.assert_almost_equal(f_yy_sq, f_yy, decimal=5)

    def test_hessian_z1z2(self):
        z_source = 1.5
        lens_model_list = ["SIS"]
        kwargs_lens = [{"theta_E": 1}]
        redshift_list = [0.5]
        lensModel = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            lens_redshift_list=redshift_list,
            z_source=z_source,
        )
        z1, z2 = 0.5, 1.5
        theta_x, theta_y = np.linspace(start=-1, stop=1, num=10), np.linspace(
            start=-1, stop=1, num=10
        )

        f_xx, f_xy, f_yx, f_yy = lensModel.hessian_z1z2(
            z1, z2, theta_x, theta_y, kwargs_lens
        )
        # Use the method in multi_plane.hessian_z1z2 as a comparison
        multi_plane = MultiPlane(
            z_source=1.5,
            lens_model_list=lens_model_list,
            lens_redshift_list=redshift_list,
            z_interp_stop=3,
            cosmo_interp=False,
        )
        (
            f_xx_expected,
            f_xy_expected,
            f_yx_expected,
            f_yy_expected,
        ) = multi_plane.hessian_z1z2(
            z1=z1, z2=z2, theta_x=theta_x, theta_y=theta_y, kwargs_lens=kwargs_lens
        )
        npt.assert_almost_equal(f_xx, f_xx_expected, decimal=5)
        npt.assert_almost_equal(f_xy, f_xy_expected, decimal=5)
        npt.assert_almost_equal(f_yx, f_yx_expected, decimal=5)
        npt.assert_almost_equal(f_yy, f_yy_expected, decimal=5)

    def test_change_source_redshift(self):
        """Testing changing source redshift agrees with multi-plane model.

        :return:
        """
        z_lens = 0.5
        z_source_convention = 2
        z_source_new = 1
        lens_model_mp = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            lens_redshift_list=[z_lens],
            z_source_convention=z_source_convention,
            z_source=z_source_new,
            multi_plane=True,
        )
        lens_model_sp = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            multi_plane=False,
            z_source=z_source_convention,
        )
        lens_model_sp.change_source_redshift(z_source=z_source_new)
        kwargs_lens = [{"theta_E": 1, "center_x": 0, "center_y": 0}]
        x, y = 1, 0
        beta_x_mp, beta_y_mp = lens_model_mp.ray_shooting(x, y, kwargs_lens)
        beta_x_sp, beta_y_sp = lens_model_sp.ray_shooting(x, y, kwargs_lens)
        npt.assert_almost_equal(beta_x_sp, beta_x_mp, decimal=5)
        npt.assert_almost_equal(beta_y_sp, beta_y_mp, decimal=5)
        dt_mp = lens_model_mp.arrival_time(x, y, kwargs_lens=kwargs_lens)
        dt_sp = lens_model_sp.arrival_time(x, y, kwargs_lens=kwargs_lens)
        npt.assert_almost_equal(dt_sp, dt_mp, decimal=5)

        # test directly with initialization
        lens_model_sp = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            multi_plane=False,
            z_source=z_source_new,
        )

        beta_x_mp, beta_y_mp = lens_model_mp.ray_shooting(x, y, kwargs_lens)
        beta_x_sp, beta_y_sp = lens_model_sp.ray_shooting(x, y, kwargs_lens)
        npt.assert_almost_equal(beta_x_sp, beta_x_mp, decimal=5)
        npt.assert_almost_equal(beta_y_sp, beta_y_mp, decimal=5)
        dt_mp = lens_model_mp.arrival_time(x, y, kwargs_lens=kwargs_lens)
        dt_sp = lens_model_sp.arrival_time(x, y, kwargs_lens=kwargs_lens)
        npt.assert_almost_equal(dt_sp, dt_mp, decimal=5)

        # Multiplane
        lens_model_mp_new = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            lens_redshift_list=[z_lens],
            z_source_convention=z_source_convention,
            z_source=z_source_convention,
            multi_plane=True,
        )
        # lens_model_mp_new.change_source_redshift(z_source=z_source_new)
        lens_model_mp_new.change_source_redshift(z_source=z_source_new + 1)
        lens_model_mp_new.change_source_redshift(z_source=z_source_new)
        beta_x_mp, beta_y_mp = lens_model_mp.ray_shooting(x, y, kwargs_lens)
        beta_x_sp, beta_y_sp = lens_model_mp_new.ray_shooting(x, y, kwargs_lens)
        npt.assert_almost_equal(beta_x_sp, beta_x_mp, decimal=5)
        npt.assert_almost_equal(beta_y_sp, beta_y_mp, decimal=5)
        dt_mp = lens_model_mp.arrival_time(x, y, kwargs_lens=kwargs_lens)
        dt_sp = lens_model_mp_new.arrival_time(x, y, kwargs_lens=kwargs_lens)
        npt.assert_almost_equal(dt_sp, dt_mp, decimal=5)
        lens_model_mp_new.change_source_redshift(z_source=z_source_new)

        # initialize a lens model with the wrong source redshift and then change it to the right one
        # (while having the correct z_source_convention)
        z_source = 2
        lens_model_new = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            z_source=3,
            multi_plane=False,
        )
        lens_model = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            z_source=z_source,
            multi_plane=False,
        )
        lens_model_new.change_source_redshift(z_source=z_source)
        beta_x, beta_y = lens_model.ray_shooting(1, 1, kwargs_lens)
        beta_x_new, beta_y_new = lens_model_new.ray_shooting(1, 1, kwargs_lens)
        npt.assert_almost_equal(beta_x_new, beta_x, decimal=8)
        npt.assert_almost_equal(beta_y_new, beta_y, decimal=8)

    def test_change_source_redshift_cosmo_interp(self):
        """The interpolated distances reach a source behind the previous one."""
        kwargs_model = {
            "lens_model_list": ["SIS", "SIS"],
            "lens_redshift_list": [0.5, 1.0],
            "z_source_convention": 1.5,
            "multi_plane": True,
            "cosmo_interp": True,
        }
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0, "center_y": 0},
            {"theta_E": 0.3, "center_x": 0.4, "center_y": 0.3},
        ]
        lens_model = LensModel(z_source=1.5, **kwargs_model)
        for z_source in [2.5, 1.5]:
            lens_model.change_source_redshift(z_source)
            lens_model_new = LensModel(z_source=z_source, **kwargs_model)
            assert lens_model.z_source == z_source
            npt.assert_allclose(
                lens_model.ray_shooting(1.5, 0.2, kwargs_lens),
                lens_model_new.ray_shooting(1.5, 0.2, kwargs_lens),
                rtol=1e-8,
            )

    def _models_and_kwargs(self, multi_plane):
        """Function that creates a lens model for a cosmology, and its parameters."""
        kwargs_model = {
            "lens_model_list": ["SIS", "SIS"],
            "z_lens": 0.5,
            "z_source": 2.0,
            "z_source_convention": 2.0,
        }
        if multi_plane:
            kwargs_model.update({"multi_plane": True, "lens_redshift_list": [0.5, 1.0]})
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0, "center_y": 0},
            {"theta_E": 0.3, "center_x": 0.4, "center_y": 0.3},
        ]
        return lambda cosmo: LensModel(cosmo=cosmo, **kwargs_model), kwargs_lens

    @pytest.mark.parametrize("multi_plane", [False, True])
    def test_stored_distances_cosmology(self, multi_plane):
        """The distances to a source redshift are not used for another cosmology."""
        from astropy.cosmology import FlatLambdaCDM

        make_model, kwargs_lens = self._models_and_kwargs(multi_plane)
        cosmo_a, cosmo_b = FlatLambdaCDM(70, Om0=0.3), FlatLambdaCDM(75, Om0=0.6)

        def _set_background_cosmo(lens_model, cosmo):
            lens_model.cosmo = cosmo
            lens_model.lens_model.set_background_cosmo(cosmo)

        updates = [LensModel.update_cosmology]
        if multi_plane:
            # keeps the MultiPlane instance
            updates.append(_set_background_cosmo)
        for update in updates:
            lens_model = make_model(cosmo_a)
            for cosmo in [cosmo_a, cosmo_b, cosmo_a]:
                update(lens_model, cosmo)
                for z_source in [1.5, 1.2, 1.5]:
                    expected = make_model(cosmo)
                    expected.change_source_redshift(z_source)
                    with lens_model.temporary_source_redshift(z_source):
                        npt.assert_array_equal(
                            lens_model.ray_shooting(1.5, 0.2, kwargs_lens),
                            expected.ray_shooting(1.5, 0.2, kwargs_lens),
                        )
                        assert lens_model.arrival_time(
                            1.5, 0.2, kwargs_lens
                        ) == expected.arrival_time(1.5, 0.2, kwargs_lens)
                        assert lens_model.ddt_scaling == expected.ddt_scaling
                npt.assert_array_equal(
                    lens_model.ray_shooting(1.5, 0.2, kwargs_lens),
                    make_model(cosmo).ray_shooting(1.5, 0.2, kwargs_lens),
                )

    @pytest.mark.parametrize("multi_plane", [False, True])
    def test_stored_distances(self, multi_plane, monkeypatch):
        """The distances to a source redshift are only computed once."""
        from astropy.cosmology import FlatLambdaCDM

        make_model, kwargs_lens = self._models_and_kwargs(multi_plane)
        cosmo = FlatLambdaCDM(70, Om0=0.3)
        lens_model = make_model(cosmo)

        calls = []
        distance = FlatLambdaCDM.angular_diameter_distance

        def _count(self, *args):
            calls.append(args)
            return distance(self, *args)

        monkeypatch.setattr(FlatLambdaCDM, "angular_diameter_distance", _count)
        for i in range(3):
            with lens_model.temporary_source_redshift(1.5):
                beta = lens_model.ray_shooting(1.5, 0.2, kwargs_lens)
            if i == 0:
                assert len(calls) > 0
                calls.clear()
        assert len(calls) == 0

        # the number of stored redshifts is limited
        for z_source in np.linspace(1.1, 1.9, 120):
            with lens_model.temporary_source_redshift(z_source):
                pass
        assert len(lens_model._stored_source_scalings) <= 100
        if multi_plane:
            assert len(lens_model.lens_model._stored_source_distances) <= 100
        with lens_model.temporary_source_redshift(1.5):
            npt.assert_array_equal(lens_model.ray_shooting(1.5, 0.2, kwargs_lens), beta)

    def test_update_cosmology(self):
        from astropy.cosmology import FlatwCDM

        cosmo = FlatwCDM(H0=67, Om0=0.3, w0=-0.8)
        cosmo_new = FlatwCDM(H0=73, Om0=0.3, w0=-1)

        z_lens = 0.5
        z_source_convention = 2
        z_source_new = 1
        kwargs_lens = [{"theta_E": 1, "center_x": 0, "center_y": 0}]
        # multi-plane lens model
        lens_model = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            lens_redshift_list=[z_lens],
            z_source_convention=z_source_convention,
            z_source=z_source_new,
            multi_plane=True,
            cosmo=cosmo,
        )
        lens_model_new = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            lens_redshift_list=[z_lens],
            z_source_convention=z_source_convention,
            z_source=z_source_new,
            multi_plane=True,
            cosmo=cosmo_new,
        )
        lens_model.update_cosmology(cosmo=cosmo_new)
        dt = lens_model.arrival_time(1, 1, kwargs_lens=kwargs_lens)
        dt_new = lens_model_new.arrival_time(1, 1, kwargs_lens=kwargs_lens)
        npt.assert_almost_equal(dt, dt_new, decimal=5)

        # single-plane lens model
        lens_model = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            multi_plane=False,
            z_source=z_source_convention,
            cosmo=cosmo,
        )
        lens_model_new = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            multi_plane=False,
            z_source=z_source_convention,
            cosmo=cosmo_new,
        )
        lens_model.update_cosmology(cosmo=cosmo_new)
        dt = lens_model.arrival_time(1, 1, kwargs_lens=kwargs_lens)
        dt_new = lens_model_new.arrival_time(1, 1, kwargs_lens=kwargs_lens)
        npt.assert_almost_equal(dt, dt_new, decimal=5)

        # test that default cosmological parameters result in the expected value with non-standard cosmology
        lens_model_new = LensModel(
            lens_model_list=["SIS"],
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            multi_plane=False,
            z_source=z_source_convention,
            cosmo=None,
            cosmology_model="FlatwCDM",
        )
        assert lens_model_new.cosmo.H0.value == 70
        assert lens_model_new.cosmo.Om0 == 0.3
        assert lens_model_new.cosmo.w0 == -1

    def test_update_distances(self):
        from astropy.cosmology import FlatLambdaCDM

        kwargs_lens = [{"theta_E": 1, "center_x": 0, "center_y": 0}]
        kwargs_special = {"H0": 60, "Om0": 0.6}

        def _lens_model(Om0=0.3, H0=70, **kwargs):
            return LensModel(
                lens_model_list=["SIS"],
                z_lens=0.5,
                z_source=1,
                z_source_convention=2,
                cosmo=FlatLambdaCDM(H0=H0, Om0=Om0),
                **kwargs
            )

        def _results(lens_model):
            return [
                *lens_model.ray_shooting(1.5, 0.2, kwargs_lens),
                lens_model.arrival_time(1.5, 0.2, kwargs_lens),
                lens_model.ddt_scaling,
            ]

        kwargs_multi_plane = {"multi_plane": True, "lens_redshift_list": [0.5]}
        for kwargs in [{}, kwargs_multi_plane]:
            initial = _results(_lens_model(**kwargs))
            expected = _results(_lens_model(**kwargs_special, **kwargs))
            assert abs(expected[0] - initial[0]) > 1e-3

            lens_model = _lens_model(cosmology_sampling=True, **kwargs)
            lens_model.update_distances(None)
            npt.assert_array_equal(_results(lens_model), initial)
            lens_model.update_distances(kwargs_special)
            npt.assert_allclose(_results(lens_model), expected, rtol=1e-10)
            # keeps the last cosmology
            lens_model.update_distances(None)
            npt.assert_allclose(_results(lens_model), expected, rtol=1e-10)

            # no effect without cosmology_sampling
            lens_model = _lens_model(**kwargs)
            lens_model.update_distances(kwargs_special)
            npt.assert_array_equal(_results(lens_model), initial)

        # interpolated distances are interpolated again
        kwargs_interp = {"cosmo_interp": True, **kwargs_multi_plane}
        lens_model = _lens_model(**kwargs_interp)
        lens_model.update_cosmology(FlatLambdaCDM(**kwargs_special))
        expected = _results(_lens_model(**kwargs_special, **kwargs_interp))
        npt.assert_allclose(_results(lens_model), expected, rtol=1e-10)

    def test_update_cosmology_after_solver(self):
        """The solver leaves the lens model in the static mode if it finds no candidates
        for images.

        The parameters it used are not kept for the next cosmology.
        """
        from astropy.cosmology import FlatLambdaCDM
        from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

        def _lens_model(cosmo):
            return LensModel(
                ["NIE"],
                lens_redshift_list=[0.5],
                z_source=1,
                multi_plane=True,
                cosmo=cosmo,
            )

        kwargs_lens = [{"theta_E": 0.3, "e1": 0.1, "e2": 0.0, "s_scale": 0.5}]
        kwargs_lens_new = [{"theta_E": 1.0, "e1": 0.1, "e2": 0.0, "s_scale": 0.1}]
        cosmo_new = FlatLambdaCDM(H0=60, Om0=0.6)

        lens_model = _lens_model(FlatLambdaCDM(H0=70, Om0=0.3))
        x, y = LensEquationSolver(lens_model).image_position_from_source(
            0, 20, kwargs_lens, min_distance=0.1, search_window=5
        )
        assert len(x) == 0
        lens_model.update_cosmology(cosmo_new)
        npt.assert_allclose(
            lens_model.ray_shooting(1.5, 0.2, kwargs_lens_new),
            _lens_model(cosmo_new).ray_shooting(1.5, 0.2, kwargs_lens_new),
            rtol=1e-10,
        )

    def test_check_parameters(self):
        lens_model = LensModel(lens_model_list=["SIS"])
        # check_parameters
        kwargs_list = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}]
        lens_model.check_parameters(kwargs_list)
        kwargs_list_add = [
            {"theta_E": 1.0, "center_x": 0, "center_y": 0, "not_a_parameter": 1}
        ]
        kwargs_list_remove = [{"center_x": 0, "center_y": 0}]
        kwargs_list_too_long = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}, {}]
        npt.assert_raises(ValueError, lens_model.check_parameters, kwargs_list_add)
        npt.assert_raises(ValueError, lens_model.check_parameters, kwargs_list_remove)
        npt.assert_raises(ValueError, lens_model.check_parameters, kwargs_list_too_long)


class TestRaise(unittest.TestCase):
    def test_raise(self):
        with self.assertRaises(ValueError):
            kwargs = [{"alpha_Rs": 1, "Rs": 0.5, "center_x": 0, "center_y": 0}]
            lensModel = LensModel(
                ["NFW"], multi_plane=True, lens_redshift_list=[1], z_source=2
            )
            f_x, f_y = lensModel.alpha(1, 1, kwargs, diff=0.0001)
        with self.assertRaises(ValueError):
            lensModel = LensModel(["NFW"], multi_plane=True, lens_redshift_list=[1])
        with self.assertRaises(ValueError):
            kwargs = [{"alpha_Rs": 1, "Rs": 0.5, "center_x": 0, "center_y": 0}]
            lensModel = LensModel(["NFW"], multi_plane=False)
            t_arrival = lensModel.arrival_time(1, 1, kwargs)
        with self.assertRaises(ValueError):
            z_lens = 0.5
            z_source = 1.5
            x_image, y_image = 1.0, 0.0
            lensModel = LensModel(
                lens_model_list=["SIS"],
                multi_plane=True,
                lens_redshift_list=[z_lens],
                z_source=z_source,
            )
            kwargs = [{"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0}]
            fermat_pot = lensModel.fermat_potential(x_image, y_image, kwargs)
        with self.assertRaises(ValueError):
            lens_model = LensModel(lens_model_list=["SIS"])
            kwargs = [{"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0}]
            lens_model.hessian(0, 0, kwargs, diff=0.001, diff_method="bad")

        with self.assertRaises(ValueError):
            lens_model = LensModel(lens_model_list=["LOS", "LOS_MINIMAL"])
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["EPL", "NFW"], multi_plane=True, z_source=1.0
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["EPL", "NFW"],
                multi_plane=True,
                lens_redshift_list=[0.5, 0.5],
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["LOS", "EPL", "NFW"],
                multi_plane=True,
                z_source=1.0,
                lens_redshift_list=[0.5, 0.5, 0.5],
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["LOS_MINIMAL", "SIS", "GAUSSIAN_POTENTIAL"],
                multi_plane=True,
                z_source=1.0,
                lens_redshift_list=[0.5, 0.5, 0.5],
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=[
                    "LOS",
                    "LOS_FLEXION",
                ],  # NH: more permutations exist but let's be content w testing one
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["LOS_FLEXION", "LOS_FLEXION_MINIMAL"],
            )
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["LOS_FLEXION_MINIMAL", "SIS", "GAUSSIAN_POTENTIAL"],
                multi_plane=True,
                z_source=1.0,
                lens_redshift_list=[0.5, 0.5, 0.5],
            )
        with self.assertRaises(NotImplementedError):
            lens_model = LensModel(lens_model_list=["LOS"], z_source=2, z_lens=0.5)
            lens_model.change_source_redshift(z_source=1)

        with self.assertRaises(NotImplementedError):
            kwargs_multiplane_model = {
                "x0_interp": 0,
                "y0_interp": 0,
                "alpha_x_interp_foreground": 1,
                "alpha_y_interp_foreground": 1,
                "alpha_x_interp_background": 0,
                "alpha_y_interp_background": 0,
                "z_split": 0.5,
            }
            lens_model = LensModel(
                lens_model_list=["SIS"],
                lens_redshift_list=[0.5],
                z_source=2,
                z_lens=0.5,
                decouple_multi_plane=True,
                multi_plane=True,
                kwargs_multiplane_model=kwargs_multiplane_model,
            )
            lens_model.change_source_redshift(z_source=1)
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["SIE"],
                z_source=1,
                z_source_convention=2,
            )

    def test_hessian_z1z2_raise(self):
        lensModel = LensModel(
            lens_model_list=["SIS"],
            multi_plane=True,
            lens_redshift_list=[1],
            z_source=2,
        )
        kwargs = [{"theta_E": 1, "center_x": 0, "center_y": 0}]

        # Test when the model is not in multi-plane mode
        lensModel_non_multi = LensModel(
            lens_model_list=["SIS"],
            multi_plane=False,
            lens_redshift_list=[1],
            z_source=2,
        )
        with self.assertRaises(ValueError):
            lensModel_non_multi.hessian_z1z2(0.5, 1.5, 1, 1, kwargs)

        # Test when z1 >= z2
        with self.assertRaises(ValueError):
            lensModel.hessian_z1z2(1.5, 1.5, 1, 1, kwargs)
        with self.assertRaises(ValueError):
            lensModel.hessian_z1z2(2.0, 1.5, 1, 1, kwargs)


if __name__ == "__main__":
    pytest.main("-k TestLensModel")
