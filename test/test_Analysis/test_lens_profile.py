import numpy as np
import numpy.testing as npt
import pytest
import unittest

from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.Analysis.lens_profile import LensProfileAnalysis
from lenstronomy.Analysis.light_profile import LightProfileAnalysis
from lenstronomy.LensModel.Profiles.multi_gaussian import MultiGaussian
import lenstronomy.Util.param_util as param_util


class TestLensProfileAnalysis(object):
    def setup_method(self):
        pass

    def test_profile_slope(self):
        lens_model = LensProfileAnalysis(LensModel(lens_model_list=["SPP"]))
        gamma_in = 2.0
        kwargs_lens = [
            {"theta_E": 1.0, "gamma": gamma_in, "center_x": 0, "center_y": 0}
        ]
        gamma_out = lens_model.profile_slope(kwargs_lens, radius=1)
        npt.assert_array_almost_equal(gamma_out, gamma_in, decimal=3)
        gamma_in = 1.7
        kwargs_lens = [
            {"theta_E": 1.0, "gamma": gamma_in, "center_x": 0, "center_y": 0}
        ]
        gamma_out = lens_model.profile_slope(kwargs_lens, radius=1)
        npt.assert_array_almost_equal(gamma_out, gamma_in, decimal=3)

        gamma_in = 2.5
        kwargs_lens = [
            {"theta_E": 1.0, "gamma": gamma_in, "center_x": 0, "center_y": 0}
        ]
        gamma_out = lens_model.profile_slope(kwargs_lens, radius=1)
        npt.assert_array_almost_equal(gamma_out, gamma_in, decimal=3)

        lens_model = LensProfileAnalysis(LensModel(lens_model_list=["SPEP"]))
        gamma_in = 2.0
        phi, q = 0.34403343049704888, 0.89760957136967312
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_lens = [
            {
                "theta_E": 1.4516812130749424,
                "e1": e1,
                "e2": e2,
                "center_x": -0.04507598845306314,
                "center_y": 0.054491803177414651,
                "gamma": gamma_in,
            }
        ]
        gamma_out = lens_model.profile_slope(
            kwargs_lens, radius=1.45, alpha_differentials=True
        )
        npt.assert_array_almost_equal(gamma_out, gamma_in, decimal=3)
        gamma_out = lens_model.profile_slope(
            kwargs_lens, radius=1.45, alpha_differentials=False
        )
        npt.assert_array_almost_equal(gamma_out, gamma_in, decimal=3)

    def test_effective_einstein_radius_grid(self):
        kwargs_lens = [{"theta_E": 1, "center_x": 0, "center_y": 0}]
        lensModel = LensProfileAnalysis(LensModel(lens_model_list=["SIS"]))
        ret = lensModel.effective_einstein_radius_grid(kwargs_lens, get_precision=True)

        assert len(ret) == 2
        npt.assert_almost_equal(ret[0], 1.0, decimal=2)
        theta_E = lensModel.effective_einstein_radius(
            kwargs_lens, r_min=1e-3, r_max=1e1, num_points=30
        )
        npt.assert_almost_equal(theta_E, 1, decimal=3)

        kwargs_lens_bad = [{"theta_E": 100, "center_x": 0, "center_y": 0}]
        ret_nan, precision = lensModel.effective_einstein_radius_grid(
            kwargs_lens_bad, get_precision=True
        )
        assert np.isnan(ret_nan)
        theta_E = lensModel.effective_einstein_radius(
            kwargs_lens_bad, r_min=1e-3, r_max=1e1, num_points=30
        )
        assert np.isnan(theta_E)

        # test interpolated profile
        num_pix = 101
        delta_pix = 0.02
        from lenstronomy.Util import util

        x_grid_interp, y_grid_interp = util.make_grid(num_pix, delta_pix)
        from lenstronomy.LensModel.Profiles.sis import SIS

        sis = SIS()
        center_x, center_y = 0.0, -0.0
        kwargs_SIS = {"theta_E": 1.0, "center_x": center_x, "center_y": center_y}
        f_ = sis.function(x_grid_interp, y_grid_interp, **kwargs_SIS)
        f_x, f_y = sis.derivatives(x_grid_interp, y_grid_interp, **kwargs_SIS)
        f_xx, f_xy, f_yx, f_yy = sis.hessian(x_grid_interp, y_grid_interp, **kwargs_SIS)
        x_axes, y_axes = util.get_axes(x_grid_interp, y_grid_interp)
        kwargs_interpol = [
            {
                "grid_interp_x": x_axes,
                "grid_interp_y": y_axes,
                "f_": util.array2image(f_),
                "f_x": util.array2image(f_x),
                "f_y": util.array2image(f_y),
                "f_xx": util.array2image(f_xx),
                "f_xy": util.array2image(f_xy),
                "f_yy": util.array2image(f_yy),
            }
        ]
        lensModel = LensProfileAnalysis(LensModel(lens_model_list=["INTERPOL"]))
        theta_E_return = lensModel.effective_einstein_radius_grid(
            kwargs_interpol,
            get_precision=False,
            verbose=True,
            center_x=center_x,
            center_y=center_y,
        )
        npt.assert_almost_equal(theta_E_return, 1, decimal=2)

        # sub-critical mass profile
        lensModel = LensProfileAnalysis(LensModel(lens_model_list=["NFW"]))
        kwargs_nfw = [{"Rs": 1, "alpha_Rs": 0.2, "center_x": 0, "center_y": 0}]
        theta_E_subcrit = lensModel.effective_einstein_radius_grid(
            kwargs_nfw, get_precision=False
        )
        assert np.isnan(theta_E_subcrit)
        theta_E_subcrit, _ = lensModel.effective_einstein_radius_grid(
            kwargs_nfw, get_precision=True
        )
        assert np.isnan(theta_E_subcrit)

    def test_effective_einstein_radius(self):
        theta_E_true = 1.0
        kwargs_lens = [{"theta_E": theta_E_true, "center_x": 1, "center_y": 0}]
        lensModel = LensProfileAnalysis(LensModel(lens_model_list=["SIS"]))
        theta_e_est = lensModel.effective_einstein_radius(
            kwargs_lens, r_min=1e-3, r_max=1e1, num_points=30, spherical_model=False
        )
        npt.assert_almost_equal(theta_e_est, theta_E_true, decimal=3)
        theta_e_est = lensModel.effective_einstein_radius(
            kwargs_lens, r_min=1e-3, r_max=1e1, num_points=30, spherical_model=True
        )
        npt.assert_almost_equal(theta_e_est, theta_E_true, decimal=3)

        # Compound spherical profile with and without external shear
        kwargs_compound = [
            {"Rs": 20.0, "alpha_Rs": 1.5, "center_x": 0.2, "center_y": -0.3},
            {"sigma0": 1.2, "Rs": 0.8, "center_x": 0.2, "center_y": -0.3},
        ]
        lpa_compound = LensProfileAnalysis(
            LensModel(lens_model_list=["NFW", "HERNQUIST"])
        )
        re_non_sph = lpa_compound.effective_einstein_radius(
            kwargs_compound, r_min=1e-3, r_max=1e1, num_points=50, spherical_model=False
        )
        re_sph = lpa_compound.effective_einstein_radius(
            kwargs_compound, r_min=1e-3, r_max=1e1, num_points=50, spherical_model=True
        )
        npt.assert_almost_equal(re_sph, re_non_sph, decimal=3)

        lpa_shear = LensProfileAnalysis(
            LensModel(lens_model_list=["NFW", "HERNQUIST", "SHEAR"])
        )
        re_shear = lpa_shear.effective_einstein_radius(
            kwargs_compound + [{"gamma1": 0.08, "gamma2": -0.05}],
            r_min=1e-3,
            r_max=1e1,
            num_points=50,
            spherical_model=True,
        )
        npt.assert_almost_equal(re_shear, re_sph, decimal=6)

        # Out-of-range / sub-critical profile returns nan for spherical_model=True
        theta_e_nan = lensModel.effective_einstein_radius(
            [{"theta_E": 100.0, "center_x": 0, "center_y": 0}],
            r_min=1e-3,
            r_max=1e1,
            num_points=30,
            spherical_model=True,
        )
        assert np.isnan(theta_e_nan)

    def test_external_lensing_effect(self):
        lens_model_list = ["SHEAR"]
        kwargs_lens = [{"gamma1": 0.1, "gamma2": 0.01}]
        lensModel = LensProfileAnalysis(LensModel(lens_model_list))
        alpha0_x, alpha0_y, kappa_ext, shear1, shear2 = lensModel.local_lensing_effect(
            kwargs_lens, model_list_bool=[0]
        )
        print(alpha0_x, alpha0_y, kappa_ext, shear1, shear2)
        assert alpha0_x == 0
        assert alpha0_y == 0
        assert shear1 == 0.1
        assert shear2 == 0.01
        assert kappa_ext == 0

    def test_multi_gaussian_lens(self):
        kwargs_options = {"lens_model_list": ["SPEP"]}
        lensModel = LensModel(**kwargs_options)
        lensAnalysis = LensProfileAnalysis(lens_model=lensModel)
        e1, e2 = param_util.phi_q2_ellipticity(0, 0.9)
        kwargs_lens = [
            {
                "gamma": 1.8,
                "theta_E": 0.6,
                "e1": e1,
                "e2": e2,
                "center_x": 0.5,
                "center_y": -0.1,
            }
        ]
        amplitudes, sigmas, center_x, center_y = lensAnalysis.multi_gaussian_lens(
            kwargs_lens, n_comp=20
        )
        model = MultiGaussian()
        x = np.logspace(-2, 0.5, 10) + 0.5
        y = np.zeros_like(x) - 0.1
        f_xx, fxy, fyx, f_yy = model.hessian(
            x, y, amplitudes, sigmas, center_x=0.5, center_y=-0.1
        )
        kappa_mge = (f_xx + f_yy) / 2
        kappa_true = lensAnalysis._lens_model.kappa(x, y, kwargs_lens)
        print(kappa_true / kappa_mge)
        for i in range(len(x)):
            npt.assert_almost_equal(kappa_mge[i] / kappa_true[i], 1, decimal=1)

    def test_mass_fraction_within_radius(self):
        center_x, center_y = 0.5, -1
        theta_E = 1.1
        kwargs_lens = [{"theta_E": 1.1, "center_x": center_x, "center_y": center_y}]
        lensModel = LensModel(**{"lens_model_list": ["SIS"]})
        lensAnalysis = LensProfileAnalysis(lens_model=lensModel)
        kappa_mean_list = lensAnalysis.mass_fraction_within_radius(
            kwargs_lens, center_x, center_y, theta_E, num_pix=100
        )
        npt.assert_almost_equal(kappa_mean_list[0], 1, 2)

    def test_lens_center(self):
        center_x, center_y = 0.43, -0.67
        kwargs_lens = [{"theta_E": 1, "center_x": center_x, "center_y": center_y}]
        lensModel = LensModel(**{"lens_model_list": ["SIS"]})
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        center_x_out, center_y_out = profileAnalysis.convergence_peak(kwargs_lens)
        npt.assert_almost_equal(center_x_out, center_x, 2)
        npt.assert_almost_equal(center_y_out, center_y, 2)

    def test_mst_invariant_differential(self):
        # testing with a SPP profile
        lensModel = LensModel(**{"lens_model_list": ["SPP"]})
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        gamma_list = [2, 1.8, 2.2]
        theta_E_list = [1, 0.5, 2]
        for gamma in gamma_list:
            for theta_E in theta_E_list:
                kwargs_lens = [
                    {"theta_E": theta_E, "gamma": gamma, "center_x": 0, "center_y": 0}
                ]
                xi = profileAnalysis.mst_invariant_differential(
                    kwargs_lens,
                    radius=theta_E,
                    center_x=None,
                    center_y=None,
                    model_list_bool=None,
                    num_points=10,
                )

                xi_true = (gamma - 2) / theta_E
                npt.assert_almost_equal(xi, xi_true, decimal=3)

        # it should also work in the elliptical regime
        lensModel = LensModel(**{"lens_model_list": ["EPL"]})
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        gamma_list = [2, 1.8, 2.2]
        theta_E_list = [1, 0.5, 2]
        q_list = [1, 0.9, 0.8, 0.7]
        for gamma in gamma_list:
            for theta_E in theta_E_list:
                for q in q_list:
                    e1, e2 = param_util.phi_q2_ellipticity(phi=0, q=q)
                    kwargs_lens = [
                        {
                            "theta_E": theta_E,
                            "gamma": gamma,
                            "e1": e1,
                            "e2": e2,
                            "center_x": 0,
                            "center_y": 0,
                        }
                    ]

                    theta_E_prime = np.sqrt(2 * q / (1 + q**2)) * theta_E
                    xi = profileAnalysis.mst_invariant_differential(
                        kwargs_lens,
                        radius=theta_E_prime,
                        center_x=None,
                        center_y=None,
                        model_list_bool=None,
                        num_points=10,
                    )
                    print(theta_E, gamma, q, "test")
                    xi_true = (gamma - 2) / theta_E_prime
                    npt.assert_almost_equal(xi, xi_true, decimal=2)

    def test_mst_invariant_differential_off_center(self):
        # the radius is relative to the center of the lens
        profile_analysis = LensProfileAnalysis(lens_model=LensModel(["SPP"]))
        gamma, theta_E = 1.8, 1.0
        kwargs_lens = [
            {"theta_E": theta_E, "gamma": gamma, "center_x": 0.3, "center_y": -0.2}
        ]
        xi_true = (gamma - 2) / theta_E
        xi = profile_analysis.mst_invariant_differential(kwargs_lens, radius=theta_E)
        npt.assert_almost_equal(xi, xi_true, decimal=3)
        xi = profile_analysis.mst_invariant_differential(
            kwargs_lens, radius=theta_E, center_x=0.3, center_y=-0.2
        )
        npt.assert_almost_equal(xi, xi_true, decimal=3)

    def test_m_delta_crit(self):
        # test done with NFW profile where M200 is known
        lensModel = LensModel(**{"lens_model_list": ["NFW"]})
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        import lenstronomy.Util.constants as const
        from astropy.cosmology import FlatLambdaCDM

        cosmo = FlatLambdaCDM(H0=70, Om0=0.3, Ob0=0.05)
        from lenstronomy.Cosmo.lens_cosmo import LensCosmo

        z_lens = 0.5
        z_source = 2.0
        lensCosmo = LensCosmo(z_lens=z_lens, z_source=z_source, cosmo=cosmo)
        M = 10.0**13.5
        c = 4
        Rs_angle, alpha_Rs = lensCosmo.nfw_physical2angle(M, c)
        rho0, Rs, c_out, r200, M200 = lensCosmo.nfw_angle2physical(Rs_angle, alpha_Rs)
        kwargs_lens = [{"alpha_Rs": alpha_Rs, "Rs": Rs_angle}]
        print(r200, "test r200")
        m200_out, r200_out = profileAnalysis.m_delta_crit(
            kwargs_lens, z_lens, z_source, cosmo, delta_crit=200
        )
        r200_out_mpc = r200_out * const.arcsec * lensCosmo.dd
        npt.assert_almost_equal(M200 / M, 1, decimal=3)
        npt.assert_almost_equal(m200_out / M, 1, decimal=3)
        npt.assert_almost_equal(r200_out_mpc, r200, decimal=3)

        # here a profile that does not have an M200
        lensModel = LensModel(**{"lens_model_list": ["GAUSSIAN"]})
        kwargs_lens = [{"amp": 0.01, "sigma": 100, "center_x": 0, "center_y": 0}]
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        m200_out, r200_out = profileAnalysis.m_delta_crit(
            kwargs_lens, z_lens, z_source, cosmo, delta_crit=200
        )
        assert m200_out == 0
        assert r200_out == 0

        m200_out, r200_out = profileAnalysis.m_delta_crit(
            kwargs_lens, z_lens, z_source, cosmo, delta_crit=-200
        )
        assert np.isnan(m200_out)
        assert np.isnan(r200_out)

        # profile that does not have analytical mass_3d
        lensModel = LensModel(**{"lens_model_list": ["SERSIC"]})
        kwargs_lens = [
            {"k_eff": 1, "R_sersic": 2, "n_sersic": 1, "center_x": 0, "center_y": 0}
        ]
        profileAnalysis = LensProfileAnalysis(lens_model=lensModel)
        m200_out, r200_out = profileAnalysis.m_delta_crit(
            kwargs_lens, z_lens, z_source, cosmo, delta_crit=200
        )
        npt.assert_almost_equal(m200_out / 3827526804710.1196, 1, decimal=1)


class TestRaise(unittest.TestCase):
    def test_raise(self):
        with self.assertRaises(ValueError):
            raise ValueError()


def test_azimuthal_average_does_not_depend_on_orientation():
    r_list = [0.5, 1.0, 3.0]
    phi = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    xis, slopes = [], []
    for angle in [0, 0.4, np.pi / 2]:
        e1, e2 = param_util.phi_q2_ellipticity(angle, 0.7)
        kwargs = {"e1": e1, "e2": e2, "center_x": 0.1, "center_y": 0}
        lens_model = LensModel(["SIE"])
        kwargs_lens = [{"theta_E": 1.0, **kwargs}]
        light_model = LightModel(["SERSIC_ELLIPSE"])
        kwargs_light = [{"amp": 1, "R_sersic": 1, "n_sersic": 4, **kwargs}]
        x = np.outer(r_list, np.cos(phi)) + 0.1
        y = np.outer(r_list, np.sin(phi))
        kappa = np.mean(lens_model.kappa(x, y, kwargs_lens), axis=1)
        light = np.mean(light_model.surface_brightness(x, y, kwargs_light), axis=1)

        lens_analysis = LensProfileAnalysis(lens_model)
        kappa_r = lens_analysis.radial_lens_profile(r_list, kwargs_lens)
        npt.assert_allclose(kappa_r, kappa, rtol=1e-3)
        theta_E = lens_analysis.effective_einstein_radius(kwargs_lens)
        npt.assert_allclose(theta_E, 2 * kappa[1], rtol=1e-3)
        light_r = LightProfileAnalysis(light_model).radial_light_profile(
            r_list, kwargs_light
        )
        npt.assert_allclose(light_r, light, rtol=1e-3)
        epl_analysis = LensProfileAnalysis(LensModel(["EPL"]))
        xis.append(
            epl_analysis.mst_invariant_differential(
                [{"theta_E": 1.0, "gamma": 2.1, **kwargs}], radius=1.0
            )
        )
        comp_analysis = LensProfileAnalysis(LensModel(["SIE", "GAUSSIAN"]))
        comp_kwargs = [
            {"theta_E": 1.0, **kwargs},
            {"amp": 1.0, "sigma": 1.0, "center_x": 0.1, "center_y": 0},
        ]
        slopes.append(comp_analysis.profile_slope(comp_kwargs, 1.0))
    npt.assert_allclose(xis, xis[0], rtol=1e-3)
    npt.assert_allclose(slopes, slopes[0], rtol=1e-3)


if __name__ == "__main__":
    pytest.main()
