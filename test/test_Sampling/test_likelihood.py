__author__ = "sibirrer"

import pytest
import numpy as np
import numpy.testing as npt
from astropy.cosmology import FlatLambdaCDM
from scipy.stats import multivariate_normal
import lenstronomy.Util.simulation_util as sim_util
import lenstronomy.Util.class_creator as class_creator
from lenstronomy.ImSim.image_model import ImageModel
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
from lenstronomy.PointSource.point_source import PointSource
from lenstronomy.Sampling.likelihood import Likelihood
from lenstronomy.Sampling.Likelihoods.flux_ratio_likelihood import FluxRatioLikelihood
from lenstronomy.Sampling.Likelihoods.position_likelihood import PositionLikelihood
from lenstronomy.Sampling.Likelihoods.time_delay_likelihood import TimeDelayLikelihood
from lenstronomy.Sampling.parameters import Param
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
from lenstronomy.Data.kinematic_bin_2D import KinBin
from lenstronomy.Sampling.Likelihoods import kinematic_NN_call
import lenstronomy.Util.kernel_util as kernel_util


class TestLikelihood(object):
    """Test the fitting sequences."""

    def setup_method(self):
        np.random.seed(42)

        # data specifics
        sigma_bkg = 0.05  # background noise per pixel
        exp_time = 100  # exposure time (arbitrary units, flux per pixel is in units #photons/exp_time unit)
        num_pix = 50  # cutout pixel size
        delta_pix = 0.1  # pixel size in arcsec (area per pixel = delta_pix**2)
        fwhm = 0.5  # full width half max of PSF

        kwargs_model = {
            "lens_model_list": ["SPEP"],
            "lens_light_model_list": ["SERSIC"],
            "source_light_model_list": ["SERSIC"],
            "point_source_model_list": ["SOURCE_POSITION"],
            "fixed_magnification_list": [True],
        }

        # PSF specification
        kwargs_band = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg
        )
        data_class = ImageData(**kwargs_band)
        kwargs_psf = {"psf_type": "GAUSSIAN", "fwhm": fwhm, "pixel_size": delta_pix}
        psf_class = PSF(**kwargs_psf)
        print(np.shape(psf_class.kernel_point_source), "test kernel shape -")
        kwargs_spep = {
            "theta_E": 1.0,
            "gamma": 1.95,
            "center_x": 0,
            "center_y": 0,
            "e1": 0.1,
            "e2": 0.1,
        }

        self.kwargs_lens = [kwargs_spep]
        kwargs_sersic = {
            "amp": 1 / 0.05**2.0,
            "R_sersic": 0.1,
            "n_sersic": 2,
            "center_x": 0,
            "center_y": 0,
        }
        # 'SERSIC_ELLIPSE': elliptical Sersic profile
        kwargs_sersic_ellipse = {
            "amp": 1.0,
            "R_sersic": 0.6,
            "n_sersic": 3,
            "center_x": 0,
            "center_y": 0,
        }

        self.kwargs_lens_light = [kwargs_sersic]
        self.kwargs_source = [kwargs_sersic_ellipse]
        self.kwargs_ps = [
            {"ra_source": 0.05, "dec_source": 0.02, "source_amp": 1.0}
        ]  # quasar point source position in the source plane and intrinsic brightness
        self.kwargs_cosmo = {"D_dt": 1000}
        kwargs_numerics = {
            "supersampling_factor": 1,
            "supersampling_convolution": False,
        }
        (
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            extinction_class,
        ) = class_creator.create_class_instances(**kwargs_model)
        imageModel = ImageModel(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            extinction_class,
            kwargs_numerics=kwargs_numerics,
        )
        image_sim = sim_util.simulate_simple(
            imageModel,
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
        )
        ra_pos, dec_pos = imageModel.PointSource.image_position(
            kwargs_ps=self.kwargs_ps, kwargs_lens=self.kwargs_lens
        )

        data_class.update_data(image_sim)
        kwargs_band["image_data"] = image_sim
        self.data_class = data_class
        self.psf_class = psf_class

        self.kwargs_model = kwargs_model
        self.kwargs_numerics = {
            "supersampling_factor": 1,
            "supersampling_convolution": False,
        }

        kwargs_constraints = {
            "num_point_source_list": [4],
            "solver_type": "NONE",  # 'PROFILE', 'PROFILE_SHEAR', 'ELLIPSE', 'CENTER'
            "Ddt_sampling": True,
        }

        def condition_definition(
            kwargs_lens,
            kwargs_source,
            kwargs_lens_light,
            kwargs_ps=None,
            kwargs_special=None,
            kwargs_extinction=None,
            **kwargs,
        ):
            logL = 0
            if kwargs_lens_light[0]["R_sersic"] > kwargs_source[0]["R_sersic"]:
                logL -= 10**15
            return logL

        kwargs_likelihood = {
            "force_no_add_image": True,
            "source_marg": True,
            "astrometric_likelihood": True,
            "image_position_uncertainty": 0.004,
            "source_position_tolerance": 0.001,
            "source_position_likelihood": True,
            "source_position_sigma": 0.001,
            "flux_ratio_likelihood": True,
            "prior_lens": [[0, "theta_E", 1, 0.1]],
            "custom_logL_addition": condition_definition,
            "image_position_likelihood": True,
        }
        self.kwargs_data = {
            "multi_band_list": [[kwargs_band, kwargs_psf, kwargs_numerics]],
            "multi_band_type": "single-band",
            "time_delays_measured": np.ones(3),
            "time_delays_uncertainties": np.ones(3),
            "flux_ratios": np.ones(3),
            "flux_ratio_errors": np.ones(3),
            "ra_image_list": ra_pos,
            "dec_image_list": dec_pos,
        }
        self.param_class = Param(self.kwargs_model, **kwargs_constraints)
        self.imageModel = ImageModel(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )
        self.Likelihood = Likelihood(
            kwargs_data_joint=self.kwargs_data,
            kwargs_model=kwargs_model,
            param_class=self.param_class,
            **kwargs_likelihood,
        )
        self.kwargs_band = kwargs_band
        self.kwargs_psf = kwargs_psf
        self.num_pix = num_pix

    def test_logL(self):
        args = self.param_class.kwargs2args(
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_source,
            kwargs_lens_light=self.kwargs_lens_light,
            kwargs_ps=self.kwargs_ps,
            kwargs_special=self.kwargs_cosmo,
        )

        logL = self.Likelihood.logL(args, verbose=True)
        num_data_evaluate = self.Likelihood.num_data
        npt.assert_almost_equal(logL / num_data_evaluate, -1 / 2.0, decimal=1)

    def test_time_delay_likelihood(self):
        kwargs_likelihood = {
            "time_delay_likelihood": True,
        }
        likelihood = Likelihood(
            kwargs_data_joint=self.kwargs_data,
            kwargs_model=self.kwargs_model,
            param_class=self.param_class,
            **kwargs_likelihood,
        )
        args = self.param_class.kwargs2args(
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_source,
            kwargs_lens_light=self.kwargs_lens_light,
            kwargs_ps=self.kwargs_ps,
            kwargs_special=self.kwargs_cosmo,
        )

        logL = likelihood.logL(args, verbose=True)
        npt.assert_almost_equal(logL, -1328.821179288249, decimal=-1)

    def test_kin_likelihood(self):
        self.kinematic_NN = kinematic_NN_call.KinematicNN().SKiNN_installed
        if self.kinematic_NN:
            # since this doesn't work for the SPEP model, test it with a different lens model:
            kwargs_eplqphi = {
                "theta_E": 1.0,
                "gamma": 1.95,
                "center_x": 0,
                "center_y": 0,
                "q": 0.7,
                "phi": 0.7,
            }
            kwargs_lens = [kwargs_eplqphi]
            kwargs_sersic_ellipse_qphi = {
                "amp": 1.0,
                "R_sersic": 0.51,
                "n_sersic": 2.5,
                "center_x": 0,
                "center_y": 0,
                "q": 0.99,
                "phi": 0.7,
            }
            kwargs_lens_light = [kwargs_sersic_ellipse_qphi]
            kwargs_model = {
                "lens_model_list": ["EPL_Q_PHI"],
                "lens_light_model_list": ["SERSIC_ELLIPSE_Q_PHI"],
                "source_light_model_list": ["SERSIC"],
                "point_source_model_list": ["SOURCE_POSITION"],
                "fixed_magnification_list": [True],
                "z_lens": 1,
            }
            kwargs_constraints = {
                "num_point_source_list": [4],
                "solver_type": "NONE",  # 'PROFILE', 'PROFILE_SHEAR', 'ELLIPSE', 'CENTER'
                "Ddt_sampling": True,
            }
            kwargs_likelihood = {
                "kinematic_2d_likelihood": False,
                "kin_lens_idx": 0,
                "kin_lens_light_idx": 0,
                "time_delay_likelihood": False,
            }
            param_class = Param(kwargs_model, **kwargs_constraints)
            Likelihood = Likelihood(
                kwargs_data_joint=self.kwargs_data,
                kwargs_model=kwargs_model,
                param_class=param_class,
                **kwargs_likelihood,
            )
            kwargs_cosmo = {
                "D_dt": 2000,
                "D_d": 1000,
                "b_ani": 0.2,
                "incli": np.pi / 2 - 0.01,
            }
            args = param_class.kwargs2args(
                kwargs_lens=kwargs_lens,
                kwargs_source=self.kwargs_source,
                kwargs_lens_light=kwargs_lens_light,
                kwargs_ps=self.kwargs_ps,
                kwargs_special=kwargs_cosmo,
            )
            logL_nokin = Likelihood.logL(args, verbose=True)
            # logL should be same order as SPEP value, buthas different r_sersic so it will be worse
            npt.assert_allclose(logL_nokin, -1328.821179288249, rtol=1)

            # Now add kinematic likelihood
            # for simplicity, set kin image data to same as light data
            num_pix = 50  # cutout pixel size
            delta_pix = 0.1  # pixel size in arcsec (area per pixel = delta_pix**2)

            binmap = np.zeros_like(
                self.kwargs_band["image_data"]
            )  # one single bin across whole image
            binned_dummy_data = np.array([200])
            delta_pix_kin = delta_pix
            npix_kin = num_pix

            kwargs_kin = {
                "bin_data": binned_dummy_data,
                "bin_cov": np.diag((binned_dummy_data * 0.05) ** 2),  # 5% error
                "bin_mask": binmap,
                "ra_at_xy_0": -(npix_kin - 1) / 2.0 * delta_pix_kin,
                "dec_at_xy_0": -(npix_kin - 1) / 2.0 * delta_pix_kin,
                "transform_pix2angle": np.array([[1, 0], [0, 1]]) * delta_pix_kin,
            }

            kinkernel_point_source = kernel_util.kernel_gaussian(
                num_pix=9, delta_pix=0.2, fwhm=1.0
            )
            kwargs_pixelkin = {
                "psf_type": "PIXEL",
                "kernel_point_source": kinkernel_point_source,
            }
            kinPSF = PSF(**kwargs_pixelkin)
            _KinBin = KinBin(psf_class=kinPSF, **kwargs_kin)
            kwargs_data_kin = (
                self.kwargs_data.copy()
            )  # add kinematics data to kwargs_data
            kwargs_data_kin["kinematic_data"] = _KinBin

            # confirm that full likelihood is now lens+kin
            kwargs_likelihood = {
                "kinematic_2d_likelihood": True,
                "kin_lens_idx": 0,
                "kin_lens_light_idx": 0,
                "time_delay_likelihood": False,
            }

            kwargs_constraints["kinematic_sampling"] = True
            param_class = Param(kwargs_model, **kwargs_constraints)
            Likelihood = Likelihood(
                kwargs_data_joint=kwargs_data_kin,
                kwargs_model=kwargs_model,
                param_class=param_class,
                **kwargs_likelihood,
            )
            args = param_class.kwargs2args(
                kwargs_lens=kwargs_lens,
                kwargs_source=self.kwargs_source,
                kwargs_lens_light=kwargs_lens_light,
                kwargs_ps=self.kwargs_ps,
                kwargs_special=kwargs_cosmo,
            )

            logL = Likelihood.logL(args, verbose=True)
            # With only one bin, the new logL should be worse than without kin by
            # half the mean chi2 averaged over the whole image
            image_averaged_chi2 = (
                (np.mean(Likelihood.kinematic_2D_likelihood.vrms) - binned_dummy_data)
                ** 2
                / kwargs_kin["bin_cov"]
            ).flatten()
            npt.assert_almost_equal(logL_nokin - logL, image_averaged_chi2 / 2)

    def test_check_bounds(self):
        penalty, bound_hit = self.Likelihood.check_bounds(
            args=[0, 1], lowerLimit=[1, 0], upperLimit=[2, 2], verbose=True
        )
        assert bound_hit

    def test_pixelbased_modelling(self):
        ss_source = 2
        num_pix_source = self.num_pix * ss_source
        n_scales = 3
        kwargs_pixelbased = {
            "source_interpolation": "nearest",
            "supersampling_factor_source": ss_source,  # supersampling of pixelated source grid
            # following choices are to minimize pixel solver runtime (not to get accurate reconstruction!)
            "threshold_decrease_type": "none",
            "num_iter_source": 2,
            "num_iter_lens": 2,
            "num_iter_global": 2,
            "num_iter_weights": 2,
        }
        kwargs_likelihood = {
            "image_likelihood": True,
            "kwargs_pixelbased": kwargs_pixelbased,
            "check_positive_flux": True,  # effectively not applied, activated for code coverage purposes
        }
        kernel = PSF(**self.kwargs_psf).kernel_point_source
        kwargs_psf = {"psf_type": "PIXEL", "kernel_point_source": kernel}
        kwargs_numerics = {"supersampling_factor": 1}
        kwargs_data = {
            "multi_band_list": [[self.kwargs_band, kwargs_psf, kwargs_numerics]]
        }
        kwargs_model = {
            "lens_model_list": ["SPEP"],
            "lens_light_model_list": ["SLIT_STARLETS"],
            "source_light_model_list": ["SLIT_STARLETS"],
        }

        kwargs_fixed_source = [
            {
                "n_scales": n_scales,
                "n_pixels": num_pix_source**2,
                "scale": 1,
                "center_x": 0,
                "center_y": 0,
            }
        ]
        kwargs_fixed_lens_light = [
            {
                "n_scales": n_scales,
                "n_pixels": self.num_pix**2,
                "scale": 1,
                "center_x": 0,
                "center_y": 0,
            }
        ]
        kwargs_constraints = {"source_grid_offset": True}
        param_class = Param(
            kwargs_model,
            kwargs_fixed_source=kwargs_fixed_source,
            kwargs_fixed_lens_light=kwargs_fixed_lens_light,
            **kwargs_constraints,
        )

        likelihood = Likelihood(
            kwargs_data_joint=kwargs_data,
            kwargs_model=kwargs_model,
            param_class=param_class,
            **kwargs_likelihood,
        )

        kwargs_source = [{"amp": np.ones(n_scales * num_pix_source**2)}]
        kwargs_lens_light = [{"amp": np.ones(n_scales * self.num_pix**2)}]
        kwargs_special = {"delta_x_source_grid": 0, "delta_y_source_grid": 0}
        args = param_class.kwargs2args(
            kwargs_lens=self.kwargs_lens,
            kwargs_source=kwargs_source,
            kwargs_lens_light=kwargs_lens_light,
            kwargs_special=kwargs_special,
        )

        logL = likelihood.logL(args, verbose=True)
        num_data_evaluate = likelihood.num_data
        npt.assert_almost_equal(logL / num_data_evaluate, -1 / 2.0, decimal=1)

    def test_image_position_cov_error(self):
        """Two point source models with 4 and 2 images and one covariance matrix per
        image."""
        rng = np.random.default_rng(42)
        root = rng.normal(size=(6, 2, 2)) / 100
        cov = root @ root.transpose(0, 2, 1)
        ra, dec = rng.normal(size=(2, 6))
        offset = rng.normal(size=(6, 2)) / 100
        kwargs_model = {
            "lens_model_list": ["SIE"],
            "point_source_model_list": ["LENSED_POSITION"] * 2,
        }
        likelihood = Likelihood(
            kwargs_data_joint={
                "ra_image_list": [ra[:4], ra[4:]],
                "dec_image_list": [dec[:4], dec[4:]],
            },
            kwargs_model=kwargs_model,
            param_class=Param(kwargs_model, num_point_source_list=[4, 2]),
            image_likelihood=False,
            check_bounds=False,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            image_position_cov_error=[cov[:4], cov[4:]],
        )
        ra_model, dec_model = ra + offset[:, 0], dec + offset[:, 1]
        logL = likelihood.log_likelihood(
            {
                "kwargs_lens": [
                    {"theta_E": 1, "e1": 0, "e2": 0, "center_x": 0, "center_y": 0}
                ],
                "kwargs_ps": [
                    {"ra_image": ra_model[:4], "dec_image": dec_model[:4]},
                    {"ra_image": ra_model[4:], "dec_image": dec_model[4:]},
                ],
                "kwargs_special": {
                    "delta_x_image": offset[:4, 0],
                    "delta_y_image": offset[:4, 1],
                },
            }
        )

        logL_image = [
            multivariate_normal.logpdf(d, cov=c)
            - multivariate_normal.logpdf([0, 0], cov=c)
            for d, c in zip(offset, cov)
        ]
        # the astrometric likelihood uses the first point source model only
        npt.assert_allclose(logL, np.sum(logL_image) + np.sum(logL_image[:4]))

    @pytest.mark.parametrize("multi_plane", [False, True])
    @pytest.mark.parametrize("model", ["SOURCE_POSITION", "LENSED_POSITION"])
    @pytest.mark.parametrize(
        "likelihood_list",
        [
            ["time_delay_likelihood"],
            ["flux_ratio_likelihood"],
            ["time_delay_likelihood", "image_position_likelihood"],
        ],
    )
    def test_cosmology_sampling(self, likelihood_list, model, multi_plane):
        """The likelihoods use the cosmology of the sample, not the one of the previous
        sample."""
        from astropy.cosmology import FlatLambdaCDM
        from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

        kwargs_model = {
            "lens_model_list": ["SIE", "SIS"],
            "z_lens": 0.5,
            "z_source": 2.0,
            "z_source_convention": 2.0,
            "point_source_model_list": [model],
            "point_source_redshift_list": [1.5],
        }
        if multi_plane:
            kwargs_model.update({"multi_plane": True, "lens_redshift_list": [0.5, 1.0]})
        kwargs_lens = [
            {"theta_E": 1.0, "e1": 0.1, "e2": 0.05, "center_x": 0, "center_y": 0},
            {"theta_E": 0.25, "center_x": 1.2, "center_y": 0.8},
        ]

        # data for the true cosmology
        lens_model, _, _, _, _ = class_creator.create_class_instances(
            cosmo=FlatLambdaCDM(H0=75, Om0=0.45), **{**kwargs_model, "z_source": 1.5}
        )
        kwargs_ps = [{"ra_source": 0.1, "dec_source": 0.05}]
        x, y = LensEquationSolver(lens_model).image_position_from_source(
            0.1, 0.05, kwargs_lens
        )
        assert len(x) >= 2
        if model == "LENSED_POSITION":
            kwargs_ps = [{"ra_image": x, "dec_image": y}]
        t_days = lens_model.arrival_time(x, y, kwargs_lens)
        mag = np.abs(lens_model.magnification(x, y, kwargs_lens))
        kwargs_data = {
            "time_delays_measured": t_days[1:] - t_days[0],
            "time_delays_uncertainties": 0.01 * np.ones(len(x) - 1),
            "flux_ratios": mag[1:] / mag[0],
            "flux_ratio_errors": 0.001 * np.ones(len(x) - 1),
            "ra_image_list": [x],
            "dec_image_list": [y],
        }

        kwargs_model.update(
            {"cosmology_sampling": True, "cosmo": FlatLambdaCDM(H0=70, Om0=0.3)}
        )
        likelihood = Likelihood(
            kwargs_data_joint=kwargs_data,
            kwargs_model=kwargs_model,
            param_class=Param(kwargs_model, num_point_source_list=[len(x)]),
            image_likelihood=False,
            **{name: True for name in likelihood_list},
        )
        logL_list = [
            likelihood.log_likelihood(
                {
                    "kwargs_lens": kwargs_lens,
                    "kwargs_ps": kwargs_ps,
                    "kwargs_special": {"H0": H0, "Om0": Om0},
                }
            )
            for H0, Om0 in [(75, 0.45), (70, 0.3), (75, 0.45)]
        ]
        npt.assert_allclose([logL_list[0], logL_list[2]], 0, atol=1e-3)
        assert logL_list[1] < -1

    def test_cosmology_sampling_custom_logL(self):
        """No cosmology is made for a sample that the custom likelihood excludes."""
        kwargs_model = {
            "lens_model_list": ["SIS"],
            "multi_plane": True,
            "lens_redshift_list": [0.5],
            "z_source": 2.0,
            "cosmology_sampling": True,
        }

        def custom_logL(kwargs_special, **kwargs):
            return -np.inf if kwargs_special["Om0"] < 0 else 0

        likelihood = Likelihood(
            kwargs_data_joint={},
            kwargs_model=kwargs_model,
            param_class=Param(kwargs_model),
            image_likelihood=False,
            custom_logL_addition=custom_logL,
        )
        kwargs = {
            "kwargs_lens": [{"theta_E": 1.0, "center_x": 0, "center_y": 0}],
            "kwargs_special": {"H0": 70, "Om0": -0.1},
        }
        assert likelihood.log_likelihood(kwargs) == -np.inf

    def test_multi_source_redshift_likelihood(self):
        """This function tests the likelihood with multiple point sources at different
        source redshift and the recovery of log likelihood=0 when providing the exact
        solution."""
        # lens properties
        z_lens = 0.5
        # source properties
        z_source_convention = 1.5
        num_sources = 4
        z_sources = np.linspace(start=z_lens + 0.5, stop=z_lens + 2, num=num_sources)
        from astropy.cosmology import FlatLambdaCDM

        cosmo = FlatLambdaCDM(H0=100, Om0=0.3, Ob0=0.0)
        point_source_model_list = ["LENSED_POSITION"] * num_sources

        x_source, y_source = 0.1, 0.2
        # chose a lens model
        lens_model_list = ["SIE"]
        kwargs_lens = [
            {"theta_E": 1, "e1": 0.2, "e2": -0.2, "center_x": 0, "center_y": 0}
        ]

        from lenstronomy.Cosmo.lens_cosmo import LensCosmo

        lens_cosmo = LensCosmo(z_lens=z_lens, z_source=z_source_convention, cosmo=cosmo)
        kwargs_special = {"D_dt": lens_cosmo.ddt}

        # make instance of LensModel class
        from lenstronomy.LensModel.lens_model import LensModel

        lensModel = LensModel(
            lens_model_list=lens_model_list,
            cosmo=cosmo,
            z_lens=z_lens,
            z_source_convention=z_source_convention,
            z_source=z_source_convention,
        )

        # make instance of LensEquationSolver to solve the lens equation
        from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

        lensEquationSolver = LensEquationSolver(lensModel=lensModel)
        (
            x_img_list,
            y_img_list,
            flux_ratio_list,
            flux_ratio_list_err,
            dt_list,
            dt_list_err,
        ) = ([], [], [], [], [], [])
        kwargs_ps = []
        for i in range(num_sources):
            z_source = z_sources[i]
            lensEquationSolver.lensModel.change_source_redshift(z_source=z_source)
            x_img_i, y_img_i = lensEquationSolver.image_position_from_source(
                kwargs_lens=kwargs_lens, sourcePos_x=x_source, sourcePos_y=y_source
            )
            mag_i = lensModel.magnification(x_img_i, y_img_i, kwargs_lens)
            lensModel.change_source_redshift(z_source=z_source)
            mag_i_ = lensModel.magnification(x_img_i, y_img_i, kwargs_lens)
            npt.assert_almost_equal(mag_i, mag_i_, decimal=8)

            dt_i = lensModel.arrival_time(x_img_i, y_img_i, kwargs_lens)
            x_img_list.append(x_img_i)
            y_img_list.append(y_img_i)
            flux_ratio_list.append(np.abs(mag_i[1:] / mag_i[0]))
            flux_ratio_list_err.append(np.ones_like(mag_i[1:]) * 0.1)
            dt_list.append(dt_i[1:] - dt_i[0])
            dt_list_err.append(np.ones_like(dt_i[1:]) * 0.1)
            kwargs_ps.append({"ra_image": x_img_i, "dec_image": y_img_i})

        time_delay_likelihood = True  # bool, set this True or False depending on whether time-delay information is available and you want to make use of its information content.
        flux_ratio_likelihood = True  # bool, modeling the flux ratios of the images
        image_position_likelihood = True  # bool, evaluating the image position likelihood (in combination with astrometric errors)

        kwargs_flux_compute = {"source_type": "INF"}
        astrometry_sigma = 0.005

        kwargs_likelihood = {
            "image_position_uncertainty": astrometry_sigma,  # astrometric uncertainty of image positions
            "image_position_likelihood": image_position_likelihood,  # evaluate point source likelihood given the measured image positions
            "time_delay_likelihood": time_delay_likelihood,  # evaluating the time-delay likelihood
            "flux_ratio_likelihood": flux_ratio_likelihood,  # enables the flux ratio likelihood
            "kwargs_flux_compute": kwargs_flux_compute,  # source_type='INF' will lead to point source
            "check_bounds": True,  # check parameter bounds and punish them
        }

        kwargs_likelihood["source_position_tolerance"] = 0.05
        kwargs_likelihood["source_position_sigma"] = 0.005

        kwargs_likelihood["source_position_likelihood"] = False
        kwargs_likelihood["image_position_uncertainty"] = astrometry_sigma

        kwargs_data = {
            "time_delays_measured": dt_list,
            "time_delays_uncertainties": dt_list_err,
            "flux_ratios": flux_ratio_list,
            "flux_ratio_errors": flux_ratio_list_err,
            "ra_image_list": x_img_list,
            "dec_image_list": y_img_list,
        }
        kwargs_model = {
            "lens_model_list": lens_model_list,
            "z_lens": z_lens,
            "z_source_convention": z_source_convention,
            "point_source_redshift_list": z_sources,
            "point_source_model_list": point_source_model_list,
            "cosmo": cosmo,
        }

        param_class = Param(kwargs_model=kwargs_model)

        likelihood = Likelihood(
            kwargs_data_joint=kwargs_data,
            kwargs_model=kwargs_model,
            param_class=param_class,
            **kwargs_likelihood,
        )
        kwargs_truth = {
            "kwargs_lens": kwargs_lens,
            "kwargs_ps": kwargs_ps,
            "kwargs_special": kwargs_special,
        }
        log_l = likelihood.log_likelihood(kwargs_return=kwargs_truth, verbose=True)
        npt.assert_almost_equal(log_l, 0, decimal=5)


@pytest.mark.parametrize("multi_plane", [False, True])
@pytest.mark.parametrize("redshift_list", [[1.0, None], [None, 1.0]])
def test_lens_model_redshift_unchanged(multi_plane, redshift_list):
    """The likelihoods leave the source redshift of the lens model as it is, which is
    the redshift of the point sources without a redshift."""
    kwargs_model = {
        "lens_model_list": ["SIE"],
        "z_lens": 0.5,
        "z_source_convention": 2.0,
        "cosmo": FlatLambdaCDM(H0=70, Om0=0.3),
    }
    if multi_plane:
        kwargs_model.update({"multi_plane": True, "lens_redshift_list": [0.5]})
    kwargs_lens = [
        {"theta_E": 1.0, "e1": 0.1, "e2": 0.05, "center_x": 0, "center_y": 0}
    ]

    # data for the true model, from a separate lens model for each source
    kwargs_ps, delays, flux_ratios = [], [], []
    for z_source in redshift_list:
        lens_model = LensModel(z_source=z_source or 2.0, **kwargs_model)
        x, y = LensEquationSolver(lens_model).image_position_from_source(
            0.103, 0.047, kwargs_lens
        )
        assert len(x) >= 2
        kwargs_ps.append({"ra_image": x, "dec_image": y})
        arrival_time = lens_model.arrival_time(x, y, kwargs_lens)
        delays.append(arrival_time[1:] - arrival_time[0])
        mag = np.abs(lens_model.magnification(x, y, kwargs_lens))
        flux_ratios.append(mag[1:] / mag[0])

    lens_model = LensModel(z_source=2.0, **kwargs_model)
    point_source = PointSource(
        ["LENSED_POSITION"] * 2, lens_model=lens_model, redshift_list=redshift_list
    )
    time_delay = TimeDelayLikelihood(
        delays, [np.ones(len(d)) for d in delays], lens_model, point_source
    )
    flux_ratio = FluxRatioLikelihood(
        lens_model,
        flux_ratios,
        [0.1 * np.ones(len(f)) for f in flux_ratios],
        num_point_sources=2,
        point_source_redshift_list=redshift_list,
    )
    position = PositionLikelihood(
        point_source, source_position_likelihood=True, source_position_sigma=0.001
    )
    D_dt = LensCosmo(z_lens=0.5, z_source=2.0, cosmo=kwargs_model["cosmo"]).ddt
    x_list = [kwargs["ra_image"] for kwargs in kwargs_ps]
    y_list = [kwargs["dec_image"] for kwargs in kwargs_ps]
    for _ in range(2):
        logL_list = [
            time_delay.logL(kwargs_lens, kwargs_ps, {"D_dt": D_dt}),
            flux_ratio.logL(x_list, y_list, kwargs_lens, {}),
            position.logL(kwargs_lens, kwargs_ps, {}),
        ]
        npt.assert_allclose(logL_list, 0, atol=1e-3)
        assert lens_model.z_source == 2.0


if __name__ == "__main__":
    pytest.main()
