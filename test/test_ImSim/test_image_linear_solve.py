__author__ = "sibirrer"

import numpy as np

from lenstronomy.ImSim.image_linear_solve import ImageLinearFit
from lenstronomy.ImSim.image_model import ImageModel
import lenstronomy.Util.param_util as param_util
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
from lenstronomy.PointSource.point_source import PointSource
import lenstronomy.Util.simulation_util as sim_util
from lenstronomy.Data.imaging_data import ImageData
from lenstronomy.Data.psf import PSF
import numpy.testing as npt


class TestImageLinearFit(object):
    def setup_method(self):
        sigma_bkg = 0.05  # background noise per pixel
        exp_time = 100  # exposure time (arbitrary units, flux per pixel is in units #photons/exp_time unit)
        num_pix = 100  # cutout pixel size
        delta_pix = 0.05  # pixel size in arcsec (area per pixel = delta_pix**2)
        fwhm = 0.5  # full width half max of PSF

        # PSF specification

        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exp_time, sigma_bkg, inverse=True
        )
        data_class = ImageData(**kwargs_data)
        kwargs_psf = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "truncation": 5,
            "pixel_size": delta_pix,
        }
        psf_class = PSF(**kwargs_psf)

        kwargs_sis = {"theta_E": 1.0, "center_x": 0, "center_y": 0}

        lens_model_list = ["SIS"]
        self.kwargs_lens = [kwargs_sis]
        lens_model_class = LensModel(lens_model_list=lens_model_list)

        kwargs_sersic = {
            "amp": 1.0,
            "R_sersic": 0.1,
            "n_sersic": 2,
            "center_x": 0,
            "center_y": 0,
        }
        # 'SERSIC_ELLIPSE': elliptical Sersic profile
        phi, q = 0.2, 0.9
        e1, e2 = param_util.phi_q2_ellipticity(phi, q)
        kwargs_sersic_ellipse = {
            "amp": 1.0,
            "R_sersic": 0.6,
            "n_sersic": 7,
            "center_x": 0,
            "center_y": 0,
            "e1": e1,
            "e2": e2,
        }

        lens_light_model_list = ["SERSIC"]
        self.kwargs_lens_light = [kwargs_sersic]
        lens_light_model_class = LightModel(light_model_list=lens_light_model_list)
        source_model_list = ["SERSIC_ELLIPSE"]
        self.kwargs_source = [kwargs_sersic_ellipse]
        source_model_class = LightModel(light_model_list=source_model_list)
        self.kwargs_ps = [
            {"ra_source": 0.01, "dec_source": 0.0, "source_amp": 1.0}
        ]  # quasar point source position in the source plane and intrinsic brightness
        point_source_class = PointSource(
            point_source_type_list=["SOURCE_POSITION"], fixed_magnification_list=[True]
        )
        kwargs_numerics = {
            "supersampling_factor": 2,
            "supersampling_convolution": False,
        }

        self.imageLinearFit = ImageLinearFit(
            data_class,
            psf_class,
            lens_model_class,
            source_model_class,
            lens_light_model_class,
            point_source_class,
            kwargs_numerics=kwargs_numerics,
        )
        image_sim = sim_util.simulate_simple(
            self.imageLinearFit,
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
        )
        data_class.update_data(image_sim)

    def test_likelihood_data_given_model(self):
        logL, _ = self.imageLinearFit.likelihood_data_given_model(
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
            source_marg=False,
        )
        npt.assert_almost_equal(logL, -5000, decimal=-3)

        logLmarg, _ = self.imageLinearFit.likelihood_data_given_model(
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
            source_marg=True,
        )
        npt.assert_almost_equal(logL - logLmarg, 0, decimal=-3)
        assert logLmarg < logL

    def test_image_linear_solve(self):
        model, error_map, cov_param, param = self.imageLinearFit.image_linear_solve(
            self.kwargs_lens,
            self.kwargs_source,
            self.kwargs_lens_light,
            self.kwargs_ps,
            inv_bool=False,
        )
        chi2_reduced = self.imageLinearFit.reduced_chi2(model, error_map)
        npt.assert_almost_equal(chi2_reduced, 1, decimal=1)

    def test_num_param_linear(self):
        num_param_linear = self.imageLinearFit.num_param_linear(
            self.kwargs_lens, self.kwargs_source, self.kwargs_lens_light, self.kwargs_ps
        )
        assert num_param_linear == 3

    def test_linear_response_matrix(self):
        A = self.imageLinearFit.linear_response_matrix(
            self.kwargs_lens, self.kwargs_source, self.kwargs_lens_light, self.kwargs_ps
        )
        n, m = np.shape(A)
        assert n == 3
        assert m == 100 * 100

    def test_linear_param_from_kwargs(self):
        param = self.imageLinearFit.linear_param_from_kwargs(
            self.kwargs_source, self.kwargs_lens_light, self.kwargs_ps
        )
        assert param[0] == self.kwargs_source[0]["amp"]
        assert param[1] == self.kwargs_lens_light[0]["amp"]
        assert param[2] == self.kwargs_ps[0]["source_amp"]

    def test_update_linear_kwargs(self):
        num = self.imageLinearFit.num_param_linear(
            self.kwargs_lens, self.kwargs_source, self.kwargs_lens_light, self.kwargs_ps
        )
        param = np.ones(num) * 10
        (
            kwargs_lens,
            kwargs_source,
            kwargs_lens_light,
            kwargs_ps,
        ) = self.imageLinearFit.update_linear_kwargs(
            param,
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_source,
            kwargs_lens_light=self.kwargs_lens_light,
            kwargs_ps=self.kwargs_ps,
        )
        assert kwargs_source[0]["amp"] == 10

    def test_error_response(self):
        C_D_response, model_error = self.imageLinearFit.error_response(
            kwargs_lens=self.kwargs_lens, kwargs_ps=self.kwargs_ps, kwargs_special=None
        )
        npt.assert_almost_equal(model_error, 0)

    def test_point_source_linear_response_set(self):
        kwargs_special = {"delta_x_image": [0.1, 0.1], "delta_y_image": [-0.1, -0.1]}
        (
            ra_pos,
            dec_pos,
            amp,
            num_point,
        ) = self.imageLinearFit.point_source_linear_response_set(
            self.kwargs_ps, self.kwargs_lens, kwargs_special, with_amp=True
        )
        ra, dec = self.imageLinearFit.PointSource.image_position(
            self.kwargs_ps, self.kwargs_lens
        )
        npt.assert_almost_equal(ra[0][0], ra_pos[0][0] - 0.1, decimal=5)

    def test_uniform_lens_light_linear_solve(self):
        num_pix = 20
        delta_pix = 0.1
        amp_sersic = 2.0
        amp_uniform = 10.0

        kwargs_data = sim_util.data_configure_simple(
            num_pix, delta_pix, exposure_time=100, background_rms=0.05
        )
        data_class = ImageData(**kwargs_data)
        psf_gauss = PSF(
            psf_type="GAUSSIAN", fwhm=0.5, truncation=5, pixel_size=delta_pix
        )
        psf_class = PSF(
            psf_type="PIXEL", kernel_point_source=psf_gauss.kernel_point_source
        )
        kwargs_sersic = {
            "amp": amp_sersic,
            "R_sersic": 0.2,
            "n_sersic": 2,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        kwargs_uniform = {"amp": amp_uniform}

        fit_sersic = ImageLinearFit(
            data_class,
            psf_class,
            lens_light_model_class=LightModel(["SERSIC"]),
        )
        fit_mixed = ImageLinearFit(
            data_class,
            psf_class,
            lens_light_model_class=LightModel(["SERSIC", "UNIFORM"]),
        )

        A_sersic = fit_sersic.linear_response_matrix(None, None, [kwargs_sersic], None)
        A_mixed = fit_mixed.linear_response_matrix(
            None, None, [kwargs_sersic, kwargs_uniform], None
        )
        npt.assert_allclose(A_mixed[0], A_sersic[0], rtol=1e-12, atol=1e-12)
        npt.assert_allclose(
            A_mixed[1], np.full(num_pix * num_pix, delta_pix**2), rtol=1e-12, atol=1e-12
        )

        sim_image = fit_mixed.image(
            kwargs_lens_light=[kwargs_sersic, kwargs_uniform],
            source_add=False,
            lens_light_add=True,
            point_source_add=False,
        )
        data_class.update_data(sim_image)
        model, _, _, param = fit_mixed.image_linear_solve(
            kwargs_lens_light=[kwargs_sersic, kwargs_uniform]
        )
        npt.assert_allclose(param, [amp_sersic, amp_uniform], rtol=1e-10, atol=1e-10)
        npt.assert_allclose(model, sim_image, rtol=1e-10, atol=1e-10)

        # Multi-component profile before UNIFORM must preserve component-to-row mapping.
        kwargs_mg = {
            "amp": [1.0, 2.0],
            "sigma": [0.1, 0.3],
            "center_x": 0.0,
            "center_y": 0.0,
        }
        fit_mg_uniform = ImageLinearFit(
            data_class,
            psf_class,
            lens_light_model_class=LightModel(["MULTI_GAUSSIAN", "UNIFORM"]),
        )
        A_mg_uniform = fit_mg_uniform.linear_response_matrix(
            None, None, [kwargs_mg, kwargs_uniform], None
        )
        assert A_mg_uniform.shape == (3, num_pix * num_pix)
        npt.assert_allclose(
            A_mg_uniform[2],
            np.full(num_pix * num_pix, delta_pix**2),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_uniform_lens_light_interferometry_natwt_and_unnormalized_psf(self):
        num_pix = 20
        delta_pix = 0.1
        amp_sersic = 2.0
        amp_uniform = 10.0
        kwargs_sersic = {
            "amp": amp_sersic,
            "R_sersic": 0.2,
            "n_sersic": 2,
            "center_x": 0.0,
            "center_y": 0.0,
        }
        kwargs_uniform = {"amp": amp_uniform}
        kwargs_lens_light = [kwargs_sersic, kwargs_uniform]

        psf_gauss = PSF(
            psf_type="GAUSSIAN", fwhm=0.5, truncation=5, pixel_size=delta_pix
        )
        kernel_norm = psf_gauss.kernel_point_source
        psf_norm = PSF(psf_type="PIXEL", kernel_point_source=kernel_norm)

        yy, xx = np.indices((41, 41))
        rr = np.sqrt((xx - 20) ** 2 + (yy - 20) ** 2)
        dirty_beam = np.sinc(rr * 0.5 / np.pi)
        psf_dirty = PSF(
            psf_type="PIXEL",
            kernel_point_source=dirty_beam,
            kernel_point_source_normalisation=False,
        )

        # interferometry_natwt without primary beam keeps UNIFORM convolved so
        # ImageModel.image matches the natwt linear solver.
        for psf_class in (psf_dirty, psf_norm):
            kwargs_data = sim_util.data_configure_simple(
                num_pix, delta_pix, exposure_time=np.inf, background_rms=0.05
            )
            kwargs_data["likelihood_method"] = "interferometry_natwt"
            data_class = ImageData(**kwargs_data)
            lens_light_model = LightModel(["SERSIC", "UNIFORM"])
            im_model = ImageModel(
                data_class, psf_class, lens_light_model_class=lens_light_model
            )
            sim_image = im_model.image(
                kwargs_lens_light=kwargs_lens_light,
                source_add=False,
                lens_light_add=True,
                point_source_add=False,
            )
            data_class.update_data(sim_image)
            fit = ImageLinearFit(
                data_class, psf_class, lens_light_model_class=lens_light_model
            )
            model, _, _, param = fit.image_linear_solve(
                kwargs_lens_light=kwargs_lens_light
            )
            npt.assert_allclose(
                param, [amp_sersic, amp_uniform], rtol=1e-10, atol=1e-10
            )
            npt.assert_allclose(model[1], sim_image, rtol=1e-10, atol=1e-10)
            A = fit.linear_response_matrix(None, None, kwargs_lens_light, None)
            expected_uniform_row = fit.ImageNumerics.re_size_convolve(
                np.ones(num_pix * num_pix), unconvolved=False
            ).ravel()
            npt.assert_allclose(A[1], expected_uniform_row, rtol=1e-12, atol=1e-12)

        # Unnormalized PIXEL PSF in diagonal mode preserves convolution and kernel norm.
        kwargs_data_diag = sim_util.data_configure_simple(
            num_pix, delta_pix, exposure_time=100, background_rms=0.05
        )
        data_diag = ImageData(**kwargs_data_diag)
        psf_scaled = PSF(
            psf_type="PIXEL",
            kernel_point_source=kernel_norm * 0.1,
            kernel_point_source_normalisation=False,
        )
        fit_unnorm = ImageLinearFit(
            data_diag,
            psf_scaled,
            lens_light_model_class=LightModel(["SERSIC", "UNIFORM"]),
        )
        A_unnorm = fit_unnorm.linear_response_matrix(
            None, None, kwargs_lens_light, None
        )
        expected_row = fit_unnorm.ImageNumerics.re_size_convolve(
            np.ones(num_pix * num_pix), unconvolved=False
        ).ravel()
        npt.assert_allclose(A_unnorm[1], expected_row, rtol=1e-12, atol=1e-12)
        npt.assert_allclose(
            A_unnorm[1].reshape(num_pix, num_pix)[10, 10], 0.001, rtol=1e-4
        )
        sim_unnorm = fit_unnorm.image(
            kwargs_lens_light=kwargs_lens_light,
            source_add=False,
            lens_light_add=True,
            point_source_add=False,
        )
        data_diag.update_data(sim_unnorm)
        model_unnorm, _, _, param_unnorm = fit_unnorm.image_linear_solve(
            kwargs_lens_light=kwargs_lens_light
        )
        npt.assert_allclose(
            param_unnorm, [amp_sersic, amp_uniform], rtol=1e-10, atol=1e-10
        )
        npt.assert_allclose(model_unnorm, sim_unnorm, rtol=1e-10, atol=1e-10)
