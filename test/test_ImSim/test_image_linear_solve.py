__author__ = "sibirrer"

import numpy as np

from lenstronomy.ImSim.image_linear_solve import ImageLinearFit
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

    def test_linear_response_uniform(self):
        """The linear response matrix and image() treat UNIFORM lens light alike."""
        data = ImageData(**sim_util.data_configure_simple(20, 0.1, 100, 1))
        psf = PSF(psf_type="PIXEL", kernel_point_source=np.ones((5, 5)))
        light_model = LightModel(
            light_model_list=["MULTI_GAUSSIAN", "UNIFORM", "SERSIC_ELLIPSE_Q_PHI"]
        )
        kwargs_lens_light = [
            {"amp": [1, 2], "sigma": [0.2, 0.4]},
            {"amp": 3},
            {"amp": 4, "R_sersic": 0.5, "n_sersic": 1, "q": 0.8, "phi": 0.3},
        ]
        model = ImageLinearFit(data, psf, lens_light_model_class=light_model)
        response = model.linear_response_matrix(None, None, kwargs_lens_light, None)
        npt.assert_allclose(response[2], 0.1**2)
        npt.assert_allclose(
            np.dot([1, 2, 3, 4], response),
            model.image(kwargs_lens_light=kwargs_lens_light).flatten(),
        )


def test_likelihood_point_source_redshifts():
    # the lens model is shared by the extended source and the point sources, a
    # repeated call has to give the same likelihood
    kwargs_data = sim_util.data_configure_simple(60, 0.05, 1000, 0.1, inverse=True)
    lens_model = LensModel(["SIE"], z_lens=0.5, z_source=2.0, z_source_convention=2.0)
    point_source = PointSource(
        ["LENSED_POSITION", "LENSED_POSITION"],
        lens_model=lens_model,
        fixed_magnification_list=[True, False],
        redshift_list=[1.0, 2.0],
    )
    data = ImageData(**kwargs_data)
    model = ImageLinearFit(
        data,
        PSF(psf_type="GAUSSIAN", fwhm=0.1, pixel_size=0.05),
        lens_model_class=lens_model,
        source_model_class=LightModel(["GAUSSIAN"]),
        point_source_class=point_source,
    )
    kwargs = {
        "kwargs_lens": [
            {"theta_E": 1.0, "e1": 0.1, "e2": 0.05, "center_x": 0, "center_y": 0}
        ],
        "kwargs_source": [
            {"amp": 100, "sigma": 0.1, "center_x": 0.05, "center_y": 0.02}
        ],
        "kwargs_ps": [
            {"ra_image": [1.1, -0.8], "dec_image": [0.25, -0.3], "source_amp": 10},
            {"ra_image": [0.3, -0.5], "dec_image": [1.0, -0.9], "point_amp": [5, 5]},
        ],
    }
    data.update_data(model.image(**kwargs))
    logL = [model.likelihood_data_given_model(**kwargs)[0] for _ in range(2)]
    npt.assert_allclose(logL[1], logL[0], rtol=1e-6, atol=1e-6)
    assert lens_model.z_source == 2.0
