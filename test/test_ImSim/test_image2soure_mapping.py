__author__ = "sibirrer"

import numpy as np
import numpy.testing as npt
import lenstronomy.Util.util as util
from astropy.cosmology import FlatwCDM
from lenstronomy.ImSim.image2source_mapping import Image2SourceMapping
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LightModel.light_model import LightModel
import pytest
import unittest


class TestMultiSourcePlane(object):
    def setup_method(self):
        lens_model_list = ["SIS", "SIS"]
        self.kwargs_lens = [
            {"theta_E": 1, "center_x": 0, "center_y": 0},
            {"theta_E": 0.5, "center_x": 1, "center_y": 1},
        ]
        single_plane = LensModel(lens_model_list=lens_model_list)
        multi_plane = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            z_source=3,
            lens_redshift_list=[0.2, 0.5],
            cosmo=None,
        )
        pseudo_multi_plane = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            z_source=3,
            lens_redshift_list=[0.5, 0.5],
            cosmo=None,
        )
        multi_plane_free_distance = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            z_source=2,
            lens_redshift_list=[0.2, 0.5],
            cosmo=None,
            distance_ratio_sampling=True,
        )
        multi_plane_free_cosmology = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            z_source=2,
            lens_redshift_list=[0.2, 0.5],
            cosmo=FlatwCDM(H0=70, Om0=0.3, w0=-0.5),
            cosmology_sampling=True,
            cosmology_model="FlatwCDM",
        )
        multi_plane_free_cosmology_2 = LensModel(
            lens_model_list=lens_model_list,
            multi_plane=True,
            z_source=2,
            lens_redshift_list=[0.2, 0.5],
            cosmo=FlatwCDM(H0=70, Om0=0.3, w0=-1.5),
            cosmology_sampling=True,
            cosmology_model="FlatwCDM",
        )

        light_model_list = ["SERSIC", "SERSIC"]
        self.kwargs_light = [
            {"amp": 1, "R_sersic": 1, "n_sersic": 2, "center_x": 0, "center_y": 0},
            {"amp": 2, "R_sersic": 0.5, "n_sersic": 1, "center_x": 1, "center_y": 1},
        ]

        # test single lens plane, single source plane
        self.singlePlane_singlePlane = Image2SourceMapping(
            single_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )

        # test single lens plane, single source plane with deflection list given
        self.singlePlane_pseudoMulti = Image2SourceMapping(
            single_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=[1, 1],
                source_redshift_list=None,
            ),
        )

        # test pseudo multi plane, single source plane
        self.pseudoMulti_pseudoMulti = Image2SourceMapping(
            pseudo_multi_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=[3, 3],
            ),
        )

        # test pseudo multi plane, single source plane
        self.pseudoMulti_single = Image2SourceMapping(
            pseudo_multi_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )

        # test multi lens plane, single source plane
        self.multi_single = Image2SourceMapping(
            multi_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )

        # test multi lens plane, single source plane with source redshift list given
        self.multi_pseudoMulti = Image2SourceMapping(
            multi_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=[3, 3],
            ),
        )

        # test multi lens plane, multi source plane
        self.multi_multi = Image2SourceMapping(
            multi_plane,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=[0.3, 2],
            ),
        )

        # test multi lens plane with distance sampling, single source plane
        self.multi_lens_free_distance_ratios = Image2SourceMapping(
            multi_plane_free_distance,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )

        # test multi lens plane with cosmology sampling, single source plane
        self.multi_lens_free_cosmology = Image2SourceMapping(
            multi_plane_free_cosmology,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )
        self.multi_lens_free_cosmology_2 = Image2SourceMapping(
            multi_plane_free_cosmology_2,
            LightModel(
                light_model_list,
                deflection_scaling_list=None,
                source_redshift_list=None,
            ),
        )

    def test_image_2_source(self):
        kwargs_special = {
            "factor_beta_1_2": 1,
        }
        x, y = np.arange(10), np.arange(10)
        source_x, source_y = self.multi_lens_free_distance_ratios.image2source(
            x,
            y,
            kwargs_lens=self.kwargs_lens,
            index_source=0,
            kwargs_special=kwargs_special,
        )
        assert len(source_x) == 10
        assert len(source_y) == 10

    def test_image_flux_split(self):
        kwargs_special = {
            "factor_beta_1_2": 1,
        }
        x, y = np.arange(10), np.arange(10)
        flux, n = self.multi_lens_free_distance_ratios.image_flux_split(
            x,
            y,
            kwargs_lens=self.kwargs_lens,
            kwargs_source=self.kwargs_light,
            kwargs_special=kwargs_special,
        )
        assert len(flux) == 2
        assert len(flux[0]) == 10
        assert n == 2

    def test_pseudo_multi_ray_tracing(self):
        x, y = util.make_grid(num_pix=10, delta_pix=0.5)
        kwargs_lens = self.kwargs_lens
        kwargs_light = self.kwargs_light
        flux_single_single = self.singlePlane_singlePlane.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        flux_single_pseudo = self.singlePlane_pseudoMulti.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        flux_pseudo_pseudo = self.pseudoMulti_pseudoMulti.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        flux_pseudo_single = self.pseudoMulti_single.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        npt.assert_almost_equal(flux_single_single, flux_single_pseudo, decimal=10)
        npt.assert_almost_equal(flux_single_single, flux_pseudo_pseudo, decimal=10)
        npt.assert_almost_equal(flux_single_single, flux_pseudo_single, decimal=10)

    def test_multi_ray_tracing(self):
        x, y = util.make_grid(num_pix=10, delta_pix=0.1)
        kwargs_lens = self.kwargs_lens
        kwargs_light = self.kwargs_light
        flux_multi_single = self.multi_single.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        flux_multi_pseudo = self.multi_pseudoMulti.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        npt.assert_almost_equal(flux_multi_pseudo, flux_multi_single, decimal=10)

        flux_multi_multi = self.multi_multi.image_flux_joint(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )

        # import matplotlib.pyplot as plt
        # plt.matshow(util.array2image(flux_multi_multi))
        # plt.show()
        npt.assert_almost_equal(np.sum(flux_multi_multi), 1454.689246553742, decimal=-1)

    def test_pseudo_ray_trace_functions_split(self):
        x, y = util.make_grid(num_pix=10, delta_pix=0.5)
        kwargs_lens = self.kwargs_lens
        kwargs_light = self.kwargs_light
        response_single_single, n1 = self.singlePlane_singlePlane.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        response_single_pseudo, n2 = self.singlePlane_pseudoMulti.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        response_pseudo_pseudo, n3 = self.pseudoMulti_pseudoMulti.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        response_pseudo_single, n4 = self.pseudoMulti_single.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        npt.assert_almost_equal(n1, n2, decimal=10)
        npt.assert_almost_equal(n1, n3, decimal=10)
        npt.assert_almost_equal(n1, n4, decimal=10)
        assert n1 == 2
        npt.assert_almost_equal(
            response_single_single[0], response_single_pseudo[0], decimal=10
        )
        npt.assert_almost_equal(
            response_single_single[0], response_pseudo_pseudo[0], decimal=10
        )
        npt.assert_almost_equal(
            response_single_single[0], response_pseudo_single[0], decimal=10
        )

        npt.assert_almost_equal(
            response_single_single[1], response_single_pseudo[1], decimal=10
        )
        npt.assert_almost_equal(
            response_single_single[1], response_pseudo_pseudo[1], decimal=10
        )
        npt.assert_almost_equal(
            response_single_single[1], response_pseudo_single[1], decimal=10
        )

    def test_multi_ray_trace_functions_split(self):
        x, y = util.make_grid(num_pix=10, delta_pix=0.1)
        kwargs_lens = self.kwargs_lens
        kwargs_light = self.kwargs_light
        response_multi_single, n1 = self.multi_single.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        response_multi_pseudo, n2 = self.multi_pseudoMulti.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        npt.assert_almost_equal(
            response_multi_pseudo[0], response_multi_single[0], decimal=10
        )
        npt.assert_almost_equal(
            response_multi_pseudo[1], response_multi_single[1], decimal=10
        )
        npt.assert_almost_equal(n1, n2, decimal=10)
        assert n1 == 2

        response_multi_multi, n = self.multi_multi.image_flux_split(
            x, y, kwargs_lens=kwargs_lens, kwargs_source=kwargs_light
        )
        npt.assert_almost_equal(np.sum(response_multi_multi), 1413, decimal=-1)

    def test_image2source(self):
        x, y = 1, 1
        beta_x, beta_y = self.multi_multi.image2source(
            x, y, kwargs_lens=self.kwargs_lens, index_source=0
        )
        npt.assert_almost_equal(beta_x, 0.7433428403740511, decimal=2)

        beta_x0, beta_y0 = self.singlePlane_singlePlane.image2source(
            x, y, kwargs_lens=self.kwargs_lens, index_source=0
        )
        beta_x, beta_y = self.singlePlane_pseudoMulti.image2source(
            x, y, kwargs_lens=self.kwargs_lens, index_source=0
        )
        npt.assert_almost_equal(beta_x0, beta_x, decimal=10)
        beta_x, beta_y = self.pseudoMulti_pseudoMulti.image2source(
            x, y, kwargs_lens=self.kwargs_lens, index_source=0
        )
        npt.assert_almost_equal(beta_x0, beta_x, decimal=10)

        npt.assert_almost_equal(
            self.multi_lens_free_cosmology.image2source(
                x,
                y,
                kwargs_lens=self.kwargs_lens,
                index_source=0,
                kwargs_special={"H0": 70, "Om0": 0.3, "w0": -0.5},
            ),
            self.multi_lens_free_cosmology_2.image2source(
                x,
                y,
                kwargs_lens=self.kwargs_lens,
                index_source=0,
                kwargs_special={"H0": 70, "Om0": 0.3, "w0": -0.5},
            ),
            decimal=10,
        )

    def test__re_order_split(self):
        lens_model = LensModel(
            lens_model_list=["SIS", "SIS"],
            multi_plane=True,
            lens_redshift_list=[0.5, 0.4],
            z_source=3,
        )
        mapping = Image2SourceMapping(
            lens_model,
            LightModel(
                light_model_list=["SERSIC", "SHAPELETS"],
                deflection_scaling_list=None,
                source_redshift_list=[2, 0.3],
            ),
        )
        n_list = [1, 2]
        response = np.zeros((3, 3))
        response[1:] = 1
        response_reshuffled = mapping._re_order_split(response, n_list)
        assert response_reshuffled[0, 0] == 1
        assert response_reshuffled[1, 0] == 0


class TestRaise(unittest.TestCase):
    def test_raise(self):
        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["SIS"],
                multi_plane=True,
                z_source=3,
                lens_redshift_list=[0.2],
                cosmo=None,
            )
            light_model = LightModel(
                light_model_list=["UNIFORM"],
                deflection_scaling_list=[1.0],
                source_redshift_list=None,
            )
            class_instance = Image2SourceMapping(lens_model, light_model)

        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["SIS"],
                multi_plane=True,
                z_source=3,
                lens_redshift_list=[0.2],
                cosmo=None,
            )
            light_model = LightModel(
                light_model_list=["UNIFORM"],
                deflection_scaling_list=None,
                source_redshift_list=[0, 1, 2],
            )
            class_instance = Image2SourceMapping(lens_model, light_model)

        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["SIS"],
                multi_plane=True,
                z_source=0.5,
                lens_redshift_list=[0.2],
                cosmo=None,
            )
            light_model = LightModel(
                light_model_list=["UNIFORM"],
                deflection_scaling_list=None,
                source_redshift_list=[1],
            )
            class_instance = Image2SourceMapping(lens_model, light_model)

        with self.assertRaises(ValueError):
            lens_model = LensModel(
                lens_model_list=["SIS"], multi_plane=False, z_source=0.5, cosmo=None
            )
            light_model = LightModel(
                light_model_list=["UNIFORM"], deflection_scaling_list=[1, 1]
            )
            class_instance = Image2SourceMapping(lens_model, light_model)


def test_single_source_redshift_below_lens_z_source():
    lens_model = LensModel(
        ["SIS"], lens_redshift_list=[0.5], z_source=3.0, multi_plane=True
    )
    kwargs_lens = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}]
    gaussian = {"amp": 1, "sigma": 0.3, "center_x": 0.1, "center_y": 0}
    x, y = np.array([1.2, 0.9]), np.array([0.1, 0.3])

    light_model = LightModel(["GAUSSIAN"], source_redshift_list=[1.0])
    mapping = Image2SourceMapping(lens_model, light_model)
    flux = mapping.image_flux_joint(x, y, kwargs_lens, [gaussian])

    lens_model_z1 = LensModel(
        ["SIS"],
        lens_redshift_list=[0.5],
        z_source=1.0,
        z_source_convention=3.0,
        multi_plane=True,
    )
    beta_x, beta_y = lens_model_z1.ray_shooting(x, y, kwargs_lens)
    flux_z1 = LightModel(["GAUSSIAN"]).surface_brightness(beta_x, beta_y, [gaussian])
    npt.assert_allclose(flux, flux_z1)


def test_image_flux_joint_k_unsorted_redshifts():
    lens_model = LensModel(
        ["SIS"], lens_redshift_list=[0.5], z_source=3.0, multi_plane=True
    )
    kwargs_lens = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}]
    gaussian = {"amp": 1, "sigma": 0.3, "center_x": 0.1, "center_y": 0}
    x, y = np.array([1.2, 0.9]), np.array([0.1, 0.3])

    def flux(redshift_list, k=None):
        light_model = LightModel(
            ["GAUSSIAN"] * len(redshift_list), source_redshift_list=redshift_list
        )
        mapping = Image2SourceMapping(lens_model, light_model)
        return mapping.image_flux_joint(
            x, y, kwargs_lens, [gaussian] * len(redshift_list), k=k
        )

    npt.assert_allclose(flux([3.0, 1.0], k=1), flux([1.0]))
    npt.assert_allclose(flux([3.0, 1.0], k=0), flux([3.0]))


def test_image_flux_joint_k_list():
    kwargs_lens = [{"theta_E": 1.0, "center_x": 0, "center_y": 0}]
    gaussian = {"amp": 1, "sigma": 0.3, "center_x": 0.1, "center_y": 0}
    x, y = np.array([1.2, 0.9]), np.array([0.1, 0.3])

    # single lens plane with deflection_scaling_list
    lens_sp = LensModel(["SIS"])
    light_sp = LightModel(["GAUSSIAN", "GAUSSIAN"], deflection_scaling_list=[1.0, 0.5])
    map_sp = Image2SourceMapping(lens_sp, light_sp)
    npt.assert_allclose(
        map_sp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=[0, 1]),
        map_sp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian]),
    )
    npt.assert_allclose(
        map_sp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=[1]),
        map_sp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=1),
    )

    # multi-lens plane with source_redshift_list
    lens_mp = LensModel(
        ["SIS"], lens_redshift_list=[0.5], z_source=3.0, multi_plane=True
    )
    light_mp = LightModel(["GAUSSIAN", "GAUSSIAN"], source_redshift_list=[3.0, 1.0])
    map_mp = Image2SourceMapping(lens_mp, light_mp)
    npt.assert_allclose(
        map_mp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=[0, 1]),
        map_mp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian]),
    )
    npt.assert_allclose(
        map_mp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=[1]),
        map_mp.image_flux_joint(x, y, kwargs_lens, [gaussian, gaussian], k=1),
    )


if __name__ == "__main__":
    pytest.main()
