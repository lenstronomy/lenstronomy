__author__ = "sibirrer"

import copy

import numpy.testing as npt
import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.LensModel.Solver.epl_shear_solver import caustics_epl_shear
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
from lenstronomy.LensModel.lens_model import LensModel


class TestLensEquationSolver(object):
    def setup_method(self):
        """

        :return:
        """
        pass

    def test_spep_sis(self):
        lens_model_list = ["SPEP", "SIS"]
        lensModel = LensModel(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.1
        sourcePos_y = -0.1
        min_distance = 0.05
        search_window = 10
        gamma = 1.9
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": gamma,
                "e1": 0.2,
                "e2": -0.03,
                "center_x": 0.1,
                "center_y": -0.1,
            },
            {"theta_E": 0.1, "center_x": 0.5, "center_y": 0},
        ]
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)

    def test_nfw(self):
        lens_model_list = ["NFW_ELLIPSE_POTENTIAL", "SIS"]
        lensModel = LensModel(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.1
        sourcePos_y = -0.1
        min_distance = 0.05
        search_window = 10
        Rs = 4.0
        kwargs_lens = [
            {
                "alpha_Rs": 1.0,
                "Rs": Rs,
                "e1": 0.2,
                "e2": -0.03,
                "center_x": 0.1,
                "center_y": -0.1,
            },
            {"theta_E": 1, "center_x": 0, "center_y": 0},
        ]
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
            verbose=True,
            magnification_limit=1,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)

    def test_multiplane(self):
        lens_model_list = ["SPEP", "SIS"]
        lensModel = LensModel(
            lens_model_list,
            z_source=1.0,
            lens_redshift_list=[0.5, 0.3],
            multi_plane=True,
        )
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.1
        sourcePos_y = -0.1
        min_distance = 0.05
        search_window = 10
        gamma = 1.9
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": gamma,
                "e1": 0.2,
                "e2": -0.03,
                "center_x": 0.1,
                "center_y": -0.1,
            },
            {"theta_E": 0.1, "center_x": 0.5, "center_y": 0},
        ]
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)

    def test_deflectors_at_different_redshifts(self):
        # f_xy and f_yx differ when the deflectors are in different planes
        lens_model = LensModel(
            ["SIS", "SIS"],
            lens_redshift_list=[0.5, 1.0],
            z_source=1.5,
            multi_plane=True,
            cosmo=FlatLambdaCDM(H0=70, Om0=0.6),
        )
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0, "center_y": 0},
            {"theta_E": 0.3, "center_x": 0.2, "center_y": 0},
        ]
        x_source, y_source = 0.103, 0.047

        x_image, y_image = LensEquationSolver(lens_model).image_position_from_source(
            x_source, y_source, kwargs_lens
        )

        # roots of the lens equation found with scipy.optimize.fsolve
        order = np.argsort(x_image)
        npt.assert_allclose(x_image[order], [0.10967, 0.55173, 0.79099], atol=1e-4)
        npt.assert_allclose(y_image[order], [1.33404, -1.15479, -0.12583], atol=1e-4)
        beta_x, beta_y = lens_model.ray_shooting(x_image, y_image, kwargs_lens)
        npt.assert_allclose(beta_x, x_source, atol=1e-8)
        npt.assert_allclose(beta_y, y_source, atol=1e-8)

    def test_central_image(self):
        lens_model_list = ["SPEP", "SIS", "SHEAR"]
        kwargs_spep = {
            "theta_E": 1,
            "gamma": 2,
            "e1": 0.2,
            "e2": -0.03,
            "center_x": 0,
            "center_y": 0,
        }
        kwargs_sis = {"theta_E": 1, "center_x": 1.5, "center_y": 0}
        kwargs_shear = {"gamma1": 0.01, "gamma2": 0}
        kwargs_lens = [kwargs_spep, kwargs_sis, kwargs_shear]
        lensModel = LensModel(lens_model_list)
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.1
        sourcePos_y = -0.1
        min_distance = 0.05
        search_window = 10
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        print(x_pos, y_pos)
        assert len(x_pos) == 4

    def test_example(self):
        lens_model_list = ["SPEP", "SHEAR"]
        lensModel = LensModel(lens_model_list)

        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.03
        sourcePos_y = 0.0
        min_distance = 0.05
        search_window = 10
        gamma = 2.0
        gamma1, gamma2 = -0.04, -0.1
        kwargs_shear = {
            "gamma1": gamma1,
            "gamma2": gamma2,
        }  # shear values to the source plane
        kwargs_spemd = {
            "theta_E": 1.0,
            "gamma": gamma,
            "center_x": 0.0,
            "center_y": 0.0,
            "e1": 0.01,
            "e2": 0.05,
        }  # parameters of the deflector lens model

        kwargs_lens = [kwargs_spemd, kwargs_shear]
        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
            arrival_time_sort=True,
        )

        (
            x_pos_non_linear,
            y_pos_non_linear,
        ) = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            min_distance=min_distance,
            search_window=search_window,
            precision_limit=10 ** (-10),
            num_iter_max=10,
            arrival_time_sort=True,
            non_linear=True,
        )

        x_pos_stoch, y_pos_stoch = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            solver="stochastic",
            search_window=search_window,
            precision_limit=10 ** (-10),
            arrival_time_sort=True,
            x_center=0,
            y_center=0,
            num_random=100,
        )
        assert len(x_pos) == 4
        assert len(x_pos_stoch) == 4
        assert len(x_pos_non_linear) == 4
        npt.assert_almost_equal(x_pos, x_pos_stoch, decimal=5)
        npt.assert_almost_equal(x_pos, x_pos_non_linear, decimal=5)

    def test_analytical_lens_equation_solver(self):
        lensModel = LensModel(["EPL_NUMBA", "SHEAR"])
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.03
        sourcePos_y = 0.0
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": 2.2,
                "center_x": 0.01,
                "center_y": 0.02,
                "e1": 0.01,
                "e2": 0.05,
            },
            {"gamma1": -0.04, "gamma2": -0.1, "ra_0": 0.01, "dec_0": 0.02},
        ]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="analytical"
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) >= 4
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

        x_pos_ls, y_pos_ls = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="analytical"
        )
        for x, y in zip(
            x_pos_ls, y_pos_ls
        ):  # Check if it found all solutions lenstronomy found
            assert np.sqrt((x - x_pos) ** 2 + (y - y_pos) ** 2).min() < 1e-8

        # here we test with shear and mass profile centroids not aligned
        lensModel = LensModel(["EPL_NUMBA", "SHEAR"])
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.03
        sourcePos_y = 0.0
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": 2.2,
                "center_x": 0.01,
                "center_y": 0.02,
                "e1": 0.01,
                "e2": 0.05,
            },
            {"gamma1": -0.04, "gamma2": -0.1, "ra_0": 0.0, "dec_0": 1.0},
        ]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="analytical"
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) >= 2
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

    def test_lens_equation_analytical_mst(self):
        # here we test with convergence shear and mass profile centroids not aligned
        lensModel = LensModel(["EPL", "SHEAR", "CONVERGENCE"])
        lensEquationSolver = LensEquationSolver(lensModel)
        sourcePos_x = 0.02
        sourcePos_y = 0.02
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": 2.2,
                "center_x": 0.0,
                "center_y": 0.0,
                "e1": 0.01,
                "e2": 0.05,
            },
            {"gamma1": -0.04, "gamma2": -0.1, "ra_0": 0.0, "dec_0": 1.0},
            {"kappa": 0.2, "ra_0": 0, "dec_0": 0},
        ]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="analytical"
        )
        x_pos_num, y_pos_num = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="lenstronomy"
        )

        npt.assert_almost_equal(x_pos, x_pos_num)

        print(kwargs_lens, "test kwargs_lens")
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) >= 2
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

    def test_caustics(self):
        lm = LensModel(["EPL_NUMBA", "SHEAR"])
        leqs = LensEquationSolver(lm)

        kwargs = [
            {
                "theta_E": 1.0,
                "e1": 0.5,
                "e2": 0.1,
                "center_x": 0.0,
                "center_y": 0.0,
                "gamma": 1.9,
            },
            {"gamma1": 0.03, "gamma2": 0.01, "ra_0": 0.0, "dec_0": 0.0},
        ]

        # Calculate the caustics and a few critical curves.
        caus = caustics_epl_shear(kwargs, return_which="caustic")
        lensplane_caus = caustics_epl_shear(
            kwargs, return_which="caustic", sourceplane=False
        )
        cut = caustics_epl_shear(kwargs, return_which="cut")
        lensplane_cut = caustics_epl_shear(
            kwargs, return_which="cut", sourceplane=False
        )
        twoimg = caustics_epl_shear(kwargs, return_which="double")
        fourimg = caustics_epl_shear(kwargs, return_which="quad")
        min_mag = np.abs(lm.magnification(*lensplane_caus, kwargs)).min()
        assert min_mag > 1e12
        assert np.abs(lm.magnification(*lensplane_cut, kwargs)).min() > 1e12

        # Test whether the caustics indeed the number of images they say
        N = 20
        xpl, ypl = np.linspace(-1, 1, N), np.linspace(-1, 1, N)
        xgr, ygr = np.meshgrid(xpl, ypl, indexing="ij")
        xf, yf = xgr.flatten(), ygr.flatten()
        sols = [
            leqs.image_position_from_source(x, y, kwargs, solver="analytical")
            for x, y in zip(xf, yf)
        ]
        numsols = np.array([len(p[0]) for p in sols])

        from matplotlib.path import Path

        points = np.vstack((xf, yf)).T

        p = Path(twoimg.T)  # make a polygon
        grid2img = p.contains_points(points)
        assert np.all(numsols[grid2img] >= 2)

        p = Path(fourimg.T)  # make a polygon
        grid4img = p.contains_points(points)
        assert np.all(numsols[grid4img] >= 4)

    def test_caustics_t_gt_1(self):
        kwargs = [
            {
                "theta_E": 1.0,
                "e1": 0.2,
                "e2": 0.05,
                "center_x": 0.0,
                "center_y": 0.0,
                "gamma": 2.2,
            },
            {"gamma1": 0.03, "gamma2": 0.01, "ra_0": 0.0, "dec_0": 0.0},
        ]
        caus = caustics_epl_shear(kwargs, return_which="caustic")
        cut = caustics_epl_shear(kwargs, return_which="cut")
        assert caus.shape == (2, 500)
        assert cut.shape == (2, 500)
        assert np.all(np.isfinite(caus))
        assert np.all(np.isfinite(cut))

    def test_analytical_sie(self):
        sourcePos_x = 0.03
        sourcePos_y = 0.0

        lensModel = LensModel(["SIE", "CONVERGENCE"])
        lensEquationSolver = LensEquationSolver(lensModel)
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0, "e1": 0.5, "e2": 0.05},
            {"kappa": 0.2, "ra_0": 0, "dec_0": 0},
        ]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            solver="analytical",
            magnification_limit=1e-3,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) == 4
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

    def test_analytical_sis(self):
        sourcePos_x = 0.03
        sourcePos_y = 0.0

        lensModel = LensModel(["SIS", "SHEAR", "CONVERGENCE"])
        lensEquationSolver = LensEquationSolver(lensModel)
        kwargs_lens = [
            {"theta_E": 1.0, "center_x": 0.0, "center_y": 0.0},
            {"gamma1": 0.1, "gamma2": -0.02},
            {"kappa": 0.2, "ra_0": 0, "dec_0": 0},
        ]

        x_pos, y_pos = lensEquationSolver.image_position_from_source(
            sourcePos_x,
            sourcePos_y,
            kwargs_lens,
            solver="analytical",
            magnification_limit=1e-3,
        )
        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) == 4
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

    def test_lens_equation_scaling(self):
        # here we test with convergence shear and mass profile centroids not aligned
        z_source = 5
        z_lens = 0.5
        z_source_convention = 2

        lensModel = LensModel(
            ["EPL", "SHEAR", "CONVERGENCE"],
            z_lens=z_lens,
            z_source=z_source,
            z_source_convention=z_source_convention,
        )
        lensEquationSolver = LensEquationSolver(lensModel)

        alpha_scaling = lensModel.lens_model.alpha_scaling
        lensModel_no_scaling = LensModel(["EPL", "SHEAR", "CONVERGENCE"])
        lensEquationSolver_no_scaling = LensEquationSolver(lensModel_no_scaling)

        sourcePos_x = 0.02
        sourcePos_y = 0.02
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": 2.2,
                "center_x": 0.0,
                "center_y": 0.0,
                "e1": 0.01,
                "e2": 0.05,
            },
            {"gamma1": -0.04, "gamma2": -0.1, "ra_0": 0.0, "dec_0": 1.0},
            {"kappa": 0.2, "ra_0": 0, "dec_0": 0},
        ]

        kwargs_lens_scaling = copy.deepcopy(kwargs_lens)
        kwargs_lens_scaling[0]["theta_E"] *= alpha_scaling ** (
            1.0 / (kwargs_lens[0]["gamma"] - 1)
        )
        kwargs_lens_scaling[1]["gamma1"] *= alpha_scaling
        kwargs_lens_scaling[1]["gamma2"] *= alpha_scaling
        kwargs_lens_scaling[2]["kappa"] *= alpha_scaling

        # establishing the truth
        x_pos_num, y_pos_num = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="lenstronomy"
        )

        x_pos, y_pos = lensEquationSolver_no_scaling.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens_scaling, solver="analytical"
        )

        npt.assert_almost_equal(x_pos, x_pos_num)

        source_x, source_y = lensModel.ray_shooting(x_pos, y_pos, kwargs_lens)
        assert len(source_x) == len(source_y) >= 2
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

        x_pos_, y_pos_ = lensEquationSolver_no_scaling.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens_scaling, solver="lenstronomy"
        )

        npt.assert_almost_equal(x_pos_, x_pos)

        source_x, source_y = lensModel_no_scaling.ray_shooting(
            x_pos_, y_pos_, kwargs_lens_scaling
        )
        assert len(source_x) == len(source_y) >= 2
        npt.assert_almost_equal(sourcePos_x, source_x, decimal=10)
        npt.assert_almost_equal(sourcePos_y, source_y, decimal=10)

        x_pos_, y_pos_ = lensEquationSolver.image_position_from_source(
            sourcePos_x, sourcePos_y, kwargs_lens, solver="analytical"
        )
        npt.assert_almost_equal(x_pos_, x_pos)

    def test_assertions(self):
        lensModel = LensModel(["SPEP"])
        lensEquationSolver = LensEquationSolver(lensModel)
        kwargs_lens = [
            {
                "theta_E": 1,
                "gamma": 2,
                "e1": 0.2,
                "e2": -0.03,
                "center_x": 0,
                "center_y": 0,
            }
        ]
        with pytest.raises(ValueError):
            lensEquationSolver.image_position_from_source(
                0.1, 0.0, kwargs_lens, solver="analytical"
            )

        lensModel = LensModel(["EPL_NUMBA", "SHEAR"])
        lensEquationSolver = LensEquationSolver(lensModel)
        kwargs_lens = [
            {
                "theta_E": 1.0,
                "gamma": 2.2,
                "center_x": 0.0,
                "center_y": 0.0,
                "e1": 0.01,
                "e2": 0.05,
            },
            {"gamma1": -0.04, "gamma2": -0.1, "ra_0": 0.0, "dec_0": 0.0},
        ]

        with pytest.raises(ValueError):
            lensEquationSolver.image_position_from_source(
                0.1, 0.0, kwargs_lens, solver="nonexisting"
            )
        with pytest.raises(ValueError):
            lensModel = LensModel(
                ["SIE"],
                lens_redshift_list=[0.5],
                z_source=2,
                z_source_convention=2,
                multi_plane=True,
            )
            lensEquationSolver = LensEquationSolver(lensModel)
            lensEquationSolver.image_position_analytical(
                x=0, y=0, kwargs_lens=kwargs_lens
            )

    @pytest.mark.parametrize("multi_plane", [False, True])
    def test_no_candidates(self, multi_plane):
        """Without candidates for images, the lens model does not keep the parameters
        that the solver used."""
        kwargs_model = {"lens_model_list": ["NIE"]}
        if multi_plane:
            kwargs_model.update(
                {"multi_plane": True, "lens_redshift_list": [0.5], "z_source": 1.5}
            )
        lens_model = LensModel(**kwargs_model)
        kwargs_lens = [{"theta_E": 0.3, "e1": 0.1, "e2": 0.0, "s_scale": 0.5}]
        x, y = LensEquationSolver(lens_model).image_position_from_source(
            0, 20, kwargs_lens, min_distance=0.1, search_window=5
        )
        assert len(x) == 0

        kwargs_lens = [{"theta_E": 1.0, "e1": 0.1, "e2": 0.0, "s_scale": 0.1}]
        npt.assert_array_equal(
            lens_model.ray_shooting(1.5, 0.2, kwargs_lens),
            LensModel(**kwargs_model).ray_shooting(1.5, 0.2, kwargs_lens),
        )

    def test_analytical_lens_model_supported(self):
        from lenstronomy.LensModel.Solver.lens_equation_solver import (
            analytical_lens_model_support,
        )

        lens_model_list = ["SIE", "CONVERGENCE"]
        assert analytical_lens_model_support(lens_model_list)
        lens_model_list = ["SIE", "CONVERGENCE", "SIS"]
        assert not analytical_lens_model_support(lens_model_list)


def test_solver_with_two_bpl_profiles():
    lens_model = LensModel(["BPL", "BPL"])
    kwargs = {"a": 1.9, "a_c": 1.2, "r_c": 0.3, "e1": 0.1, "e2": 0, "center_y": 0}
    kwargs_lens = [
        {**kwargs, "b": 1.0, "center_x": 0},
        {**kwargs, "b": 0.3, "center_x": 1.5},
    ]
    x, y = LensEquationSolver(lens_model).image_position_from_source(
        0.1, 0.05, kwargs_lens
    )
    beta_x, beta_y = lens_model.ray_shooting(x, y, kwargs_lens)
    npt.assert_allclose(beta_x, 0.1, atol=1e-8)
    npt.assert_allclose(beta_y, 0.05, atol=1e-8)


def test_analytical_solver_convergence_offset():
    kwargs_lens = [
        {
            "theta_E": 1.0,
            "gamma": 2.1,
            "e1": 0.1,
            "e2": 0.05,
            "center_x": 0.1,
            "center_y": 0,
        },
        {"kappa": 0.1, "ra_0": 0.3, "dec_0": -0.2},
    ]
    lens_model = LensModel(["EPL", "CONVERGENCE"])
    x, y = LensEquationSolver(lens_model).image_position_from_source(
        0.05, 0.1, kwargs_lens, solver="analytical"
    )
    assert len(x) >= 2
    beta_x, beta_y = lens_model.ray_shooting(x, y, kwargs_lens)
    npt.assert_allclose(beta_x, 0.05, atol=1e-8)
    npt.assert_allclose(beta_y, 0.1, atol=1e-8)


def test_analytical_solver_convergence_first():
    kwargs_lens = [
        {"kappa": 0.1, "ra_0": 0.3, "dec_0": -0.2},
        {
            "theta_E": 1.0,
            "gamma": 2.1,
            "e1": 0.1,
            "e2": 0.05,
            "center_x": 0.1,
            "center_y": 0,
        },
    ]
    lens_model = LensModel(["CONVERGENCE", "EPL"])
    x, y = LensEquationSolver(lens_model).image_position_from_source(
        0.05, 0.1, kwargs_lens, solver="analytical"
    )
    assert len(x) >= 2
    beta_x, beta_y = lens_model.ray_shooting(x, y, kwargs_lens)
    npt.assert_allclose(beta_x, 0.05, atol=1e-8)
    npt.assert_allclose(beta_y, 0.1, atol=1e-8)


if __name__ == "__main__":
    pytest.main()
