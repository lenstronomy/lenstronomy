import pytest
import numpy as np
import numpy.testing as npt
import copy
from lenstronomy.Sampling.Likelihoods.position_likelihood import PositionLikelihood
from lenstronomy.Sampling.likelihood import Likelihood
from lenstronomy.Sampling.parameters import Param
from lenstronomy.PointSource.point_source import PointSource
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver
from astropy.cosmology import FlatLambdaCDM
from lenstronomy.Util.cosmo_util import get_astropy_cosmology


class TestPositionLikelihood(object):
    def setup_method(self):
        # compute image positions
        lensModel = LensModel(lens_model_list=["SIE"])
        lensModel_cs = LensModel(lens_model_list=["SIE"], cosmology_sampling=True)
        lensModel_mp = LensModel(
            lens_model_list=["SIE", "SIE"],
            multi_plane=True,
            lens_redshift_list=[0.5, 1],
            z_source=2,
            cosmo=FlatLambdaCDM(H0=70, Om0=0.3),
            cosmology_sampling=True,
            cosmology_model="FlatLambdaCDM",
        )
        solver = LensEquationSolver(lensModel=lensModel)
        solver_mp = LensEquationSolver(lensModel=lensModel_mp)

        self._kwargs_lens = [
            {"theta_E": 1, "e1": 0.1, "e2": -0.03, "center_x": 0, "center_y": 0}
        ]
        self._kwargs_lens_mp = [
            {"theta_E": 1, "e1": 0.1, "e2": -0.03, "center_x": 0, "center_y": 0},
            {"theta_E": 1, "e1": 0.1, "e2": -0.03, "center_x": 0.02, "center_y": 0.01},
        ]
        self.kwargs_lens_eqn_solver = {"min_distance": 0.1, "search_window": 10}
        x_pos, y_pos = solver.image_position_from_source(
            sourcePos_x=0.01,
            sourcePos_y=-0.01,
            kwargs_lens=self._kwargs_lens,
            **self.kwargs_lens_eqn_solver,
        )
        x_pos_mp, y_pos_mp = solver_mp.image_position_from_source(
            sourcePos_x=0.01,
            sourcePos_y=-0.01,
            kwargs_lens=self._kwargs_lens_mp,
            **self.kwargs_lens_eqn_solver,
        )

        point_source_class = PointSource(
            point_source_type_list=["LENSED_POSITION"],
            lens_model=lensModel,
            kwargs_lens_eqn_solver=self.kwargs_lens_eqn_solver,
        )
        self.ps_class = point_source_class
        point_source_class_cs = PointSource(
            point_source_type_list=["LENSED_POSITION"],
            lens_model=lensModel_cs,
            kwargs_lens_eqn_solver=self.kwargs_lens_eqn_solver,
        )
        point_source_class_mp = PointSource(
            point_source_type_list=["LENSED_POSITION"],
            lens_model=lensModel_mp,
            kwargs_lens_eqn_solver=self.kwargs_lens_eqn_solver,
        )
        self.likelihood = PositionLikelihood(
            point_source_class,
            image_position_uncertainty=0.005,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            ra_image_list=[x_pos],
            dec_image_list=[y_pos],
            source_position_likelihood=True,
            source_position_tolerance=0.001,
            force_no_add_image=False,
            restrict_image_number=False,
            max_num_images=None,
        )

        self.likelihood_all = PositionLikelihood(
            point_source_class,
            image_position_uncertainty=0.005,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            ra_image_list=[x_pos],
            dec_image_list=[y_pos],
            source_position_likelihood=True,
            source_position_tolerance=0.001,
            force_no_add_image=True,
            restrict_image_number=True,
            max_num_images=5,
        )

        self.likelihood_mp = PositionLikelihood(
            point_source_class_mp,
            image_position_uncertainty=0.005,
            image_position_likelihood=True,
        )

        self.likelihood_cs = PositionLikelihood(
            point_source_class_cs,
            image_position_uncertainty=0.005,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            ra_image_list=[x_pos],
            dec_image_list=[y_pos],
        )

        self._x_pos, self._y_pos = x_pos, y_pos
        self._x_pos_mp, self._y_pos_mp = x_pos_mp, y_pos_mp

    def test_raises(self):
        ps_class = PointSource(
            point_source_type_list=["SOURCE_POSITION"],
            lens_model=None,
            kwargs_lens_eqn_solver=self.kwargs_lens_eqn_solver,
        )

        npt.assert_warns(
            UserWarning,
            PositionLikelihood,
            ps_class,
            source_position_tolerance=0.001,
            source_position_likelihood=False,
        )
        npt.assert_raises(
            ValueError,
            PositionLikelihood,
            self.ps_class,
            max_num_images=None,
            restrict_image_number=True,
        )

    def test_image_position_likelihood(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        logL = self.likelihood.image_position_likelihood(
            kwargs_ps, self._kwargs_lens, sigma=0.01
        )
        npt.assert_almost_equal(logL, 0, decimal=8)

        kwargs_ps = [{"ra_image": self._x_pos + 0.01, "dec_image": self._y_pos}]
        logL = self.likelihood.image_position_likelihood(
            kwargs_ps, self._kwargs_lens, sigma=0.01
        )
        npt.assert_almost_equal(logL, -2, decimal=8)

        self.likelihood_all.image_position_likelihood(
            kwargs_ps, self._kwargs_lens, sigma=0.01
        )
        npt.assert_almost_equal(logL, -2, decimal=8)

    def test_astrometric_likelihood(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        kwargs_special = {
            "delta_x_image": [0, 0, 0, 0.0],
            "delta_y_image": [0, 0, 0, 0.0],
        }
        logL = self.likelihood.astrometric_likelihood(
            kwargs_ps, kwargs_special, sigma=0.01
        )
        npt.assert_almost_equal(logL, 0, decimal=8)

        kwargs_special = {
            "delta_x_image": [0, 0, 0, 0.01],
            "delta_y_image": [0, 0, 0, 0.01],
        }
        logL = self.likelihood.astrometric_likelihood(
            kwargs_ps, kwargs_special, sigma=0.01
        )
        npt.assert_almost_equal(logL, -1, decimal=8)

        logL = self.likelihood.astrometric_likelihood([], kwargs_special, sigma=0.01)
        npt.assert_almost_equal(logL, 0, decimal=8)

        logL = self.likelihood.astrometric_likelihood(kwargs_ps, {}, sigma=0.01)
        npt.assert_almost_equal(logL, 0, decimal=8)

    def test_check_additional_images(self):
        point_source_class = PointSource(
            point_source_type_list=["LENSED_POSITION"],
            additional_images_list=[True],
            lens_model=LensModel(lens_model_list=["SIE"]),
            kwargs_lens_eqn_solver=self.kwargs_lens_eqn_solver,
        )
        likelihood = PositionLikelihood(point_source_class)

        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        bool = likelihood.check_additional_images(kwargs_ps, self._kwargs_lens)
        assert bool is False
        kwargs_ps = [{"ra_image": self._x_pos[1:], "dec_image": self._y_pos[1:]}]
        bool = likelihood.check_additional_images(kwargs_ps, self._kwargs_lens)
        assert bool is True

    def test_solver_penalty(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        logL = self.likelihood.source_position_likelihood(
            self._kwargs_lens,
            kwargs_ps,
            hard_bound_rms=0.0001,
            sigma=0.001,
            verbose=False,
        )
        npt.assert_almost_equal(logL, 0, decimal=9)

        kwargs_ps = [{"ra_image": self._x_pos + 0.01, "dec_image": self._y_pos}]
        logL = self.likelihood.source_position_likelihood(
            self._kwargs_lens,
            kwargs_ps,
            hard_bound_rms=0.001,
            sigma=0.0001,
            verbose=False,
        )
        npt.assert_almost_equal(logL, -126467.04331894651, decimal=0)
        # assert logL == -np.inf

    def test_logL(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        kwargs_special = {
            "delta_x_image": [0, 0, 0, 0.0],
            "delta_y_image": [0, 0, 0, 0.0],
        }
        logL = self.likelihood.logL(
            self._kwargs_lens, kwargs_ps, kwargs_special, verbose=True
        )
        npt.assert_almost_equal(logL, 0, decimal=9)

    def test_source_position_likelihood(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        logL = self.likelihood.source_position_likelihood(
            self._kwargs_lens, kwargs_ps, sigma=0.01
        )
        npt.assert_almost_equal(logL, 0, decimal=9)
        x_pos = copy.deepcopy(self._x_pos)
        x_pos[0] += 0.01
        kwargs_ps = [{"ra_image": x_pos, "dec_image": self._y_pos}]
        logL = self.likelihood.source_position_likelihood(
            self._kwargs_lens, kwargs_ps, sigma=0.01
        )
        npt.assert_almost_equal(logL, -0.33011713058631054, decimal=4)

    def test_multiplane_position_likelihood(self):
        kwargs_ps = [
            {
                "ra_image": copy.deepcopy(self._x_pos_mp),
                "dec_image": copy.deepcopy(self._y_pos_mp),
            }
        ]
        logL = self.likelihood_mp.source_position_likelihood(
            self._kwargs_lens_mp,
            kwargs_ps,
            sigma=0.01,
        )
        npt.assert_almost_equal(logL, 0, decimal=9)

        # position shift (this does not return the same results everytime the code is run!)
        x_pos = copy.deepcopy(self._x_pos_mp)
        x_pos[0] += 0.01
        kwargs_ps_pos = [
            {"ra_image": x_pos, "dec_image": copy.deepcopy(self._y_pos_mp)}
        ]
        logL = self.likelihood_mp.source_position_likelihood(
            self._kwargs_lens_mp,
            kwargs_ps_pos,
            sigma=0.01,
        )
        npt.assert_almost_equal(logL, -0.45561141313119335, decimal=1)

    def test_cosmology_shift_mp(self):
        kwargs_ps_cosmo = [
            {
                "ra_image": copy.deepcopy(self._x_pos_mp),
                "dec_image": copy.deepcopy(self._y_pos_mp),
            }
        ]
        likelihood_mp_copy = copy.deepcopy(self.likelihood_mp)
        cosmo_new = get_astropy_cosmology(
            cosmology_model="FlatLambdaCDM", param_kwargs={"H0": 70, "Om0": 0.5}
        )
        likelihood_mp_copy._lensModel.update_cosmology(cosmo_new)

        logL_cosmo = likelihood_mp_copy.source_position_likelihood(
            self._kwargs_lens_mp,
            kwargs_ps_cosmo,
            sigma=0.01,
        )
        npt.assert_almost_equal(logL_cosmo, -0.012514763470246378, decimal=2)

    def test_cosmology_shift_sp(self):
        # in Single plane, we test that H0 does not change the likelihood
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        likelihood_cs_copy = copy.deepcopy(self.likelihood_cs)
        kwargs_special_shift = {"H0": 75, "Om0": 0.3}
        kwargs_special_base = {"H0": 70, "Om0": 0.3}
        logL_cosmo_shift = likelihood_cs_copy.logL(
            self._kwargs_lens, kwargs_ps, kwargs_special_shift, verbose=True
        )
        logL_cosmo_base = likelihood_cs_copy.logL(
            self._kwargs_lens, kwargs_ps, kwargs_special_base, verbose=True
        )

        npt.assert_almost_equal(logL_cosmo_base, logL_cosmo_shift, decimal=4)


class TestPositionLikelihoodCovariance(object):
    """Single-plane tests for image_position_cov_error support."""

    def setup_method(self):
        self.lens_model = LensModel(lens_model_list=["SIE"])
        solver = LensEquationSolver(lensModel=self.lens_model)
        self._kwargs_lens = [
            {"theta_E": 1, "e1": 0.1, "e2": -0.03, "center_x": 0, "center_y": 0}
        ]
        self._kwargs_solver = {"min_distance": 0.1, "search_window": 10}
        self._x_pos, self._y_pos = solver.image_position_from_source(
            sourcePos_x=0.01,
            sourcePos_y=-0.01,
            kwargs_lens=self._kwargs_lens,
            **self._kwargs_solver,
        )
        self.ps_class = PointSource(
            point_source_type_list=["LENSED_POSITION"],
            lens_model=self.lens_model,
            kwargs_lens_eqn_solver=self._kwargs_solver,
        )

    def test_single_cov_matches_isotropic_sigma(self):
        sigma = 0.01
        cov = np.diag([sigma**2, sigma**2])
        pl_sigma = PositionLikelihood(
            self.ps_class,
            image_position_uncertainty=sigma,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        pl_cov = PositionLikelihood(
            self.ps_class,
            image_position_cov_error=cov,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        kwargs_ps = [{"ra_image": self._x_pos + 0.005, "dec_image": self._y_pos - 0.01}]
        kwargs_special = {
            "delta_x_image": [0.002, -0.003, 0.004, -0.005],
            "delta_y_image": [-0.001, 0.006, -0.002, 0.003],
        }
        npt.assert_allclose(
            pl_cov.logL(self._kwargs_lens, kwargs_ps, kwargs_special),
            pl_sigma.logL(self._kwargs_lens, kwargs_ps, kwargs_special),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_asymmetric_and_correlated_single_cov(self):
        # Asymmetric axis-aligned covariance
        sigma_x, sigma_y = 0.01, 0.02
        cov_diag = np.array([[sigma_x**2, 0.0], [0.0, sigma_y**2]])
        pl_diag = PositionLikelihood(
            self.ps_class,
            image_position_cov_error=cov_diag,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        kwargs_ps_x = [{"ra_image": self._x_pos + 0.01, "dec_image": self._y_pos}]
        kwargs_ps_y = [{"ra_image": self._x_pos, "dec_image": self._y_pos + 0.01}]
        # 4 images shifted by 1 sigma in x => -0.5 * 4 = -2.0
        npt.assert_almost_equal(
            pl_diag.logL(self._kwargs_lens, kwargs_ps_x, {}), -2.0, decimal=10
        )
        # 4 images shifted by 0.5 sigma in y => -0.5 * 4 * 0.25 = -0.5
        npt.assert_almost_equal(
            pl_diag.logL(self._kwargs_lens, kwargs_ps_y, {}), -0.5, decimal=10
        )

        # Correlated 2D covariance
        cov_corr = np.array(
            [[0.01**2, 0.5 * 0.01 * 0.02], [0.5 * 0.01 * 0.02, 0.02**2]]
        )
        pl_corr = PositionLikelihood(
            self.ps_class,
            image_position_cov_error=cov_corr,
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        dx, dy = 0.004, -0.006
        delta = np.array([dx, dy])
        expected_one = -0.5 * float(delta.T @ np.linalg.inv(cov_corr) @ delta)
        kwargs_ps_corr = [{"ra_image": self._x_pos + dx, "dec_image": self._y_pos + dy}]
        npt.assert_allclose(
            pl_corr.logL(self._kwargs_lens, kwargs_ps_corr, {}),
            4 * expected_one,
            rtol=1e-12,
        )
        kwargs_special = {
            "delta_x_image": [dx, 0.0, 0.0, 0.0],
            "delta_y_image": [dy, 0.0, 0.0, 0.0],
        }
        npt.assert_allclose(
            pl_corr.astrometric_likelihood(
                kwargs_ps_corr, kwargs_special, cov_error=cov_corr
            ),
            expected_one,
            rtol=1e-12,
        )

    def test_per_image_cov_list_and_nested_component_list(self):
        n_img = len(self._x_pos)
        sigmas = np.array([0.01, 0.02, 0.04, 0.05])[:n_img]
        cov_list = [np.diag([s**2, (2 * s) ** 2]) for s in sigmas]
        dx, dy = 0.01, 0.02
        expected = -0.5 * np.sum((dx / sigmas) ** 2 + (dy / (2 * sigmas)) ** 2)
        kwargs_ps = [{"ra_image": self._x_pos + dx, "dec_image": self._y_pos + dy}]
        kwargs_special = {
            "delta_x_image": np.full(n_img, dx),
            "delta_y_image": np.full(n_img, dy),
        }

        for cov_input in (cov_list, np.array(cov_list), [cov_list]):
            pl = PositionLikelihood(
                self.ps_class,
                image_position_cov_error=cov_input,
                astrometric_likelihood=True,
                image_position_likelihood=True,
                source_position_likelihood=False,
                ra_image_list=[self._x_pos],
                dec_image_list=[self._y_pos],
            )
            npt.assert_allclose(
                pl.logL(self._kwargs_lens, kwargs_ps, kwargs_special),
                2 * expected,
                rtol=1e-12,
            )

        # Single-component 1-element list [cov] applies cov to all images
        cov_single = np.diag([0.01**2, 0.02**2])
        expected_single = -0.5 * n_img * ((dx / 0.01) ** 2 + (dy / 0.02) ** 2)
        pl_single_wrapped = PositionLikelihood(
            self.ps_class,
            image_position_cov_error=[cov_single],
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        npt.assert_allclose(
            pl_single_wrapped.logL(self._kwargs_lens, kwargs_ps, kwargs_special),
            2 * expected_single,
            rtol=1e-12,
        )

    def test_multiple_point_source_components_ragged_cov_list(self):
        solver = LensEquationSolver(lensModel=self.lens_model)
        x2, y2 = solver.image_position_from_source(
            sourcePos_x=0.3,
            sourcePos_y=0.0,
            kwargs_lens=self._kwargs_lens,
            **self._kwargs_solver,
        )
        ps_two = PointSource(
            point_source_type_list=["LENSED_POSITION", "LENSED_POSITION"],
            lens_model=self.lens_model,
            kwargs_lens_eqn_solver=self._kwargs_solver,
        )
        cov_comp0 = [
            np.diag([(0.01 * (j + 1)) ** 2, (0.02 * (j + 1)) ** 2])
            for j in range(len(self._x_pos))
        ]
        cov_comp1 = [
            np.diag([(0.03 * (j + 1)) ** 2, (0.04 * (j + 1)) ** 2])
            for j in range(len(x2))
        ]
        pl = PositionLikelihood(
            ps_two,
            image_position_cov_error=[cov_comp0, cov_comp1],
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos, x2],
            dec_image_list=[self._y_pos, y2],
        )
        dx, dy = 0.005, -0.01
        kwargs_ps = [
            {"ra_image": self._x_pos + dx, "dec_image": self._y_pos + dy},
            {"ra_image": x2 + dx, "dec_image": y2 + dy},
        ]
        delta = np.array([dx, dy])
        expected = -0.5 * sum(
            float(delta.T @ np.linalg.inv(c) @ delta) for c in cov_comp0 + cov_comp1
        )
        npt.assert_allclose(
            pl.logL(self._kwargs_lens, kwargs_ps, {}), expected, rtol=1e-12
        )

    def test_multiple_components_with_astrometric_likelihood(self):
        solver = LensEquationSolver(lensModel=self.lens_model)
        x2, y2 = solver.image_position_from_source(
            sourcePos_x=0.3,
            sourcePos_y=0.0,
            kwargs_lens=self._kwargs_lens,
            **self._kwargs_solver,
        )
        ps_two = PointSource(
            point_source_type_list=["LENSED_POSITION", "LENSED_POSITION"],
            lens_model=self.lens_model,
            kwargs_lens_eqn_solver=self._kwargs_solver,
        )
        # Case 1: ragged per-image lists [cov_comp0 (4), cov_comp1 (2)]
        cov_comp0 = [
            np.diag([(0.01 * (j + 1)) ** 2, (0.02 * (j + 1)) ** 2])
            for j in range(len(self._x_pos))
        ]
        cov_comp1 = [
            np.diag([(0.03 * (j + 1)) ** 2, (0.04 * (j + 1)) ** 2])
            for j in range(len(x2))
        ]
        pl_ragged = PositionLikelihood(
            ps_two,
            image_position_cov_error=[cov_comp0, cov_comp1],
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos, x2],
            dec_image_list=[self._y_pos, y2],
        )
        dx, dy = 0.01, 0.0
        delta = np.array([dx, dy])
        kwargs_ps_ragged = [
            {"ra_image": self._x_pos + dx, "dec_image": self._y_pos + dy},
            {"ra_image": x2 + dx, "dec_image": y2 + dy},
        ]
        kwargs_special_ragged = {
            "delta_x_image": np.full(len(self._x_pos), dx),
            "delta_y_image": np.full(len(self._x_pos), dy),
        }
        expected_img_pos = -0.5 * sum(
            float(delta.T @ np.linalg.inv(c) @ delta) for c in cov_comp0 + cov_comp1
        )
        expected_astro = -0.5 * sum(
            float(delta.T @ np.linalg.inv(c) @ delta) for c in cov_comp0
        )
        npt.assert_allclose(
            pl_ragged.logL(self._kwargs_lens, kwargs_ps_ragged, kwargs_special_ragged),
            expected_img_pos + expected_astro,
            rtol=1e-12,
        )

        # Case 2: 2+2 system with per-component single matrices [cov0, cov1]
        cov0 = np.diag([0.01**2, 0.01**2])
        cov1 = np.diag([0.1**2, 0.1**2])
        pl_pair = PositionLikelihood(
            ps_two,
            image_position_cov_error=[cov0, cov1],
            astrometric_likelihood=True,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[x2, x2],
            dec_image_list=[y2, y2],
        )
        kwargs_ps_pair = [
            {"ra_image": x2, "dec_image": y2},
            {"ra_image": x2, "dec_image": y2},
        ]
        kwargs_special_pair = {
            "delta_x_image": [0.01, 0.01],
            "delta_y_image": [0.0, 0.0],
        }
        # Only component 0's cov0 applies to both astrometric shifts: -0.5 * (1 + 1)
        npt.assert_allclose(
            pl_pair.logL(self._kwargs_lens, kwargs_ps_pair, kwargs_special_pair),
            -1.0,
            rtol=1e-12,
        )

    def test_astrometric_eager_validation_and_caching(self, monkeypatch):
        from lenstronomy.Sampling.Likelihoods import position_likelihood as pl_mod

        with pytest.raises(ValueError):
            PositionLikelihood(
                self.ps_class,
                image_position_cov_error=np.array([[1.0, 0.5], [0.0, 1.0]]),
                astrometric_likelihood=True,
                image_position_likelihood=False,
                source_position_likelihood=False,
            )

        cov = np.diag([0.01**2, 0.02**2])
        pl = PositionLikelihood(
            self.ps_class,
            image_position_cov_error=cov,
            astrometric_likelihood=True,
            image_position_likelihood=False,
            source_position_likelihood=False,
        )
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        kwargs_special = {
            "delta_x_image": [0.01, 0.0, 0.0, 0.0],
            "delta_y_image": [0.0, 0.02, 0.0, 0.0],
        }

        def fail_inv(_arr):
            raise AssertionError("inv() should not be called during logL")

        monkeypatch.setattr(pl_mod, "inv", fail_inv)
        npt.assert_allclose(
            pl.logL(self._kwargs_lens, kwargs_ps, kwargs_special),
            -1.0,
            rtol=1e-12,
        )

    def test_likelihood_class_forwards_image_position_cov_error(self):
        kwargs_model = {
            "lens_model_list": ["SIE"],
            "point_source_model_list": ["LENSED_POSITION"],
        }
        kwargs_data_joint = {
            "ra_image_list": [self._x_pos],
            "dec_image_list": [self._y_pos],
        }
        cov = np.diag([0.01**2, 0.02**2])
        param_class = Param(kwargs_model=kwargs_model)
        likelihood = Likelihood(
            kwargs_data_joint=kwargs_data_joint,
            kwargs_model=kwargs_model,
            param_class=param_class,
            image_likelihood=False,
            image_position_likelihood=True,
            source_position_likelihood=False,
            image_position_cov_error=cov,
        )
        kwargs_return = {
            "kwargs_lens": self._kwargs_lens,
            "kwargs_ps": [{"ra_image": self._x_pos, "dec_image": self._y_pos + 0.02}],
        }
        npt.assert_almost_equal(
            likelihood.log_likelihood(kwargs_return), -2.0, decimal=10
        )

    def test_invalid_cov_errors_raise(self):
        kwargs_ps = [{"ra_image": self._x_pos, "dec_image": self._y_pos}]
        for bad_cov in (
            0.01,
            np.array(0.01),
            [np.array(0.01)],
            np.eye(3),
            np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            np.array([[1.0, 0.5], [0.0, 1.0]]),  # asymmetric
            np.array([[1.0, 1.0], [1.0, 1.0]]),  # singular
            np.array([[-1.0, 0.0], [0.0, 1.0]]),  # indefinite
            [np.eye(2), np.eye(2)],  # wrong image count (2 != 4)
        ):
            with pytest.raises(ValueError):
                PositionLikelihood(
                    self.ps_class,
                    image_position_cov_error=bad_cov,
                    image_position_likelihood=True,
                    source_position_likelihood=False,
                    ra_image_list=[self._x_pos],
                    dec_image_list=[self._y_pos],
                )
        ps_two = PointSource(
            point_source_type_list=["LENSED_POSITION", "LENSED_POSITION"],
            lens_model=self.lens_model,
            kwargs_lens_eqn_solver=self._kwargs_solver,
        )
        with pytest.raises(ValueError):
            PositionLikelihood(
                ps_two,
                image_position_cov_error=[np.array(0.01), np.eye(2)],
                astrometric_likelihood=True,
                image_position_likelihood=False,
                source_position_likelihood=False,
            )
        pl = PositionLikelihood(
            self.ps_class,
            image_position_likelihood=True,
            source_position_likelihood=False,
            ra_image_list=[self._x_pos],
            dec_image_list=[self._y_pos],
        )
        with pytest.raises(ValueError):
            pl.image_position_likelihood(kwargs_ps, self._kwargs_lens)
        with pytest.raises(ValueError):
            pl.astrometric_likelihood(
                kwargs_ps,
                {"delta_x_image": [0.01], "delta_y_image": [0.0]},
            )


if __name__ == "__main__":
    pytest.main()
