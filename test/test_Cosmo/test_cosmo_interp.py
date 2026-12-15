import numpy as np
import pytest
import numpy.testing as npt
from astropy.cosmology import FlatLambdaCDM, LambdaCDM
from lenstronomy.Cosmo.cosmo_interp import CosmoInterp


class TestCosmoInterp(object):
    """"""

    def setup_method(self):
        self.H0_true = 70
        self.omega_m_true = 0.3
        self._ok_true = 0.1
        self.cosmo = FlatLambdaCDM(H0=self.H0_true, Om0=self.omega_m_true, Ob0=0.05)
        self.cosmo_interp = CosmoInterp(cosmo=self.cosmo, z_stop=3, num_interp=100)
        self.cosmo_ok = LambdaCDM(
            H0=self.H0_true,
            Om0=self.omega_m_true,
            Ode0=1.0 - self.omega_m_true - self._ok_true,
        )
        self.cosmo_interp_ok = CosmoInterp(
            cosmo=self.cosmo_ok, z_stop=3, num_interp=100
        )

        self.cosmo_ok_neg = LambdaCDM(
            H0=self.H0_true,
            Om0=self.omega_m_true,
            Ode0=1.0 - self.omega_m_true + self._ok_true,
        )
        self.cosmo_interp_ok_neg = CosmoInterp(
            cosmo=self.cosmo_ok_neg, z_stop=3, num_interp=100
        )

        # input interpolation classes
        z_list = np.linspace(start=0.01, stop=3, num=100)

        ang_dist_list = self.cosmo_ok.angular_diameter_distance(z_list).value
        Ok0 = self.cosmo_ok.Ok0
        dh = self.cosmo_ok.hubble_distance
        K = -Ok0 / dh**2
        self.cosmo_ok_input = CosmoInterp(
            cosmo=None,
            z_stop=None,
            num_interp=None,
            ang_dist_list=ang_dist_list,
            z_list=z_list,
            Ok0=Ok0,
            K=K.value,
        )

        ang_dist_list = self.cosmo_ok_neg.angular_diameter_distance(z_list).value
        Ok0 = self.cosmo_ok_neg.Ok0
        dh = self.cosmo_ok_neg.hubble_distance
        K = -Ok0 / dh**2
        self.cosmo_ok_neg_input = CosmoInterp(
            cosmo=None,
            z_stop=None,
            num_interp=None,
            ang_dist_list=ang_dist_list,
            z_list=z_list,
            Ok0=Ok0,
            K=K.value,
        )

    def test_angular_diameter_distance(self):
        z = 1.0
        da = self.cosmo.angular_diameter_distance([z])
        da_interp = self.cosmo_interp.angular_diameter_distance(z=[z])
        npt.assert_almost_equal(da_interp / da, 1, decimal=3)
        assert da.unit == da_interp.unit

        da = self.cosmo_ok.angular_diameter_distance(z)
        da_interp = self.cosmo_interp_ok.angular_diameter_distance(z)
        npt.assert_almost_equal(da_interp / da, 1, decimal=3)
        assert da.unit == da_interp.unit

        da_interp = self.cosmo_ok_input.angular_diameter_distance(z)
        npt.assert_almost_equal(da_interp / da, 1, decimal=3)
        assert da.unit == da_interp.unit

        da = self.cosmo_ok_neg.angular_diameter_distance(z)
        da_interp = self.cosmo_interp_ok_neg.angular_diameter_distance(z)
        npt.assert_almost_equal(da_interp / da, 1, decimal=3)
        assert da.unit == da_interp.unit

        da_interp = self.cosmo_ok_neg_input.angular_diameter_distance(z)
        print(da_interp, da, "test")
        npt.assert_almost_equal(da_interp / da, 1, decimal=3)
        assert da.unit == da_interp.unit

    def test_angular_diameter_distance_array(self):
        # test for array input
        z1 = 1.0
        z2 = 2.0
        da_z1 = self.cosmo.angular_diameter_distance([z1])
        da_z2 = self.cosmo.angular_diameter_distance([z2])
        da_interp = self.cosmo_interp.angular_diameter_distance([z1, z2])
        npt.assert_almost_equal(da_interp[0] / da_z1, 1, decimal=3)
        npt.assert_almost_equal(da_interp[1] / da_z2, 1, decimal=3)
        assert da_z1.unit == da_interp.unit
        assert len(da_interp) == 2

        da_z12 = self.cosmo.angular_diameter_distance([z1, z2])
        npt.assert_almost_equal(da_z12[0] / da_z1, 1, decimal=3)
        npt.assert_almost_equal(da_z12[1] / da_z2, 1, decimal=3)

    def test_angular_diameter_distance_z1z2(self):
        z1 = 0.3
        z2 = 2.0
        delta_a = self.cosmo.angular_diameter_distance(z1, z2)
        delta_a_interp = self.cosmo_interp.angular_diameter_distance_z1z2(z1, z2)
        npt.assert_almost_equal(delta_a_interp / delta_a, 1, decimal=3)
        assert delta_a.unit == delta_a_interp.unit

        delta_a = self.cosmo_ok.angular_diameter_distance(z1, z2)
        delta_a_interp = self.cosmo_interp_ok.angular_diameter_distance_z1z2(
            z1=z1, z2=z2
        )
        npt.assert_almost_equal(delta_a_interp / delta_a, 1, decimal=3)
        assert delta_a.unit == delta_a_interp.unit

        delta_a_interp = self.cosmo_ok_input.angular_diameter_distance_z1z2(
            z1=z1, z2=z2
        )
        print(delta_a_interp, "test delta_a_interp")
        print(delta_a, "test delta_a")
        npt.assert_almost_equal(delta_a_interp / delta_a, 1, decimal=3)
        assert delta_a.unit == delta_a_interp.unit

    def test_efunc_H_and_comoving_distance(self):
        z_arr = np.array([0.0, 0.5, 1.5, 2.5])
        assert self.cosmo_interp.H0 == self.cosmo.H0
        npt.assert_allclose(
            self.cosmo_interp.efunc(0.8), self.cosmo.efunc(0.8), rtol=1e-4
        )
        npt.assert_allclose(
            self.cosmo_interp.efunc(z_arr), self.cosmo.efunc(z_arr), rtol=1e-4
        )
        npt.assert_allclose(
            self.cosmo_interp.H(0).value, self.cosmo.H(0).value, rtol=1e-6
        )
        npt.assert_allclose(
            self.cosmo_interp.H(z_arr).value, self.cosmo.H(z_arr).value, rtol=1e-4
        )
        assert self.cosmo_interp.H(0).unit == self.cosmo.H(0).unit

        dc_interp = self.cosmo_interp.comoving_distance(z_arr)
        dc_ref = self.cosmo.comoving_distance(z_arr)
        npt.assert_allclose(dc_interp.value, dc_ref.value, rtol=1e-3)
        assert dc_interp.unit == dc_ref.unit

        # Out-of-range fallback above z_stop=3
        npt.assert_allclose(
            self.cosmo_interp.efunc(10.0), self.cosmo.efunc(10.0), rtol=1e-6
        )
        npt.assert_allclose(
            self.cosmo_interp.efunc(np.array([10.0, 20.0])),
            self.cosmo.efunc(np.array([10.0, 20.0])),
            rtol=1e-6,
        )
        efunc_mixed = self.cosmo_interp.efunc(np.array([0.5, 10.0]))
        npt.assert_allclose(efunc_mixed[0], self.cosmo_interp.efunc(0.5), rtol=1e-12)
        npt.assert_allclose(efunc_mixed[1], self.cosmo.efunc(10.0), rtol=1e-6)
        npt.assert_allclose(
            self.cosmo_interp.angular_diameter_distance(100.0).value,
            self.cosmo.angular_diameter_distance(100.0).value,
            rtol=1e-6,
        )
        dc_mixed = self.cosmo_interp.comoving_distance(np.array([0.5, 100.0])).value
        npt.assert_allclose(
            dc_mixed[0], self.cosmo_interp.comoving_distance(0.5).value, rtol=1e-12
        )
        npt.assert_allclose(
            dc_mixed[1], self.cosmo.comoving_distance(100.0).value, rtol=1e-6
        )

        # Verify exact fallback is only invoked for out-of-range array elements
        called_with = []

        def tracked_exact(z_out):
            called_with.append(np.asarray(z_out, dtype=float))
            return self.cosmo.efunc(z_out)

        mixed_res = self.cosmo_interp._interp_1d(
            np.array([0.5, 10.0, 1.5, 20.0]),
            self.cosmo_interp._efunc_grid,
            tracked_exact,
        )
        assert len(called_with) == 1
        npt.assert_array_equal(called_with[0], np.array([10.0, 20.0]))
        npt.assert_allclose(
            mixed_res[[0, 2]], self.cosmo_interp.efunc(np.array([0.5, 1.5])), rtol=1e-12
        )
        npt.assert_allclose(
            mixed_res[[1, 3]], self.cosmo.efunc(np.array([10.0, 20.0])), rtol=1e-6
        )

        with pytest.raises(ValueError):
            _ = self.cosmo_ok_input.H0
        with pytest.raises(ValueError):
            self.cosmo_ok_input.efunc(0.5)

    def test_lens_cosmo_and_background_compatibility(self):
        from lenstronomy.Cosmo.background import Background
        from lenstronomy.Cosmo.lens_cosmo import LensCosmo

        bg_ref = Background(cosmo=self.cosmo, interp=False)
        bg_interp = Background(cosmo=self.cosmo, interp=True, z_stop=3, num_interp=200)
        npt.assert_allclose(bg_interp.rho_crit, bg_ref.rho_crit, rtol=1e-6)
        npt.assert_allclose(
            bg_interp.rho_crit_z(0.5), bg_ref.rho_crit_z(0.5), rtol=1e-4
        )

        lc_ref = LensCosmo(z_lens=0.5, z_source=1.5, cosmo=self.cosmo)
        lc_interp = LensCosmo(z_lens=0.5, z_source=1.5, cosmo=self.cosmo_interp)
        npt.assert_allclose(lc_interp.h, lc_ref.h, rtol=1e-6)
        npt.assert_allclose(lc_interp.sigma_crit, lc_ref.sigma_crit, rtol=1e-3)
        rs_i, alpha_i = lc_interp.nfw_physical2angle(M=1e13, c=5.0)
        rs_r, alpha_r = lc_ref.nfw_physical2angle(M=1e13, c=5.0)
        npt.assert_allclose(rs_i, rs_r, rtol=1e-3)
        npt.assert_allclose(alpha_i, alpha_r, rtol=1e-3)


if __name__ == "__main__":
    pytest.main()
