import numpy as np
import scipy
from lenstronomy.Util import util
from lenstronomy.Util import mask_util as mask_util
import lenstronomy.Util.multi_gauss_expansion as mge
from lenstronomy.Util import analysis_util
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
import lenstronomy.Util.constants as const

__all__ = ["LensProfileAnalysis"]


class LensProfileAnalysis(object):
    """Class with analysis routines to compute derived properties of the lens model."""

    def __init__(self, lens_model):
        """

        :param lens_model: LensModel instance
        """
        self._lens_model = lens_model

    def effective_einstein_radius_grid(
        self,
        kwargs_lens,
        center_x=None,
        center_y=None,
        model_bool_list=None,
        grid_num=200,
        grid_spacing=0.05,
        get_precision=False,
        verbose=True,
    ):
        """Computes the radius with mean convergence=1 on a grid.

        :param kwargs_lens: list of lens model keyword arguments
        :param center_x: position of the center (if not set, is attempting to find it from the parameters kwargs_lens)
        :param center_y: position of the center (if not set, is attempting to find it from the parameters kwargs_lens)
        :param model_bool_list: list of booleans indicating the addition (=True) of a model component in computing the
         Einstein radius
        :param grid_num: integer, number of grid points to numerically evaluate the convergence and estimate the
         Einstein radius
        :param grid_spacing: spacing in angular units of the grid
        :param get_precision: If `True`, return the precision of estimated Einstein radius
        :param verbose: if True, indicates warning when Einstein radius can not be computed
        :type verbose: bool
        :return: estimate of the Einstein radius
        """
        center_x, center_y = analysis_util.profile_center(
            kwargs_lens, center_x, center_y
        )

        x_grid, y_grid = util.make_grid(num_pix=grid_num, delta_pix=grid_spacing)
        x_grid += center_x
        y_grid += center_y
        kappa = self._lens_model.kappa(x_grid, y_grid, kwargs_lens, k=model_bool_list)
        if self._lens_model.lens_model_list[0] in ["INTERPOL", "INTERPOL_SCALED"]:
            center_x = x_grid[kappa == np.max(kappa)][0]
            center_y = y_grid[kappa == np.max(kappa)][0]

        return einstein_radius_from_grid(
            kappa,
            x_grid,
            y_grid,
            grid_spacing,
            grid_num,
            center_x=center_x,
            center_y=center_y,
            get_precision=get_precision,
            verbose=verbose,
        )

    def effective_einstein_radius(
        self, kwargs_lens, r_min=1e-3, r_max=1e1, num_points=30, spherical_model=False
    ):
        """Numerical estimate of the Einstein radius.

        When ``spherical_model=True``, uses the exact 2D Gauss law relation
        :math:`\\bar{\\kappa}(r) = \\alpha_r(r) / r` averaged along two orthogonal axes
        (which cancels external shear and avoids numerical integration of the
        convergence). When ``spherical_model=False``, integrates the azimuthally
        averaged radial convergence profile.

        :param kwargs_lens: list of lens model keyword arguments
        :param r_min: minimum radius of the radial grid
        :param r_max: maximum radius of the radial grid (should be larger than Einstein
            radius)
        :param num_points: number of radial points in log spacing
        :param spherical_model: if True, assumes the model is spherical and uses the
            radial deflection angle directly (faster and avoids convergence integration)
        :return: estimate of the Einstein radius
        """
        r_array = np.geomspace(r_min, r_max, num_points)
        if spherical_model is True:
            center_x, center_y = analysis_util.profile_center(
                kwargs_lens, center_x=None, center_y=None
            )
            zeros = np.zeros_like(r_array)
            x = np.concatenate(
                [
                    center_x + r_array,
                    center_x - r_array,
                    center_x + zeros,
                    center_x + zeros,
                ]
            )
            y = np.concatenate(
                [
                    center_y + zeros,
                    center_y + zeros,
                    center_y + r_array,
                    center_y - r_array,
                ]
            )
            alpha_x, alpha_y = self._lens_model.alpha(x, y, kwargs_lens)
            n = num_points
            kappa_average = (
                0.25
                * (
                    (alpha_x[:n] - alpha_x[n : 2 * n])
                    + (alpha_y[2 * n : 3 * n] - alpha_y[3 * n :])
                )
                / r_array
            )
            return self._solve_einstein_radius(r_array, kappa_average)

        # Define the integrand function for the 1D numerical integration: this is the surface mass density
        # kappa at a given radius r, multiplied by 2*pi*r to account for the circular geometry.
        kappa_r = self.radial_lens_profile(
            r_array,
            kwargs_lens,
            center_x=None,
            center_y=None,
            num_azimuthal_points=20,
        )

        return self.effective_einstein_radius_from_radial_profile(r_array, kappa_r)

    @staticmethod
    def _solve_einstein_radius(r_array, kappa_average):
        """Solve for the Einstein radius where the mean enclosed convergence equals 1.

        Finds the outermost radial interval where ``kappa_average`` drops from ``>= 1``
        to ``< 1`` and solves :math:`\\log_{10}(\\bar{\\kappa}(r)) = 0` linearly in
        log-log space (replacing the inverse ``interp1d`` lookup used previously).

        :param r_array: sorted 1D array of positive radii
        :param kappa_average: 1D array of mean convergence within each radius
        :return: estimated Einstein radius, or ``np.nan`` if no crossing occurs
        """
        kappa_average = np.maximum(np.asarray(kappa_average, dtype=float), 1e-100)
        above = kappa_average >= 1.0
        crossings = np.flatnonzero(above[:-1] & ~above[1:])
        if len(crossings) == 0:
            return np.nan
        i = crossings[-1]
        log_r0, log_r1 = np.log10(r_array[i]), np.log10(r_array[i + 1])
        log_k0, log_k1 = np.log10(kappa_average[i]), np.log10(kappa_average[i + 1])
        log_re = log_r0 - log_k0 * (log_r1 - log_r0) / (log_k1 - log_k0)
        return float(10.0**log_re)

    @staticmethod
    def effective_einstein_radius_from_radial_profile(r_array, kappa_r):
        """Numerical estimate of the Einstein radius with integral approximation of
        radial convergence profile.

        :param r_array: radius at which convergence is measured
        :param kappa_r: convergence array measured at r_array
        :return: estimate of the Einstein radius
        """
        r_array = np.asarray(r_array, dtype=float)
        r_min = r_array.min()
        r_max = r_array.max()
        num_points = len(r_array)
        kappa_r = np.maximum(np.asarray(kappa_r, dtype=float), 1e-100)

        # here we make a finer grid interpolation in log-log space
        r_array_fine = np.geomspace(r_min, r_max, 10 * num_points)
        log_r_fine = np.log10(r_array_fine)
        kappa_r = 10.0 ** np.interp(log_r_fine, np.log10(r_array), np.log10(kappa_r))

        # we perform the integral in logarithmic steps of the convergence
        kappa_r_ = (kappa_r[1:] + kappa_r[:-1]) / 2
        r_array_ = (r_array_fine[1:] + r_array_fine[:-1]) / 2
        dlog_r = (log_r_fine[2] - log_r_fine[1]) * np.log(10)
        # add the mass within the innermost bin and assume it's constant
        kappa_innermost = kappa_r[0] * np.pi * r_array_fine[0] ** 2

        # the first part is the logarithmic integrand, the second part the circle integrand
        kappa_slice = kappa_r_ * dlog_r * r_array_ * (2 * np.pi * r_array_)
        kappa_slice = np.append(kappa_innermost, kappa_slice)

        kappa_cdf = np.cumsum(kappa_slice)
        # calculate average convergence at radius
        kappa_average = kappa_cdf / (np.pi * r_array_fine**2)

        return LensProfileAnalysis._solve_einstein_radius(r_array_fine, kappa_average)

    def local_lensing_effect(
        self, kwargs_lens, ra_pos=0, dec_pos=0, model_list_bool=None
    ):
        """Computes deflection, shear and convergence at (ra_pos,dec_pos) for those part
        of the lens model not included in the main deflector.

        :param kwargs_lens: lens model keyword argument list
        :param ra_pos: RA position where to compute the external effect
        :param dec_pos: DEC position where to compute the external effect
        :param model_list_bool: boolean list indicating which models effect to be added
            to the estimate
        :return: alpha_x, alpha_y, kappa, shear1, shear2
        """
        f_x, f_y = self._lens_model.alpha(
            ra_pos, dec_pos, kwargs_lens, k=model_list_bool
        )
        f_xx, f_xy, f_yx, f_yy = self._lens_model.hessian(
            ra_pos, dec_pos, kwargs_lens, k=model_list_bool
        )
        kappa = (f_xx + f_yy) / 2.0
        shear1 = 1.0 / 2 * (f_xx - f_yy)
        shear2 = f_xy
        return f_x, f_y, kappa, shear1, shear2

    def profile_slope(
        self,
        kwargs_lens,
        radius,
        center_x=None,
        center_y=None,
        model_list_bool=None,
        num_points=10,
        alpha_differentials=True,
    ):
        """Computes the logarithmic power-law slope of a profile.

        ATTENTION: this is not an observable!

        :param kwargs_lens: lens model keyword argument list
        :param radius: radius from the center where to compute the logarithmic slope
            (angular units
        :param center_x: center of profile from where to compute the slope
        :param center_y: center of profile from where to compute the slope
        :param model_list_bool: bool list, indicate which part of the model to consider
        :param num_points: number of estimates around the Einstein radius
        :param alpha_differentials: if True, uses the deflection angle differentials,
            else the convergence differentials
        :type alpha_differentials: bool
        :return: logarithmic power-law slope
        """
        center_x, center_y = analysis_util.profile_center(
            kwargs_lens, center_x, center_y
        )
        x, y = util.points_on_circle(radius, num_points, connect_ends=False)
        dr = 0.01
        x_dr, y_dr = util.points_on_circle(radius + dr, num_points, connect_ends=False)

        if alpha_differentials:
            alpha_E_x_i, alpha_E_y_i = self._lens_model.alpha(
                center_x + x, center_y + y, kwargs_lens, k=model_list_bool
            )
            alpha_E_r = np.sqrt(alpha_E_x_i**2 + alpha_E_y_i**2)
            alpha_E_dr_x_i, alpha_E_dr_y_i = self._lens_model.alpha(
                center_x + x_dr, center_y + y_dr, kwargs_lens, k=model_list_bool
            )
            alpha_E_dr = np.sqrt(alpha_E_dr_x_i**2 + alpha_E_dr_y_i**2)
            slope = np.mean(
                np.log(alpha_E_dr / alpha_E_r) / np.log((radius + dr) / radius)
            )
            gamma = -slope + 2
        else:
            kappa = self._lens_model.kappa(
                center_x + x, center_y + y, kwargs_lens, k=model_list_bool
            )
            kappa_dr = self._lens_model.kappa(
                center_x + x_dr, center_y + y_dr, kwargs_lens, k=model_list_bool
            )
            slope = np.mean(np.log(kappa_dr / kappa) / np.log((radius + dr) / radius))
            gamma = -slope + 1
        return gamma

    def mst_invariant_differential(
        self,
        kwargs_lens,
        radius,
        center_x=None,
        center_y=None,
        model_list_bool=None,
        num_points=10,
    ):
        """Average of the radial stretch differential in radial direction, divided by
        the radial stretch factor.

        .. math::
            \\xi = \\frac{\\partial \\lambda_{\\rm rad}}{\\partial r} \\frac{1}{\\lambda_{\\rm rad}}

        This quantity is invariant under the MST.
        The specific definition is provided by Birrer 2021. Equivalent (proportional) definitions are provided by e.g.
        Kochanek 2020, Sonnenfeld 2018.

        :param kwargs_lens: lens model keyword argument list
        :param radius: radius from the center where to compute the MST invariant differential
        :param center_x: center position
        :param center_y: center position
        :param model_list_bool: indicate which part of the model to consider
        :param num_points: number of estimates around the radius
        :return: xi
        """
        center_x, center_y = analysis_util.profile_center(
            kwargs_lens, center_x, center_y
        )
        x, y = util.points_on_circle(radius, num_points, connect_ends=False)
        ext = LensModelExtensions(lensModel=self._lens_model)
        (
            lambda_rad,
            lambda_tan,
            orientation_angle,
            dlambda_tan_dtan,
            dlambda_tan_drad,
            dlambda_rad_drad,
            dlambda_rad_dtan,
            dphi_tan_dtan,
            dphi_tan_drad,
            dphi_rad_drad,
            dphi_rad_dtan,
        ) = ext.radial_tangential_differentials(
            center_x + x,
            center_y + y,
            kwargs_lens,
            center_x=center_x,
            center_y=center_y,
        )
        xi = np.mean(dlambda_rad_drad / lambda_rad)
        return xi

    def radial_lens_profile(
        self,
        r_list,
        kwargs_lens,
        center_x=None,
        center_y=None,
        model_bool_list=None,
        num_azimuthal_points=20,
    ):
        """

        :param r_list: list of radii to compute the spherically averaged lens light profile
        :param center_x: center of the profile
        :param center_y: center of the profile
        :param kwargs_lens: lens parameter keyword argument list
        :param model_bool_list: bool list or None, indicating which profiles to sum over
        :param num_azimuthal_points: number of points equally spaced azimuthally to create an average
        :type num_azimuthal_points: int
        :return: flux amplitudes at r_list radii azimuthally averaged
        """
        center_x, center_y = analysis_util.profile_center(
            kwargs_lens, center_x, center_y
        )

        r_list = np.array(r_list)
        r = (np.ones((num_azimuthal_points, len(r_list))) * r_list).T

        cos_angle, sin_angle = util.points_on_circle(
            1, num_points=num_azimuthal_points, connect_ends=False
        )
        x = (r * cos_angle).flatten()
        y = (r * sin_angle).flatten()

        f_r = self._lens_model.kappa(
            x + center_x, y + center_y, kwargs=kwargs_lens, k=model_bool_list
        )
        f_r = f_r.reshape((len(r_list), num_azimuthal_points))
        kappa_list = np.average(f_r, axis=1)

        return kappa_list.tolist()

    def multi_gaussian_lens(
        self, kwargs_lens, center_x=None, center_y=None, model_bool_list=None, n_comp=20
    ):
        """Multi-gaussian lens model in convergence space.

        :param kwargs_lens:
        :param n_comp:
        :return:
        """
        center_x, center_y = analysis_util.profile_center(
            kwargs_lens, center_x, center_y
        )
        theta_E = self.effective_einstein_radius_grid(kwargs_lens)
        r_array = np.logspace(-4, 2, 200) * theta_E
        kappa_s = self.radial_lens_profile(
            r_array,
            kwargs_lens,
            center_x=center_x,
            center_y=center_y,
            model_bool_list=model_bool_list,
        )
        amplitudes, sigmas, norm = mge.mge_1d(r_array, kappa_s, N=n_comp)
        return amplitudes, sigmas, center_x, center_y

    def mass_fraction_within_radius(
        self, kwargs_lens, center_x, center_y, theta_E, num_pix=100
    ):
        """Computes the mean convergence of all the different lens model components
        within a spherical aperture.

        :param kwargs_lens: lens model keyword argument list
        :param center_x: center of the aperture
        :param center_y: center of the aperture
        :param theta_E: radius of aperture
        :return: list of average convergences for all the model components
        """
        x_grid, y_grid = util.make_grid(
            num_pix=num_pix, delta_pix=2.0 * theta_E / num_pix
        )
        x_grid += center_x
        y_grid += center_y
        mask = mask_util.mask_azimuthal(x_grid, y_grid, center_x, center_y, theta_E)
        kappa_list = []
        for i in range(len(kwargs_lens)):
            kappa = self._lens_model.kappa(x_grid, y_grid, kwargs_lens, k=i)
            kappa_mean = np.sum(kappa * mask) / np.sum(mask)
            kappa_list.append(kappa_mean)
        return kappa_list

    def convergence_peak(
        self,
        kwargs_lens,
        model_bool_list=None,
        grid_num=200,
        grid_spacing=0.01,
        center_x_init=0,
        center_y_init=0,
    ):
        """Computes the maximal convergence position on a grid and returns its
        coordinate.

        :param kwargs_lens: lens model keyword argument list
        :param model_bool_list: bool list (optional) to include certain models or not
        :return: center_x, center_y
        """
        x_grid, y_grid = util.make_grid(num_pix=grid_num, delta_pix=grid_spacing)
        x_grid += center_x_init
        y_grid += center_y_init

        kappa = self._lens_model.kappa(x_grid, y_grid, kwargs_lens, k=model_bool_list)

        center_x = x_grid[kappa == np.max(kappa)]
        center_y = y_grid[kappa == np.max(kappa)]
        return center_x, center_y

    def m_delta_crit(self, kwargs_lens, z_lens, z_source, cosmo, delta_crit=200):
        """Calculates the mass enclosed an average of delta_crit above the critical
        background density.

        :param kwargs_lens: list of lens model dictionary
        :param z_lens: redshift of the deflector
        :param z_source: redshift of the source (for lens model conventions)
        :param cosmo: ~astropy.cosmology instance
        :param delta_crit: relative overdensity relative to the critical density of the
            universe
        :return: m(<delta_crit) [M_sol], r(delta_crit) [arcsec]
        """
        from lenstronomy.Cosmo.lens_cosmo import LensCosmo

        lens_cosmo = LensCosmo(cosmo=cosmo, z_lens=z_lens, z_source=z_source)
        # calculate critical density
        rho_crit = lens_cosmo.background.rho_crit_z(z=z_lens)  # value in M_sol/Mpc^3
        # 3d deprojection
        r = np.logspace(-3, 3, 500)
        try:
            m_3d_r = self._lens_model.lens_model.mass_3d(r, kwargs_lens)
        except:
            r_array = np.logspace(-3, 3, 200)
            kappa_s = self.radial_lens_profile(r_array, kwargs_lens)
            amplitudes, sigmas, norm = mge.mge_1d(r_array, kappa_s, N=20)
            from lenstronomy.LensModel.Profiles.multi_gaussian import MultiGaussian

            mult_gauss = MultiGaussian()
            m_3d_r = mult_gauss.mass_3d_lens(R=r, amp=amplitudes, sigma=sigmas)

        m_3d_kg = (
            m_3d_r
            * const.arcsec**2
            * lens_cosmo.dd
            * lens_cosmo.ds
            / lens_cosmo.dds
            * const.Mpc
            * const.c**2
            / (4 * np.pi * const.G)
        )
        # if you want to have physical units of kg, you need to multiply by this factor:
        #    const.arcsec ** 2 * self._cosmo.dd * self._cosmo.ds / self._cosmo.dds *
        #    const.Mpc * const.c ** 2 / (4 * np.pi * const.G)
        mean_density_r = (
            m_3d_kg
            / const.M_sun
            / (4 / 3 * np.pi * (r * const.arcsec * lens_cosmo.dd) ** 3)
        )  # in M_sun / Mpc^3
        delta_crit_r = mean_density_r / rho_crit
        if delta_crit_r[0] < delta_crit:
            Warning(
                "Central density did not exceed %s times critical density." % delta_crit
            )
            return 0, 0
        # invert mean density with radius
        inv_interp = scipy.interpolate.interp1d(delta_crit_r, r)
        try:
            r_delta = inv_interp(delta_crit)
            r_delta_mpc = r_delta * const.arcsec * lens_cosmo.dd
            m_delta_crit = rho_crit * delta_crit * (4 / 3 * np.pi * r_delta_mpc**3)
        except:
            r_delta = np.nan
            m_delta_crit = np.nan
        return m_delta_crit, r_delta


def einstein_radius_from_grid(
    kappa,
    x_grid,
    y_grid,
    grid_spacing,
    grid_num,
    center_x=0,
    center_y=0,
    get_precision=False,
    verbose=True,
):
    """Computes the radius with mean convergence=1.

    :param kappa: convergence calculated on a grid
    :param x_grid: x-value of grid points
    :param y_grid: y-value of grid points
    :param grid_spacing: spacing of grid points
    :param grid_num: number of grid points
    :param center_x: x-center of profile from where to measure circular averaged
        convergence
    :param center_y: y-center of profile from where to measure circular averaged
        convergence
    :param get_precision: if True, returns Einstein radius and expected numerical
        precision
    :param verbose: if True, indicates warning when Einstein radius can not be computed
    :type verbose: bool
    :return: einstein radius
    """
    r_array = np.linspace(start=0, stop=grid_num * grid_spacing / 2.0, num=grid_num * 2)
    inner_most_bin = True
    for r in r_array:
        mask = np.array(
            1 - mask_util.mask_center_2d(center_x, center_y, r, x_grid, y_grid)
        )
        sum_mask = np.sum(mask)
        if sum_mask > 0:
            kappa_mean = np.sum(kappa * mask) / np.sum(mask)
            if inner_most_bin:
                if kappa_mean < 1:
                    Warning(
                        "Central convergence value is subcritical <1 and hence an Einstein radius is ill defined."
                    )
                    if get_precision:
                        return np.nan, 0
                    else:
                        return np.nan
                inner_most_bin = False
            if kappa_mean < 1:
                if get_precision:
                    return r, r_array[1] - r_array[0]
                else:
                    return r
    if verbose:
        Warning(
            "Einstein radius could not be computed (or does not exist) for lens model."
        )
    if get_precision:
        return np.nan, 0
    else:
        return np.nan
