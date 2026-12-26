import numpy as np
from scipy import interpolate
from astropy.cosmology import default_cosmology

__all__ = ["NFWParam"]


class NFWParam(object):
    """Class which contains a halo model parameters dependent on cosmology for NFW
    profile All distances are given in physical units.

    Mass definitions are relative to 200 crit including redshift evolution. The redshift
    evolution is cosmology dependent (dark energy). The H0 dependence is propagated into
    the input and return units.
    """

    rhoc = 2.77536627e11  # critical density [h^2 M_sun Mpc^-3]

    def __init__(self, cosmo=None):
        """

        :param cosmo: astropy.cosmology instance
        :type cosmo: astropy.cosmology
        """
        if cosmo is None:
            cosmo = default_cosmology.get()
        self.cosmo = cosmo

    def rhoc_z(self, z):
        """Compute the critical density of the universe at redshift z in physical units
        [h^2 M_sun Mpc^-3].

        :param z: redshift
        :type z: float
        :return: critical density of the universe at redshift z in physical units [h^2
            M_sun Mpc^-3]
        :rtype: float
        """
        return self.rhoc * (self.cosmo.efunc(z)) ** 2

    @staticmethod
    def M200(rs, rho0, c):
        """Calculation of the mass enclosed r_200 for NFW profile defined as.

        .. math::
            M_{200} = 4 \\pi \\rho_0^{3} r_{\\rm s}^3 \\left(\\log(1+c) - \\frac {c}{1 + c}  \\right)

        :param rs: scale radius
        :type rs: float
        :param rho0: density normalization (characteristic density) in units mass/[distance unit of rs]^3
        :type rho0: float
        :param c: concentration
        :type c: float [4,40]
        :return: M(R_200) mass in units of rho0 * rs^3
        """
        return 4 * np.pi * rho0 * rs**3 * (np.log(1.0 + c) - c / (1.0 + c))

    def r200_M(self, M, z):
        """Computes the radius R_200 crit of a halo of mass M in physical mass M/h.

        :param M: halo mass in M_sun/h
        :type M: float or numpy array
        :param z: redshift
        :type z: float
        :return: radius R_200 in physical Mpc/h
        :rtype: float or numpy array
        """
        return (3 * M / (4 * np.pi * self.rhoc_z(z) * 200)) ** (1.0 / 3.0)

    def M_r200(self, r200, z):
        """

        :param r200: r200 in physical Mpc/h
        :type r200: float
        :param z: redshift
        :type z: float
        :return: M200 in M_sun/h
        :rtype: float
        """
        return self.rhoc_z(z) * 200 * r200**3 * 4 * np.pi / 3.0

    def rho0_c(self, c, z):
        """Computes density normalization as a function of concentration parameter.

        :param c: concentration
        :type c: float [4,40]
        :param z: redshift
        :type z: float
        :return: density normalization in h^2/Mpc^3 (physical)
        :rtype: float
        """
        return 200.0 / 3 * self.rhoc_z(z) * c**3 / (np.log(1.0 + c) - c / (1.0 + c))

    def c_rho0(self, rho0, z):
        """Computes the concentration given density normalization rho_0 in h^2/Mpc^3
        (physical) (inverse of function rho0_c)

        :param rho0: density normalization in h^2/Mpc^3 (physical)
        :type rho0: float
        :param z: redshift
        :type z: float
        :return: concentration parameter c
        :rtype: float
        """
        if not hasattr(self, "_c_rho0_interp"):
            # rho0_c() is proportional to the critical density. In units of the critical
            # density, one interpolation holds for all redshifts.
            c_array = np.geomspace(1e-3, 1e4, 400)
            rho0_array = self.rho0_c(c_array, z) / self.rhoc_z(z)

            self._c_rho0_interp = interpolate.InterpolatedUnivariateSpline(
                rho0_array, c_array, w=None, bbox=[None, None], k=3
            )
        return self._c_rho0_interp(rho0 / self.rhoc_z(z))

    @staticmethod
    def c_M_z(M, z):
        """
        Fitting function of http://moriond.in2p3.fr/J08/proceedings/duffy.pdf for the mass and redshift dependence of
        the concentration parameter

        :param M: halo mass in M_sun/h
        :type M: float or numpy array
        :param z: redshift
        :type z: float >0
        :return: concentration parameter as float
        :rtype: float
        """
        # fitted parameter values
        A = 5.22
        B = -0.072
        C = -0.42
        M_pivot = 2.0 * 10**12
        return A * (M / M_pivot) ** B * (1 + z) ** C

    def nfw_Mz(self, M, z):
        """Returns all needed parameter (in physical units modulo h) to draw the profile
        of the main halo r200 in physical Mpc/h rho_s in  h^2/Mpc^3 (physical) Rs in
        Mpc/h physical c unit less.

        :param M: Mass in physical M_sun/h
        :type M: float
        :param z: redshift
        :type z: float
        :return: r200, rho0, c, Rs
        :rtype: tuple
        """
        c = self.c_M_z(M, z)
        r200 = self.r200_M(M, z)
        rho0 = self.rho0_c(c, z)
        Rs = r200 / c
        return r200, rho0, c, Rs
