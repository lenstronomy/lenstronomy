import numpy as np
import lenstronomy.Util.param_util as param_util

from lenstronomy.Util.package_util import exporter

export, __all__ = exporter()


@export
class Linear(object):
    """Class for two-dimensional Linear light profile.

    .. math::
        I(r) = {\\rm amp} \\, \\max(1 + k r, 0)

    ``k`` is the slope relative to the central surface brightness ``amp``, in units of
    1/angle. For k < 0 the profile reaches zero at r = -1/k.

    profile name in LightModel module: 'LINEAR'
    """

    def __init__(self):
        self.param_names = ["amp", "k", "center_x", "center_y"]
        self.lower_limit_default = {
            "k": -1000,
            "amp": 0,
            "center_x": -100,
            "center_y": -100,
        }
        self.upper_limit_default = {
            "k": 1000,
            "amp": 100,
            "center_x": 100,
            "center_y": 100,
        }

    def function(self, x, y, amp, k, center_x=0, center_y=0):
        """Surface brightness per angular unit.

        :param x: coordinate on the sky
        :param y: coordinate on the sky
        :param k: slope relative to amp (1/angle), see :class:`Linear`
        :param amp: surface brightness at the center
        :param center_x: center of profile
        :param center_y: center of profile
        :return: surface brightness at (x, y)
        """
        dis = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
        return amp * np.maximum(1 + k * dis, 0)

    def total_flux(self, amp, k, center_x=0, center_y=0):
        """Integrated flux of the profile.

        The flux is only finite for k < 0, where the profile is cut off at r = -1/k.

        :param k: slope relative to amp (1/angle), see :class:`Linear`
        :param amp: surface brightness at the center
        :param center_x: center of profile
        :param center_y: center of profile
        :return: total flux, infinity for k >= 0
        """
        if k >= 0:
            return np.inf
        return np.pi * amp / (3 * k**2)


@export
class LinearEllipse(object):
    """Class for Linear light profile with ellipticity.

    profile name in LightModel module: 'LINEAR_ELLIPSE'
    """

    param_names = ["amp", "k", "e1", "e2", "center_x", "center_y"]
    lower_limit_default = {
        "k": -1000,
        "amp": 0,
        "e1": -0.5,
        "e2": -0.5,
        "center_x": -100,
        "center_y": -100,
    }
    upper_limit_default = {
        "k": 1000,
        "amp": 100,
        "e1": 0.5,
        "e2": 0.5,
        "center_x": 100,
        "center_y": 100,
    }

    def __init__(self):
        self.linear = Linear()

    def function(self, x, y, amp, k, e1, e2, center_x=0, center_y=0):
        """

        :param x: coordinate on the sky
        :param y: coordinate on the sky
        :param k: slope relative to amp (1/angle), see :class:`Linear`
        :param amp: surface brightness at the center
        :param e1: eccentricity modulus
        :param e2: eccentricity modulus
        :param center_x: center of profile
        :param center_y: center of profile
        :return: surface brightness at (x, y)
        """
        x_, y_ = param_util.transform_e1e2_product_average(
            x, y, e1, e2, center_x, center_y
        )
        return self.linear.function(x_, y_, amp, k, center_x=0, center_y=0)

    def total_flux(self, amp, k, e1=None, e2=None, center_x=None, center_y=None):
        """Total integrated flux of profile.

        :param k: slope relative to amp (1/angle), see :class:`Linear`
        :param amp: surface brightness at the center
        :param e1: eccentricity modulus
        :param e2: eccentricity modulus
        :param center_x: center of profile
        :param center_y: center of profile
        :return: total flux
        """
        return self.linear.total_flux(amp, k, center_x, center_y)
