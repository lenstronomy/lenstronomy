import numpy as np
from numpy.linalg import inv
from lenstronomy.Util.cosmo_util import get_astropy_cosmology

import warnings

__all__ = ["PositionLikelihood"]


class PositionLikelihood(object):
    """Likelihood of positions of multiply imaged point sources."""

    def __init__(
        self,
        point_source_class,
        image_position_uncertainty=0.005,
        astrometric_likelihood=False,
        image_position_likelihood=False,
        ra_image_list=None,
        dec_image_list=None,
        source_position_likelihood=None,
        source_position_tolerance=None,
        source_position_sigma=0.001,
        force_no_add_image=False,
        restrict_image_number=False,
        max_num_images=None,
        image_position_cov_error=None,
    ):
        """

        :param point_source_class: Instance of PointSource() class
        :param image_position_uncertainty: uncertainty in image position uncertainty (1-sigma Gaussian radially),
            this is applicable for astrometric uncertainties as well as if image positions are provided as data
        :param astrometric_likelihood: bool, if True, evaluates the astrometric uncertainty of the predicted and modeled
            image positions with an offset 'delta_x_image' and 'delta_y_image'
        :param image_position_likelihood: bool, if True, evaluates the likelihood of the model predicted image position
            given the data/measured image positions
        :param ra_image_list: list or RA image positions per model component
        :param dec_image_list: list or DEC image positions per model component
        :param source_position_likelihood: bool, if True, ray-traces image positions back to source plane and evaluates
            relative errors in respect ot the position_uncertainties in the image plane (image_position_uncertainty)
        :param source_position_tolerance: tolerance level (in arc seconds in the source plane) of the different images.
            If set =! None, then the backwards ray tracing is performed on the images and demand on the same position of
            the source is meant to match the requirements, otherwise a punishing likelihood term is introduced
        :type source_position_tolerance: None or float
        :param source_position_sigma: r.m.s. value corresponding to a 1-sigma Gaussian likelihood accepted by the model
            precision in matching the source position transformed from the image plane. Used for
            source_position_likelihood
        :param force_no_add_image: bool, if True, will punish additional images appearing in the frame of the modelled
            image(first calculate them)
        :param restrict_image_number: bool, if True, searches for all appearing images in the frame of the data and
            compares with max_num_images
        :param max_num_images: integer, maximum number of appearing images. Default is the number of  images given in
            the Param() class
        :param image_position_cov_error: optional 2x2 covariance matrix (in RA, DEC
            coordinates) or sequence of 2x2 covariance matrices (one per image for a
            single point-source component, or a per-component sequence of a 2x2 matrix
            or per-image 2x2 matrices). When provided, overrides
            ``image_position_uncertainty`` in ``astrometric_likelihood`` and
            ``image_position_likelihood``.
        """
        self._pointSource = point_source_class
        # TODO replace with public function of ray_shooting
        self._lensModel = point_source_class._lens_model
        point_source_type_list = point_source_class.point_source_type_list

        if source_position_likelihood is None:
            if "LENSED_POSITION" in point_source_type_list:
                source_position_likelihood = True
            else:
                source_position_likelihood = False
        self._astrometric_likelihood = astrometric_likelihood
        self._image_position_sigma = image_position_uncertainty
        self._image_position_cov_error = image_position_cov_error
        self._source_position_sigma = source_position_sigma
        if (
            source_position_tolerance is not None
            and source_position_likelihood is False
        ):
            warnings.warn(
                "source_position_tolerance has been set but source_position_likelihood is False. \n"
                "In order to use the source_position_tolerance, set source_position_likelihood to True"
            )
        self._bound_source_position_tolerance = source_position_tolerance
        self._force_no_add_image = force_no_add_image
        self._restrict_number_images = restrict_image_number
        self._source_position_likelihood = source_position_likelihood
        self._max_num_images = max_num_images
        if max_num_images is None and restrict_image_number is True:
            raise ValueError(
                "max_num_images needs to be provided when restrict_number_images is True!"
            )
        self._image_position_likelihood = image_position_likelihood
        if ra_image_list is None:
            ra_image_list = []
        if dec_image_list is None:
            dec_image_list = []
        self._ra_image_list, self._dec_image_list = ra_image_list, dec_image_list
        if self._image_position_cov_error is not None:
            if len(self._ra_image_list) > 0:
                num_components = len(self._ra_image_list)
                ra_for_validation = self._ra_image_list
            else:
                num_components = max(len(point_source_type_list), 1)
                ra_for_validation = None
            self._image_position_cov_inv = _parse_cov_components(
                self._image_position_cov_error,
                num_components=num_components,
                ra_image_list=ra_for_validation,
            )
        else:
            self._image_position_cov_inv = None

    def logL(self, kwargs_lens, kwargs_ps, kwargs_special, verbose=False):
        """

        :param kwargs_lens: lens model parameter keyword argument list
        :param kwargs_ps: point source model parameter keyword argument list
        :param kwargs_special: special keyword arguments
        :param verbose: bool
        :return: log likelihood of the optional likelihoods being computed
        """
        logL = 0
        if self._lensModel.cosmology_sampling:
            cosmo = get_astropy_cosmology(
                cosmology_model=self._lensModel.cosmology_model,
                param_kwargs=kwargs_special,
            )
            self._lensModel.update_cosmology(cosmo)

        if self._astrometric_likelihood is True:
            if (
                self._image_position_cov_error is not None
                and self._image_position_cov_inv is not None
            ):
                logL_astrometry = _astrometric_logL_from_cov_entry(
                    kwargs_ps, kwargs_special, self._image_position_cov_inv[0]
                )
            else:
                logL_astrometry = self.astrometric_likelihood(
                    kwargs_ps,
                    kwargs_special,
                    self._image_position_sigma,
                    cov_error=self._image_position_cov_error,
                )
            logL += logL_astrometry
            if verbose is True:
                print("Astrometric likelihood = %s" % logL_astrometry)
        if self._force_no_add_image:
            additional_image_bool = self.check_additional_images(kwargs_ps, kwargs_lens)
            if additional_image_bool is True:
                logL -= 10.0**5
                if verbose is True:
                    print(
                        "force no additional image penalty as additional images are found!"
                    )
        if self._restrict_number_images is True:
            ra_image_list, dec_image_list = self._pointSource.image_position(
                kwargs_ps=kwargs_ps, kwargs_lens=kwargs_lens
            )
            if len(ra_image_list[0]) > self._max_num_images:
                logL -= 10.0**5
                if verbose is True:
                    print(
                        "Number of images found %s exceeded the limited number allowed %s"
                        % (len(ra_image_list[0]), self._max_num_images)
                    )
        if self._source_position_likelihood:
            logL_source_pos = self.source_position_likelihood(
                kwargs_lens,
                kwargs_ps,
                self._source_position_sigma,
                hard_bound_rms=self._bound_source_position_tolerance,
                verbose=verbose,
            )
            logL += logL_source_pos
            if verbose is True:
                print("source position likelihood %s" % logL_source_pos)
        if self._image_position_likelihood is True:
            logL_image_pos = self.image_position_likelihood(
                kwargs_ps=kwargs_ps,
                kwargs_lens=kwargs_lens,
                sigma=self._image_position_sigma,
                cov_error=self._image_position_cov_error,
            )
            logL += logL_image_pos
            if verbose is True:
                print("image position likelihood %s" % logL_image_pos)
        return logL

    def check_additional_images(self, kwargs_ps, kwargs_lens):
        """Checks whether additional images have been found and placed in kwargs_ps.

        :param kwargs_ps: point source kwargs
        :param kwargs_lens: lens model keyword arguments
        :return: bool, True if more image positions are found than originally been
            assigned
        """
        ra_image_list, dec_image_list = self._pointSource.image_position(
            kwargs_ps=kwargs_ps,
            kwargs_lens=kwargs_lens,
            additional_images=True,
            width_search_factor=1.5,
        )
        for i in range(len(ra_image_list)):
            if "ra_image" in kwargs_ps[i]:
                if len(ra_image_list[i]) > len(kwargs_ps[i]["ra_image"]):
                    return True
        return False

    @staticmethod
    def astrometric_likelihood(kwargs_ps, kwargs_special, sigma=None, cov_error=None):
        """Evaluates the astrometric uncertainty of the model plotted point sources
        (only available for 'LENSED_POSITION' point source model) and predicted image
        position by the lens model including an astrometric correction term.

        :param kwargs_ps: point source model kwargs list
        :param kwargs_special: kwargs list, should include the astrometric corrections
            'delta_x', 'delta_y'
        :param sigma: 1-sigma Gaussian uncertainty in the astrometry
        :param cov_error: optional 2x2 covariance matrix or sequence of 2x2 covariance
            matrices (one per image) in RA, DEC coordinates. Overrides ``sigma``.
        :return: log likelihood of the astrometirc correction between predicted image
            positions and model placement of the point sources
        """
        # TODO: make it compatible with multiple source instances
        if not len(kwargs_ps) > 0:
            return 0
        if "ra_image" not in kwargs_ps[0]:
            return 0
        if "delta_x_image" in kwargs_special:
            delta_x, delta_y = np.array(kwargs_special["delta_x_image"]), np.array(
                kwargs_special["delta_y_image"]
            )
            if cov_error is None:
                if sigma is None:
                    raise ValueError("Either sigma or cov_error must be provided.")
                dist = (delta_x**2 + delta_y**2) / sigma**2 / 2
                logL = -np.sum(dist)
                if np.isnan(logL) is True:
                    return -(10**15)
                return logL
            cov_entry = _parse_cov_components(cov_error, num_components=1)[0]
            return _astrometric_logL_from_cov_entry(
                kwargs_ps, kwargs_special, cov_entry
            )
        else:
            return 0

    def image_position_likelihood(
        self,
        kwargs_ps,
        kwargs_lens,
        sigma=None,
        cov_error=None,
    ):
        """Computes the likelihood of the model predicted image position relative to
        measured image positions with an astrometric error. This routine requires the
        'ra_image_list' and 'dec_image_list' being declared in the initiation of the
        class.

        :param kwargs_ps: point source keyword argument list
        :param kwargs_lens: lens model keyword argument list
        :param sigma: 1-sigma uncertainty in the measured position of the images
        :param cov_error: optional 2x2 covariance matrix or sequence of 2x2 covariance
            matrices (per image or per component) in RA, DEC coordinates. Overrides
            ``sigma``.
        :return: log likelihood of the model predicted image positions given the
            data/measured image positions.
        """
        if cov_error is None and sigma is None:
            raise ValueError("Either sigma or cov_error must be provided.")
        ra_image_list, dec_image_list = self._pointSource.image_position(
            kwargs_ps=kwargs_ps, kwargs_lens=kwargs_lens, original_position=True
        )
        logL = 0
        num_components = len(ra_image_list)
        use_cached_cov = (
            cov_error is not None
            and self._image_position_cov_inv is not None
            and cov_error is self._image_position_cov_error
            and len(self._image_position_cov_inv) == num_components
        )
        for i in range(
            num_components
        ):  # sum over the images of the different model components
            len_i = min(len(self._ra_image_list[i]), len(ra_image_list[i]))
            if cov_error is None:
                logL += -np.sum(
                    (
                        (ra_image_list[i][:len_i] - self._ra_image_list[i][:len_i]) ** 2
                        + (dec_image_list[i][:len_i] - self._dec_image_list[i][:len_i])
                        ** 2
                    )
                    / sigma**2
                    / 2
                )
            else:
                if use_cached_cov:
                    cov_inv_list = _expand_cov_entry(
                        self._image_position_cov_inv[i],
                        num_images=len(self._ra_image_list[i]),
                        component_idx=i,
                    )
                else:
                    cov_inv_list = _resolve_cov_inverses(
                        cov_error,
                        num_images=len(self._ra_image_list[i]),
                        component_idx=i,
                        num_components=num_components,
                    )
                for j in range(len_i):
                    delta = np.array(
                        [
                            ra_image_list[i][j] - self._ra_image_list[i][j],
                            dec_image_list[i][j] - self._dec_image_list[i][j],
                        ]
                    )
                    logL -= 0.5 * float(delta.T @ cov_inv_list[j] @ delta)
        return logL

    def source_position_likelihood(
        self,
        kwargs_lens,
        kwargs_ps,
        sigma,
        hard_bound_rms=None,
        verbose=False,
    ):
        """Computes a likelihood/punishing factor of how well the source positions of
        multiple images match given the image position and a lens model. The likelihood
        level is computed in respect of a displacement in the image plane and transposed
        through the Hessian into the source plane.

        :param kwargs_lens: lens model keyword argument list
        :param kwargs_ps: point source keyword argument list
        :param sigma: 1-sigma Gaussian uncertainty in the image plane
        :param hard_bound_rms: hard bound deviation between the mapping of the images
            back to the source plane (in source frame)
        :param verbose: bool, if True provides print statements with useful information.
        :return: log likelihood of the model reproducing the correct image positions
            given an image position uncertainty
        """
        if len(kwargs_ps) < 1:
            return 0
        logL = 0
        source_x, source_y = self._pointSource.source_position(kwargs_ps, kwargs_lens)
        redshift_list = self._pointSource._redshift_list

        for k in range(len(kwargs_ps)):
            if (
                "ra_image" in kwargs_ps[k]
                and self._pointSource.point_source_type_list[k] == "LENSED_POSITION"
            ):
                x_image = kwargs_ps[k]["ra_image"]
                y_image = kwargs_ps[k]["dec_image"]
                self._lensModel.change_source_redshift(redshift_list[k])
                # calculating the individual source positions from the image positions
                k_list = self._pointSource.k_list(k)
                for i in range(len(x_image)):
                    if k_list is not None:
                        k_lens = k_list[i]
                    else:
                        k_lens = None
                    x_source_i, y_source_i = self._lensModel.ray_shooting(
                        x_image[i], y_image[i], kwargs_lens, k=k_lens
                    )
                    f_xx, f_xy, f_yx, f_yy = self._lensModel.hessian(
                        x_image[i], y_image[i], kwargs_lens, k=k_lens
                    )
                    A = np.array([[1 - f_xx, -f_xy], [-f_yx, 1 - f_yy]])
                    Sigma_theta = np.array([[1, 0], [0, 1]]) * sigma**2
                    Sigma_beta = image2source_covariance(A, Sigma_theta)
                    delta = np.array(
                        [source_x[k] - x_source_i, source_y[k] - y_source_i]
                    )
                    if hard_bound_rms is not None:
                        if delta[0] ** 2 + delta[1] ** 2 > hard_bound_rms**2:
                            if verbose is True:
                                print(
                                    "Image positions of image %s of model %s do not match to the same source position to the required "
                                    "precision. Achieved: %s, Required: %s."
                                    % (i, k, delta, hard_bound_rms)
                                )
                            logL -= 10**3
                    try:
                        Sigma_inv = inv(Sigma_beta)
                    except:
                        return -(10**15)
                    chi2 = delta.T.dot(Sigma_inv.dot(delta))
                    logL -= chi2 / 2
        return logL

    @property
    def num_data(self):
        """

        :return: integer, number of data points associated with the class instance
        """
        num = 0
        if self._image_position_likelihood is True:
            for i in range(
                len(self._ra_image_list)
            ):  # sum over the images of the different model components
                num += len(self._ra_image_list[i]) * 2
        return num


# Equation (13) in Birrer & Treu 2019, fixed for wrong transposition
def image2source_covariance(A, Sigma_theta):
    """
    computes error covariance in the source plane
    A: lensing Jacobian, A_ij = d beta_i / d theta_j
    Sigma_theta: image plane covariance matrix of uncertainties
    """
    ASigma = np.matmul(A, Sigma_theta)
    return np.matmul(ASigma, A.T)


def _is_sequence_like(obj):
    """Return True if obj is a list, tuple, or ndarray with at least 1 dimension."""
    if isinstance(obj, np.ndarray):
        return obj.ndim >= 1
    return isinstance(obj, (list, tuple))


def _is_matrix_array_like(obj):
    """Return True if obj represents a single 2D array-like matrix."""
    if isinstance(obj, np.ndarray):
        return obj.ndim == 2
    if not isinstance(obj, (list, tuple)):
        return False
    try:
        return np.asarray(obj, dtype=float).ndim == 2
    except (TypeError, ValueError):
        return False


def _invert_cov_matrix(cov):
    """Validate a 2x2 symmetric positive-definite covariance matrix and return its
    inverse."""
    arr = np.asarray(cov, dtype=float)
    if arr.shape != (2, 2):
        raise ValueError(
            "Each covariance matrix must have shape (2, 2), got %s." % (arr.shape,)
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Covariance matrix entries must be finite.")
    if not np.allclose(arr, arr.T, rtol=1e-5, atol=1e-12 * np.max(np.abs(arr))):
        raise ValueError("Covariance matrix must be symmetric.")
    if np.min(np.linalg.eigvalsh(arr)) <= 0:
        raise ValueError("Covariance matrix must be positive definite.")
    return inv(arr)


def _parse_cov_components(cov_error, num_components=1, ra_image_list=None):
    """Validate and invert covariance inputs for all point-source components.

    Returns a list of ``num_components`` tuples ``(mode, value)``, where ``mode`` is
    either ``"single"`` with one 2x2 inverse matrix or ``"list"`` with one 2x2 inverse
    matrix per image.
    """
    if _is_matrix_array_like(cov_error):
        inv_mat = _invert_cov_matrix(cov_error)
        return [("single", inv_mat)] * num_components
    if not _is_sequence_like(cov_error):
        raise ValueError(
            "cov_error must be a (2, 2) covariance matrix or a sequence of them."
        )
    if num_components == 1:
        if len(cov_error) == 1:
            if _is_matrix_array_like(cov_error[0]):
                return [("single", _invert_cov_matrix(cov_error[0]))]
            if _is_sequence_like(cov_error[0]):
                comp_entries = [cov_error[0]]
            else:
                raise ValueError(
                    "Covariance entry for component 0 must be a (2, 2) matrix or "
                    "sequence of them."
                )
        else:
            comp_entries = [cov_error]
    else:
        if len(cov_error) != num_components:
            raise ValueError(
                "Expected %s covariance entries for %s point-source components, got %s."
                % (num_components, num_components, len(cov_error))
            )
        comp_entries = list(cov_error)

    parsed = []
    for i, cov_comp in enumerate(comp_entries):
        if _is_matrix_array_like(cov_comp):
            parsed.append(("single", _invert_cov_matrix(cov_comp)))
        elif _is_sequence_like(cov_comp):
            if ra_image_list is not None and len(ra_image_list) > 0:
                if len(cov_comp) != len(ra_image_list[i]):
                    raise ValueError(
                        "Expected %s covariance matrices for component %s, got %s."
                        % (len(ra_image_list[i]), i, len(cov_comp))
                    )
            elif len(cov_comp) == 0:
                raise ValueError(
                    "Covariance matrix list for component %s cannot be empty." % i
                )
            parsed.append(("list", [_invert_cov_matrix(cov) for cov in cov_comp]))
        else:
            raise ValueError(
                "Covariance entry for component %s must be a (2, 2) matrix or sequence "
                "of them." % i
            )
    return parsed


def _expand_cov_entry(cov_entry, num_images, component_idx=0):
    """Expand a parsed component covariance entry to one inverse matrix per image."""
    mode, value = cov_entry
    if mode == "single":
        return [value] * num_images
    if len(value) != num_images:
        raise ValueError(
            "Expected %s covariance matrices for component %s, got %s."
            % (num_images, component_idx, len(value))
        )
    return value


def _resolve_cov_inverses(cov_error, num_images, component_idx=0, num_components=1):
    """Resolve inverse 2x2 covariance matrices for the images of one point-source
    component."""
    parsed = _parse_cov_components(cov_error, num_components=num_components)
    return _expand_cov_entry(
        parsed[component_idx], num_images=num_images, component_idx=component_idx
    )


def _astrometric_logL_from_cov_entry(kwargs_ps, kwargs_special, cov_entry):
    """Evaluate astrometric log likelihood using a cached component-0 covariance
    entry."""
    if not len(kwargs_ps) > 0:
        return 0
    if "ra_image" not in kwargs_ps[0]:
        return 0
    if "delta_x_image" not in kwargs_special:
        return 0
    delta_x = np.array(kwargs_special["delta_x_image"])
    delta_y = np.array(kwargs_special["delta_y_image"])
    cov_inv_list = _expand_cov_entry(cov_entry, len(delta_x), component_idx=0)
    logL = 0.0
    for j in range(len(delta_x)):
        delta = np.array([delta_x[j], delta_y[j]])
        logL -= 0.5 * float(delta.T @ cov_inv_list[j] @ delta)
    if np.isnan(logL):
        return -(10**15)
    return logL
