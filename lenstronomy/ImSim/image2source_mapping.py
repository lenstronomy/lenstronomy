import numpy as np
from lenstronomy.Cosmo.background import Background
from lenstronomy.ImSim.multiplane_organizer import MultiPlaneOrganizer
from lenstronomy.Util.cosmo_util import get_astropy_cosmology

__all__ = ["Image2SourceMapping"]


class Image2SourceMapping(object):
    """This class handles multiple source planes and performs the computation of
    predicted surface brightness at given image positions. The class is enable to deal
    with an arbitrary number of different source planes. There are two different
    settings:

    Single lens plane modelling:
    In case of a single deflector, lenstronomy models the reduced deflection angles
    (matched to the source plane in single source plane mode). Each source light model can be added a number
    (scale_factor) that rescales the reduced deflection angle to the specific source plane.

    Multiple lens plane modelling:
    The multi-plane lens modelling requires the assumption of a cosmology and the redshifts of the multiple lens and
    source planes. The backwards ray-tracing is performed and stopped at the different source plane redshift to compute
    the mapping between source to image plane.
    """

    def __init__(self, lens_model, source_model):
        """

        :param lens_model: LensModel() class instance
        :param source_model: LightModel() class instance.
         The lightModel includes:

         - source_scale_factor_list: list of floats corresponding to the rescaled deflection angles to the specific source components. None indicates that the list will be set to 1, meaning a single source plane model (in single lens plane mode).
         - source_redshift_list: list of redshifts of the light components (in multi lens plane mode)
        """
        self._light_model = source_model
        self._lens_model = lens_model
        light_model_list = source_model.profile_type_list
        self._multi_lens_plane = lens_model.multi_plane
        self._distance_ratio_sampling = False
        self._cosmology_sampling = False

        # sort out source redshifts in the multi-lens-plane case
        if self._multi_lens_plane:
            if source_model.redshift_list is None:
                self._source_redshift_list = [
                    self._lens_model.z_source for _ in light_model_list
                ]
            else:
                self._source_redshift_list = source_model.redshift_list
            self._lens_redshift_list = self._lens_model.redshift_list

            if self._lens_model.lens_model.cosmology_sampling:
                self._cosmology_sampling = True

            if self._lens_model.lens_model.distance_ratio_sampling:
                self._distance_ratio_sampling = True
                self._joint_unique_redshift_list = list(
                    set(
                        list(self._source_redshift_list)
                        + list(self._lens_redshift_list)
                    )
                )

        else:
            # not an attribute of the LensModel of JAXtronomy
            self._cosmology_sampling = getattr(lens_model, "cosmology_sampling", False)

        self._deflection_scaling_list = source_model.deflection_scaling_list
        self._multi_source_plane = True

        if self._multi_lens_plane is True:
            if self._deflection_scaling_list is not None:
                raise ValueError(
                    "deflection scaling for different source planes not possible in combination of "
                    "multi-lens plane modeling. You have to specify the redshifts of the sources instead."
                )

            self._bkg_cosmo = Background(lens_model.cosmo)

            if len(self._source_redshift_list) != len(light_model_list):
                raise ValueError(
                    "length of redshift_list must correspond to length of light_model_list"
                )

            if len(self._source_redshift_list) > 0:
                if np.max(self._source_redshift_list) > self._lens_model.z_source:
                    raise ValueError(
                        "redshift of source_redshift_list have to be smaller or equal to "
                        "the one specified in the lens model."
                    )

            # turn off multi source plane if all sources are at the redshift of the lens model
            if set(self._source_redshift_list) == {self._lens_model.z_source}:
                self._multi_source_plane = False
                self._sorted_source_redshift_index = [0]
            else:
                self._sorted_source_redshift_index = self._index_ordering(
                    self._source_redshift_list
                )
                self._T0z_list = []
                self._T_ij_start_list = []
                self._T_ij_end_list = []
                self.set_T_ij_arrays()
        else:
            if self._deflection_scaling_list is None:
                self._multi_source_plane = False
            elif len(self._deflection_scaling_list) != len(light_model_list):
                raise ValueError(
                    "length of scale_factor_list must correspond to length of light_model_list!"
                )

        if self._distance_ratio_sampling:
            # if self._multi_source_plane is False:
            #     self._source_redshift_list = [self._lens_model.z_source]
            #     self._sorted_source_redshift_index = [0]

            self.multi_plane_organizer = MultiPlaneOrganizer(
                self._lens_redshift_list,
                self._source_redshift_list,
                self._lens_model.lens_model.multi_plane_base.sorted_redshift_index,
                self._sorted_source_redshift_index,
                self._lens_model.lens_model.z_lens_convention,
                self._lens_model.lens_model.z_source_convention,
                self._bkg_cosmo,
            )

    def set_T_ij_arrays(self):
        """Sets the transverse distance arrays for the multi-lens-plane case."""
        self._T0z_list = []

        for z_stop in self._source_redshift_list:
            self._T0z_list.append(self._bkg_cosmo.T_xy(0, z_stop))

        z_start = 0
        self._T_ij_start_list = []
        self._T_ij_end_list = []

        for i, index_source in enumerate(self._sorted_source_redshift_index):
            z_stop = self._source_redshift_list[index_source]

            (
                T_ij_start,
                T_ij_end,
            ) = self._lens_model.lens_model.transverse_distance_start_stop(
                z_start, z_stop, include_z_start=False
            )

            self._T_ij_start_list.append(T_ij_start)
            self._T_ij_end_list.append(T_ij_end)
            z_start = z_stop

    def set_background_cosmo(self, cosmo):
        """Sets the cosmology for the multi-lens-plane case."""
        self._lens_model.cosmo = cosmo
        self._lens_model.lens_model.set_background_cosmo(cosmo)
        self._bkg_cosmo.cosmo = cosmo
        self.set_T_ij_arrays()

    @property
    def T_ij_start_list(self):
        """List of transverse distances from the observer to the start of the source
        plane."""
        return self._T_ij_start_list

    @T_ij_start_list.setter
    def T_ij_start_list(self, T_ij_start_list):
        """List of transverse distances from the observer to the start of the source
        plane."""
        self._T_ij_start_list = T_ij_start_list

    @property
    def T_ij_end_list(self):
        """List of transverse distances from the observer to the end of the source
        plane."""
        return self._T_ij_end_list

    @T_ij_end_list.setter
    def T_ij_end_list(self, T_ij_end_list):
        """List of transverse distances from the observer to the end of the source
        plane."""
        self._T_ij_end_list = T_ij_end_list

    @property
    def T0z_list(self):
        """List of transverse distances from the observer to the source planes (in the
        order of the source redshift list)."""
        return self._T0z_list

    @T0z_list.setter
    def T0z_list(self, T0z_list):
        self._T0z_list = T0z_list

    def image2source(self, x, y, kwargs_lens, index_source, kwargs_special=None):
        """
        mapping of image plane to source plane coordinates
        WARNING: for multi lens plane computations and multi source planes, this computation can be slow and should be
        used as rarely as possible.

        :param x: image plane coordinate (angle)
        :param y: image plane coordinate (angle)
        :param kwargs_lens: lens model kwargs list
        :param index_source: int, index of source model
        :return: source plane coordinate corresponding to the source model of index index_source
        """
        self.update_distances(kwargs_special)

        if self._multi_source_plane is False:
            x_source, y_source = self._lens_model.ray_shooting(x, y, kwargs_lens)
        else:
            if self._multi_lens_plane is False:
                x_alpha, y_alpha = self._lens_model.alpha(x, y, kwargs_lens)
                scale_factor = self._deflection_scaling_list[index_source]
                x_source = x - x_alpha * scale_factor
                y_source = y - y_alpha * scale_factor
            else:
                # trace through the source planes in redshift order up to this source, with
                # the same distances as image_flux_joint()
                alpha_x, alpha_y = x, y
                x_source, y_source = np.zeros_like(x), np.zeros_like(y)
                z_start, T_z_start = 0, 0
                for i, index in enumerate(self._sorted_source_redshift_index):
                    z_stop = self._source_redshift_list[index]
                    if z_stop > z_start:
                        (
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                        ) = self._lens_model.lens_model.ray_shooting_partial(
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                            z_start,
                            z_stop,
                            kwargs_lens,
                            include_z_start=False,
                            T_ij_start=self._T_ij_start_list[i],
                            T_ij_end=self._T_ij_end_list[i],
                            T_z_start=T_z_start,
                            T_z_stop=self._T0z_list[index],
                        )
                        z_start, T_z_start = z_stop, self._T0z_list[index]
                    if index == index_source:
                        break

        return x_source, y_source

    def update_distances(self, kwargs_special):
        """Updates the distances if distance_ratio_sampling or cosmology_sampling is
        True.

        :param kwargs_special: keyword arguments of the sampled distance ratios or
            cosmology. In single-lens-plane mode, None keeps the current cosmology.
        """
        if self._distance_ratio_sampling:
            self.multi_plane_organizer.update_lens_T_lists(
                self._lens_model, kwargs_special
            )
            self.multi_plane_organizer.update_source_mapping_T_lists(
                self, kwargs_special
            )

        if self._cosmology_sampling:
            if self._multi_lens_plane:
                cosmo = get_astropy_cosmology(
                    self._lens_model.lens_model.cosmology_model, kwargs_special
                )
                self.set_background_cosmo(cosmo)
            elif kwargs_special is not None:
                # changes the scaling of the deflection angles to the source redshift
                cosmo = get_astropy_cosmology(
                    self._lens_model.cosmology_model, kwargs_special
                )
                self._lens_model.update_cosmology(cosmo)

    def image_flux_joint(
        self, x, y, kwargs_lens, kwargs_source, kwargs_special=None, k=None
    ):
        """Computes the surface brightness of all light components at image position (x,
        y)

        :param x: coordinate in image plane
        :param y: coordinate in image plane
        :param kwargs_lens: lens model kwargs list
        :param kwargs_source: source model kwargs list
        :param k: None or int or list of int for partial evaluation of light models
        :return: surface brightness of all joint light components at image position (x,
            y)
        """
        self.update_distances(kwargs_special)

        if self._multi_source_plane is False:
            x_source, y_source = self._lens_model.ray_shooting(x, y, kwargs_lens)
            return self._light_model.surface_brightness(
                x_source, y_source, kwargs_source, k=k
            )
        else:
            flux = np.zeros_like(x)
            if self._multi_lens_plane is False:
                x_alpha, y_alpha = self._lens_model.alpha(x, y, kwargs_lens)
                for i in range(len(self._deflection_scaling_list)):
                    scale_factor = self._deflection_scaling_list[i]
                    x_source = x - x_alpha * scale_factor
                    y_source = y - y_alpha * scale_factor
                    if k is None or k == i:
                        flux += self._light_model.surface_brightness(
                            x_source, y_source, kwargs_source, k=i
                        )
            else:
                alpha_x, alpha_y = x, y
                x_source, y_source = np.zeros_like(x), np.zeros_like(y)
                z_start, T_z_start = 0, 0
                for i, index_source in enumerate(self._sorted_source_redshift_index):
                    z_stop = self._source_redshift_list[index_source]
                    if z_stop > z_start:
                        T_ij_start = self._T_ij_start_list[i]
                        T_ij_end = self._T_ij_end_list[i]

                        (
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                        ) = self._lens_model.lens_model.ray_shooting_partial(
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                            z_start,
                            z_stop,
                            kwargs_lens,
                            include_z_start=False,
                            T_ij_start=T_ij_start,
                            T_ij_end=T_ij_end,
                            T_z_start=T_z_start,
                            T_z_stop=self._T0z_list[index_source],
                        )

                    if k is None or k == index_source:
                        flux += self._light_model.surface_brightness(
                            x_source, y_source, kwargs_source, k=index_source
                        )
                    z_start, T_z_start = z_stop, self._T0z_list[index_source]
            return flux

    def image_flux_split(self, x, y, kwargs_lens, kwargs_source, kwargs_special=None):
        """Computes the surface brightness of all light components at image position (x,
        y)

        :param x: coordinate in image plane
        :param y: coordinate in image plane
        :param kwargs_lens: lens model kwargs list
        :param kwargs_source: source model kwargs list
        :return: list of responses of every single basis component with default
            amplitude amp=1, in the same order as the light_model_list
        """
        self.update_distances(kwargs_special)

        if self._multi_source_plane is False:
            x_source, y_source = self._lens_model.ray_shooting(x, y, kwargs_lens)
            return self._light_model.functions_split(x_source, y_source, kwargs_source)
        else:
            response = []
            n = 0
            if self._multi_lens_plane is False:
                x_alpha, y_alpha = self._lens_model.alpha(x, y, kwargs_lens)
                for i in range(len(self._deflection_scaling_list)):
                    scale_factor = self._deflection_scaling_list[i]
                    x_source = x - x_alpha * scale_factor
                    y_source = y - y_alpha * scale_factor
                    response_i, n_i = self._light_model.functions_split(
                        x_source, y_source, kwargs_source, k=i
                    )
                    response += response_i
                    n += n_i
            else:
                n_i_list = []
                alpha_x, alpha_y = x, y
                x_source, y_source = np.zeros_like(x), np.zeros_like(y)
                z_start, T_z_start = 0, 0
                for i, index_source in enumerate(self._sorted_source_redshift_index):
                    z_stop = self._source_redshift_list[index_source]
                    if z_stop > z_start:
                        T_ij_start = self._T_ij_start_list[i]
                        T_ij_end = self._T_ij_end_list[i]

                        (
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                        ) = self._lens_model.lens_model.ray_shooting_partial(
                            x_source,
                            y_source,
                            alpha_x,
                            alpha_y,
                            z_start,
                            z_stop,
                            kwargs_lens,
                            include_z_start=False,
                            T_ij_start=T_ij_start,
                            T_ij_end=T_ij_end,
                            T_z_start=T_z_start,
                            T_z_stop=self._T0z_list[index_source],
                        )

                    response_i, n_i = self._light_model.functions_split(
                        x_source, y_source, kwargs_source, k=index_source
                    )

                    n_i_list.append(n_i)
                    response += response_i
                    n += n_i
                    z_start, T_z_start = z_stop, self._T0z_list[index_source]
                n_list = self._light_model.num_param_linear_list(kwargs_source)
                response = self._re_order_split(response, n_list)

            return response, n

    @staticmethod
    def _index_ordering(redshift_list):
        """Orders the redshifts in ascending order.

        :param redshift_list: list of redshifts
        :return: indexes in ascending order to be evaluated (from z=0 to z=z_source)
        """
        redshift_list = np.array(redshift_list)
        sort_index = np.argsort(redshift_list)
        return sort_index

    def _re_order_split(self, response, n_list):
        """Reshuffles the response array in order of the function definition.

        :param response: splitted functions in order of redshifts
        :param n_list: list of number of response vectors per model in order of the
            model list (not redshift ordered)
        :return: reshuffled array in order of the function definition
        """
        counter_regular = 0
        n_sum_list_regular = []

        for i in range(len(self._source_redshift_list)):
            n_sum_list_regular += [counter_regular]
            counter_regular += n_list[i]

        reshuffled = np.zeros_like(response)
        n_sum_sorted = 0
        for i, index in enumerate(self._sorted_source_redshift_index):
            n_i = n_list[index]
            n_sum = n_sum_list_regular[index]
            reshuffled[n_sum : n_sum + n_i] = response[
                n_sum_sorted : n_sum_sorted + n_i
            ]
            n_sum_sorted += n_i
        return reshuffled
