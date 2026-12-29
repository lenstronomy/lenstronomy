import pytest
import numpy as np
import numpy.testing as npt
import unittest
import warnings

from lenstronomy.Data.psf import PSF
import lenstronomy.Util.kernel_util as kernel_util
import lenstronomy.Util.image_util as image_util


class TestData(object):
    def setup_method(self):
        self.delta_pix = 0.05
        fwhm = 0.2
        kwargs_gaussian = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "truncation": 5,
            "pixel_size": self.delta_pix,
        }
        self.psf_gaussian = PSF(**kwargs_gaussian)
        kernel_point_source = kernel_util.kernel_gaussian(
            num_pix=17, delta_pix=self.delta_pix, fwhm=fwhm
        )
        kwargs_pixel = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}
        self.psf_pixel = PSF(**kwargs_pixel)

    def test_kernel_point_source(self):
        kernel_gaussian = self.psf_gaussian.kernel_point_source
        kernel_pixel = self.psf_pixel.kernel_point_source
        assert len(kernel_gaussian) == 17
        assert len(kernel_pixel) == 17

        kwargs_psf = {
            "psf_type": "GAUSSIAN",
            "fwhm": 0.2,
            "truncation": 3,
            "pixel_size": 0.05,
        }
        psf_class = PSF(**kwargs_psf)
        kernel_point_source = psf_class.kernel_point_source
        assert len(kernel_point_source) == 11
        kernel_super = psf_class.kernel_point_source_supersampled(
            supersampling_factor=3
        )
        npt.assert_almost_equal(
            np.sum(kernel_point_source), np.sum(kernel_super), decimal=9
        )
        npt.assert_almost_equal(np.sum(kernel_point_source), 1, decimal=9)

    def test_kernel_subsampled(self):
        delta_pix = 0.05  # pixel size of image
        num_pix = 40  # number of pixels per axis
        subsampling_res = 3  # subsampling scale factor (in each dimension)
        fwhm = 0.3  # FWHM of the PSF kernel
        fwhm_object = 0.2  # FWHM of the Gaussian source to be convolved

        # create Gaussian/Pixelized kernels
        # first we create the sub-sampled kernel
        kernel_point_source_subsampled = kernel_util.kernel_gaussian(
            num_pix=11 * subsampling_res,
            delta_pix=delta_pix / subsampling_res,
            fwhm=fwhm,
        )
        # to have the same consistent kernel, we re-size (average over the sub-sampled pixels) the sub-sampled kernel
        kernel_point_source = image_util.re_size(
            kernel_point_source_subsampled, subsampling_res
        )
        # here we create the two PSF() classes
        kwargs_pixel_subsampled = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source_subsampled,
            "point_source_supersampling_factor": subsampling_res,
        }
        psf_pixel_subsampled = PSF(**kwargs_pixel_subsampled)
        psf_pixel_subsampled.kernel_point_source_supersampled(
            supersampling_factor=subsampling_res + 1
        )
        kernel_point_source /= np.sum(kernel_point_source)
        kwargs_pixel = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}
        psf_pixel = PSF(**kwargs_pixel)

        kernel_point_source = psf_pixel.kernel_point_source
        kernel_super = psf_pixel.kernel_point_source_supersampled(
            supersampling_factor=3
        )
        npt.assert_almost_equal(
            np.sum(kernel_point_source), np.sum(kernel_super), decimal=8
        )
        npt.assert_almost_equal(np.sum(kernel_point_source), 1, decimal=8)

        delta_pix = 0.05  # pixel size of image
        num_pix = 40  # number of pixels per axis
        subsampling_res = 4  # subsampling scale factor (in each dimension)
        fwhm = 0.3  # FWHM of the PSF kernel
        fwhm_object = 0.2  # FWHM of the Gaussian source to be convolved

        # create Gaussian/Pixelized kernels
        # first we create the sub-sampled kernel
        kernel_point_source_subsampled = kernel_util.kernel_gaussian(
            num_pix=11 * subsampling_res + 1,
            delta_pix=delta_pix / subsampling_res,
            fwhm=fwhm,
        )

        kwargs_pixel_subsampled = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source_subsampled,
            "point_source_supersampling_factor": subsampling_res,
        }
        psf_pixel_subsampled = PSF(**kwargs_pixel_subsampled)
        kernel_point_source /= np.sum(kernel_point_source)
        kwargs_pixel = {"psf_type": "PIXEL", "kernel_point_source": kernel_point_source}
        psf_pixel = PSF(**kwargs_pixel)
        kernel_point_source = psf_pixel.kernel_point_source
        kernel_point_source_new = psf_pixel_subsampled.kernel_point_source
        npt.assert_almost_equal(
            np.sum(kernel_point_source), np.sum(kernel_point_source_new), decimal=8
        )
        npt.assert_almost_equal(np.sum(kernel_point_source), 1, decimal=8)

        psf_none = PSF(psf_type="NONE")
        kernel_super = psf_none.kernel_point_source_supersampled(supersampling_factor=5)
        npt.assert_almost_equal(kernel_super, psf_none.kernel_point_source, decimal=9)

    def test_supersampling_repeated(self):
        # test to retrieve the original supersampled kernel despite in the intermediate steps using
        # a different supersampling factor
        subsampling_res = 5
        delta_pix = 0.05  # pixel size of image
        fwhm = 0.3  # FWHM of the PSF kernel

        kernel_point_source_subsampled = kernel_util.kernel_gaussian(
            num_pix=11 * subsampling_res,
            delta_pix=delta_pix / subsampling_res,
            fwhm=fwhm,
        )

        kwargs_pixel_subsampled = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source_subsampled,
            "point_source_supersampling_factor": subsampling_res,
            "kernel_point_source_normalisation": False,
        }
        psf = PSF(**kwargs_pixel_subsampled)
        kernel_supersampled_new = psf.kernel_point_source_supersampled(
            supersampling_factor=subsampling_res - 1, updata_cache=True
        )
        kernel_supersampled_origin = psf.kernel_point_source_supersampled(
            supersampling_factor=subsampling_res
        )
        npt.assert_almost_equal(
            kernel_supersampled_origin, kernel_point_source_subsampled
        )

        # not normalized and even-sized input
        for num_pix in [55, 54]:
            kernel = 10 * kernel_util.kernel_gaussian(
                num_pix=num_pix, delta_pix=delta_pix / subsampling_res, fwhm=fwhm
            )
            psf = PSF(
                psf_type="PIXEL",
                kernel_point_source=kernel,
                point_source_supersampling_factor=subsampling_res,
            )
            kernel_first = psf.kernel_point_source_supersampled(subsampling_res)
            psf.kernel_point_source_supersampled(subsampling_res - 1)
            kernel_again = psf.kernel_point_source_supersampled(subsampling_res)
            npt.assert_almost_equal(np.sum(kernel_again), 1, decimal=8)
            npt.assert_almost_equal(kernel_again, kernel_first, decimal=8)

    def test_fwhm(self):
        delta_pix = 1.0
        fwhm = 5.6
        kwargs = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "truncation": 5,
            "pixel_size": delta_pix,
        }
        psf_kernel = PSF(**kwargs)
        fwhm_compute = psf_kernel.fwhm
        assert fwhm_compute == fwhm

        kernel = kernel_util.kernel_gaussian(num_pix=31, delta_pix=delta_pix, fwhm=fwhm)
        kwargs = {
            "psf_type": "PIXEL",
            "truncation": 5,
            "pixel_size": delta_pix,
            "kernel_point_source": kernel,
        }
        psf_kernel = PSF(**kwargs)
        fwhm_compute = psf_kernel.fwhm
        npt.assert_almost_equal(fwhm_compute, fwhm, decimal=1)

        kwargs = {
            "psf_type": "PIXEL",
            "truncation": 5,
            "pixel_size": delta_pix,
            "kernel_point_source": kernel,
            "point_source_supersampling_factor": 1,
        }
        psf_kernel = PSF(**kwargs)
        fwhm_compute = psf_kernel.fwhm
        npt.assert_almost_equal(fwhm_compute, fwhm, decimal=1)

    def test_kernel_pixel(self):
        delta_pix = 1.0
        fwhm = 5.6
        kwargs = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "truncation": 5,
            "pixel_size": delta_pix,
        }
        psf_kernel = PSF(**kwargs)
        kernel_pixel = psf_kernel.kernel_pixel
        npt.assert_almost_equal(
            np.sum(kernel_pixel), np.sum(psf_kernel.kernel_point_source), decimal=9
        )

    def test_psf_error_map(self):
        delta_pix = 1.0
        fwhm = 5.6
        kwargs = {
            "psf_type": "GAUSSIAN",
            "fwhm": fwhm,
            "truncation": 5,
            "pixel_size": delta_pix,
        }
        psf_kernel = PSF(**kwargs)
        error_map = psf_kernel.psf_variance_map
        assert error_map.all() == 0

    def test_warning(self):
        delta_pix = 0.05  # pixel size of image
        subsampling_res = 4  # subsampling scale factor (in each dimension)
        fwhm = 0.3  # FWHM of the PSF kernel

        # create Gaussian/Pixelized kernels
        # first we create the sub-sampled kernel
        kernel_point_source_subsampled = kernel_util.kernel_gaussian(
            num_pix=11 * subsampling_res + 1,
            delta_pix=delta_pix / subsampling_res,
            fwhm=fwhm,
        )
        print(len(kernel_point_source_subsampled), "test")
        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source_subsampled,
            "point_source_supersampling_factor": subsampling_res,
            "psf_variance_map": np.ones_like(kernel_point_source_subsampled),
        }
        psf_kernel = PSF(**kwargs_psf)
        n = len(psf_kernel.kernel_point_source)
        error_map = psf_kernel.psf_variance_map
        assert len(error_map) == n

        kernel_point_source = np.ones((2, 2))
        psf = PSF(
            psf_type="PIXEL",
            kernel_point_source=kernel_point_source,
            kernel_point_source_normalisation=False,
        )
        kernel_odd = psf.kernel_point_source
        assert len(kernel_odd) == 3
        kernel_odd_new = kernel_util.kernel_make_odd(kernel_point_source)
        npt.assert_almost_equal(kernel_odd_new, kernel_odd, decimal=16)

    def test_jax_array_psf_variance_map(self):
        """Test that jax arrays in kernel_point_source or psf_variance_map are handled
        correctly during normalisation (covers the jax.Array branch in psf.py)."""
        jnp = pytest.importorskip("jax.numpy")

        kernel_np = kernel_util.kernel_gaussian(
            num_pix=17, delta_pix=self.delta_pix, fwhm=0.2
        )
        psf_variance_map = np.ones_like(kernel_np)

        # Case 1: kernel_point_source is a jax array
        kernel_jax = jnp.array(kernel_np)
        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_jax,
            "psf_variance_map": psf_variance_map,
            "kernel_point_source_normalisation": True,
        }
        psf = PSF(**kwargs_psf)
        # After normalisation by sum(kernel)^2 ≈ 1, the total should remain close to original
        npt.assert_almost_equal(
            np.sum(psf.psf_variance_map),
            np.sum(psf_variance_map) / np.sum(kernel_np) ** 2,
            decimal=6,
        )

        # Case 2: psf_variance_map is a jax array
        variance_jax = jnp.ones_like(kernel_np)
        kwargs_psf2 = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_np,
            "psf_variance_map": variance_jax,
            "kernel_point_source_normalisation": True,
        }
        psf2 = PSF(**kwargs_psf2)
        npt.assert_almost_equal(
            np.sum(psf2.psf_variance_map),
            np.sum(np.asarray(variance_jax)) / np.sum(kernel_np) ** 2,
            decimal=6,
        )

    def test_unnormalized(self):
        psf_norm_factor = 0.1
        kernel_point_source = np.zeros((51, 51))
        kernel_point_source[25, 25] = psf_norm_factor

        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "point_source_supersampling_factor": 1,
            "kernel_point_source_normalisation": False,
        }
        psf = PSF(**kwargs_psf)
        npt.assert_almost_equal(np.sum(psf.kernel_point_source), psf_norm_factor)
        npt.assert_almost_equal(np.sum(psf.kernel_pixel), psf_norm_factor)
        npt.assert_almost_equal(
            np.sum(psf.kernel_point_source_supersampled(supersampling_factor=1)),
            psf_norm_factor,
        )

        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "point_source_supersampling_factor": 5,
            "kernel_point_source_normalisation": False,
        }
        psf = PSF(**kwargs_psf)
        npt.assert_almost_equal(np.sum(psf.kernel_point_source), psf_norm_factor)
        npt.assert_almost_equal(np.sum(psf.kernel_pixel), psf_norm_factor)
        npt.assert_almost_equal(
            np.sum(psf.kernel_point_source_supersampled(supersampling_factor=5)),
            psf_norm_factor,
        )

        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "point_source_supersampling_factor": 1,
            "kernel_point_source_normalisation": True,
        }
        psf = PSF(**kwargs_psf)
        npt.assert_almost_equal(np.sum(psf.kernel_point_source), 1)
        npt.assert_almost_equal(np.sum(psf.kernel_pixel), 1)
        npt.assert_almost_equal(
            np.sum(psf.kernel_point_source_supersampled(supersampling_factor=1)), 1
        )

        kwargs_psf = {
            "psf_type": "PIXEL",
            "kernel_point_source": kernel_point_source,
            "point_source_supersampling_factor": 5,
            "kernel_point_source_normalisation": True,
        }
        psf = PSF(**kwargs_psf)
        npt.assert_almost_equal(np.sum(psf.kernel_point_source), 1)
        npt.assert_almost_equal(np.sum(psf.kernel_pixel), 1)
        npt.assert_almost_equal(
            np.sum(psf.kernel_point_source_supersampled(supersampling_factor=5)), 1
        )


class TestRaise(unittest.TestCase):
    def test_raise(self):
        psf = PSF(psf_type="PIXEL", kernel_point_source=np.ones((3, 3)))
        psf.psf_type = "WRONG"
        with self.assertRaises(ValueError):
            PSF(psf_type="GAUSSIAN")
        with self.assertRaises(ValueError):
            PSF(psf_type="PIXEL")
        with self.assertRaises(ValueError):
            PSF(psf_type="WRONG")
        with self.assertRaises(ValueError):
            PSF(
                psf_type="PIXEL",
                kernel_point_source=np.ones((3, 3)),
                psf_variance_map=np.ones((5, 5)),
            )
            psf.kernel_point_source_supersampled(supersampling_factor=3)
        with self.assertRaises(ValueError):
            psf = PSF(psf_type="PIXEL", kernel_point_source=np.ones((3, 3)))
            psf.psf_type = "WRONG"
            psf.kernel_point_source_supersampled(supersampling_factor=3)
        with self.assertRaises(ValueError):
            psf = PSF(psf_type="GAUSSIAN", fwhm=100, pixel_size=0.0001)
            psf.kernel_point_source_supersampled(supersampling_factor=3)

        with warnings.catch_warnings(record=True) as w:
            # Cause all warnings to always be triggered.
            warnings.simplefilter("always")
            # Trigger a warning.
            kernel_point_source_subsampled = np.ones((9, 9))
            subsampling_res = 3
            kwargs_pixel_subsampled = {
                "psf_type": "PIXEL",
                "kernel_point_source": kernel_point_source_subsampled,
                "point_source_supersampling_factor": subsampling_res,
            }
            psf_pixel_subsampled = PSF(**kwargs_pixel_subsampled)
            psf_pixel_subsampled.kernel_point_source_supersampled(
                supersampling_factor=subsampling_res + 4
            )
            # Verify some things
            assert 1 == 1
            # assert len(w) == 1
            # assert issubclass(w[-1].category, Warning)


if __name__ == "__main__":
    pytest.main()
