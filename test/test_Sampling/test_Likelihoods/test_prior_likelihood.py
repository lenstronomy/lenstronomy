from lenstronomy.Sampling.Likelihoods.prior_likelihood import PriorLikelihood
import numpy.testing as npt
import numpy as np
import pytest
from scipy.stats import lognorm


class TestImageLikelihood(object):
    def setup_method(self):
        self.prior = PriorLikelihood(
            prior_lens=[[0, "gamma", 2, 0.1]],
            prior_source=None,
            prior_lens_light=None,
            prior_ps=None,
            prior_special=[["source_size", 1, 0.1]],
        )
        self.prior_lognormal = PriorLikelihood(
            prior_lens_lognormal=[[0, "gamma", np.log(2.0), 0.1]],
            prior_source_lognormal=None,
            prior_lens_light_lognormal=None,
            prior_ps_lognormal=None,
            prior_special_lognormal=[["source_size", 0.0, 0.1]],
        )

    def test_logL(self):
        kwargs_lens = [{"gamma": 2.0}]
        kwargs_cosmo = {"source_size": 1.0}
        logL = self.prior.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
            kwargs_special=kwargs_cosmo,
        )
        assert logL == 0

        kwargs_lens = [{"gamma": 2.1}]
        kwargs_cosmo = {"source_size": 1.1}
        logL = self.prior.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
            kwargs_special=kwargs_cosmo,
        )
        npt.assert_almost_equal(logL, -1, decimal=8)

    def test_logL_lognormal(self):
        kwargs_lens = [{"gamma": 2}]
        kwargs_cosmo = {"source_size": 1}
        logL = self.prior_lognormal.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
            kwargs_special=kwargs_cosmo,
        )
        npt.assert_almost_equal(logL, -np.log(2), decimal=8)

        kwargs_lens = [{"gamma": 2.1}]
        kwargs_cosmo = {"source_size": 1.1}
        logL = self.prior_lognormal.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
            kwargs_special=kwargs_cosmo,
        )
        # log density of the lognormal distribution without the constant normalization
        logL_scipy = lognorm.logpdf(2.1, 0.1, scale=2) + lognorm.logpdf(1.1, 0.1)
        norm = 2 * np.log(0.1 * np.sqrt(2 * np.pi))
        npt.assert_almost_equal(logL, logL_scipy + norm, decimal=8)

        # no density at zero or below
        for value in [0, 0.0, -1.0]:
            logL = self.prior_lognormal.logL(
                kwargs_lens=[{"gamma": value}], kwargs_special={"source_size": 1}
            )
            assert logL == -np.inf
            logL = self.prior_lognormal.logL(
                kwargs_lens=[{"gamma": 2}], kwargs_special={"source_size": value}
            )
            assert logL == -np.inf

    def gauss(self, x, mean, simga):
        return np.exp(-(((x - mean) / (simga)) ** 2) / 2) / np.sqrt(2 * np.pi) / simga

    def test_kde_prior(self):
        x_array = np.linspace(1.0, 3.0, 200)
        sigma = 0.2
        mean = 2
        # pdf_array = self.gauss(x_array, mean=mean, simga=sigma)
        sample = np.random.normal(loc=mean, scale=sigma, size=50000)
        # approx = Approx(x_array, pdf_array)
        # sample = approx.draw(n=50000)
        prior = PriorLikelihood(prior_lens_kde=[[0, "gamma", sample]])

        kwargs_lens = [{"gamma": 2}]
        logL = prior.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
        )

        kwargs_lens = [{"gamma": 2.2}]
        logL_sigma = prior.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
        )
        delta_log = logL - logL_sigma
        npt.assert_almost_equal(delta_log, 0.5, decimal=1)

        kwargs_lens = [{"gamma": 2.4}]
        logL_sigma = prior.logL(
            kwargs_lens=kwargs_lens,
            kwargs_source=[],
            kwargs_lens_light=[],
            kwargs_ps=[],
        )
        delta_log = logL - logL_sigma
        npt.assert_almost_equal(delta_log, 2, decimal=1)


def test_kde_prior_special_and_extinction():
    np.random.seed(42)
    samples = np.random.normal(1, 0.1, 1000)
    prior = PriorLikelihood(prior_special_kde=[["source_size", samples]])
    logL = [prior.logL(kwargs_special={"source_size": x}) for x in [1, 1.3]]
    npt.assert_allclose(logL[1] - logL[0], -4.5, atol=1)
    prior = PriorLikelihood(prior_extinction_kde=[[0, "amp", samples]])
    logL = [prior.logL(kwargs_extinction=[{"amp": x}]) for x in [1, 1.3]]
    npt.assert_allclose(logL[1] - logL[0], -4.5, atol=1)


if __name__ == "__main__":
    pytest.main()
