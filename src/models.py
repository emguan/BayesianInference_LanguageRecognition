
import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp


class BayesianVowels:
    def __init__(
        self,
        vowels,
        conditioned=False,
        empirical=False,
        alpha=1.0,
        regularization=25.0
    ):
        self.vowels = list(vowels)
        self.conditioned = conditioned
        self.empirical = empirical
        self.alpha = alpha
        self.regularization = regularization

    def estimate_prior(self, data):
        """Estimate token-frequency vowel priors."""
        counts = (
            data.groupby("vowel")["count"]
            .sum()
            .reindex(self.vowels, fill_value=0)
            .to_numpy(dtype=float)
        )

        counts += self.alpha
        return counts / counts.sum()

    def fit(self, d):
        """Fit language-specific Gaussian likelihoods."""
        self.params = {}
        self.priors = {}
        self.languages = sorted(d["language"].unique())

        for l, g in d.groupby("language"):

            # Language-specific empirical prior
            self.priors[l] = self.estimate_prior(g)

            for v in self.vowels:
                x = g.loc[
                    g["vowel"] == v, ["f1", "f2"]
                ].to_numpy(dtype=float)

                if len(x) < 2:
                    raise ValueError(
                        f"Insufficient observations for {l}/{v}"
                    )

                # Maximum likelihood estimates
                mu = x.mean(axis=0)
                z = x - mu
                cov = z.T @ z / len(x)

                # Covariance regularization
                cov += self.regularization * np.eye(2)

                self.params[l, v] = (mu, cov)

        return self

    def log_likelihood(self, x, language, vowel, noise=0):
        """Gaussian log-likelihood with measurement noise."""
        mu, cov = self.params[language, vowel]

        adjusted_cov = cov + noise**2 * np.eye(2)

        return multivariate_normal.logpdf(
            x,
            mean=mu,
            cov=adjusted_cov
        )

    def pooled_log_likelihood(self, x, vowel, noise=0):
        """Equally weighted mixture across languages."""
        scores = np.stack([
            self.log_likelihood(x, l, vowel, noise)
            for l in self.languages
        ], axis=0)

        return (
            logsumexp(scores, axis=0)
            - np.log(len(self.languages))
        )

    def predict_proba(self, x, languages, noise=0):
        """Compute normalized Bayesian posteriors."""
        x = np.asarray(x, dtype=float)
        languages = np.asarray(languages)

        out = np.empty((len(x), len(self.vowels)))

        for l in np.unique(languages):
            mask = languages == l

            # Select prior
            if self.empirical:
                prior = self.priors[l]
            else:
                prior = (
                    np.ones(len(self.vowels))
                    / len(self.vowels)
                )

            # Select likelihood
            if self.conditioned:
                likelihoods = np.column_stack([
                    self.log_likelihood(
                        x[mask], l, v, noise
                    )
                    for v in self.vowels
                ])
            else:
                likelihoods = np.column_stack([
                    self.pooled_log_likelihood(
                        x[mask], v, noise
                    )
                    for v in self.vowels
                ])

            # Bayes' theorem in log space
            scores = likelihoods + np.log(prior)

            out[mask] = np.exp(
                scores
                - logsumexp(scores, axis=1, keepdims=True)
            )

        return out

    def predict(self, x, languages, noise=0):
        """Maximum a posteriori classification."""
        probabilities = self.predict_proba(
            x, languages, noise
        )

        return np.asarray(self.vowels)[
            probabilities.argmax(axis=1)
        ]

