import numpy as np
from math import comb
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline


class RiemannRegressor:
    """A simple Riemannian regression wrapper.

    - Input: X -> array-like, shape (n_trials, n_channels, n_times)
    - Target: y -> array-like, shape (n_trials, n_targets)

    API: fit(X, y), predict(X)
    """

    def __init__(self, regressor=None, metric='riemann'):
        self.metric = metric
        self.cov_estimator = Covariances(estimator='lwf')
        self.tangent = TangentSpace(metric=self.metric)
        self.regressor = regressor or Ridge()
        self.pipeline = None

    def fit(self, X, y, y_is_cov: bool = False):
        # X: (n_trials, n_channels, n_times)
        covs = self.cov_estimator.transform(X)
        # covs: (n_trials, n_channels, n_channels)
        ts = self.tangent.fit_transform(covs)
        # Optionally the target y may itself be covariance matrices (SPD).
        # If so, transform y into the same tangent-space using the tangent
        # mapping fitted on X so both inputs/targets live in the same Euclidean
        # space for regression.
        if y_is_cov:
            # Expect y shape (n_trials, n_channels, n_channels)
            y_ts = self.tangent.transform(y)
        else:
            y_ts = y

        self.pipeline = make_pipeline(self.regressor)
        self.pipeline.fit(ts, y_ts)
        return self

    def predict(self, X, return_cov: bool = False):
        """Predict targets for X.

        If return_cov=True the method will attempt to inverse-transform the
        predicted tangent vectors back to covariance matrices using
        TangentSpace.inverse_transform (if available). Otherwise, tangent-space
        vectors are returned.
        """
        covs = self.cov_estimator.transform(X)
        ts = self.tangent.transform(covs)
        y_pred = self.pipeline.predict(ts)
        if return_cov:
            if not hasattr(self.tangent, 'inverse_transform'):
                raise RuntimeError('TangentSpace.inverse_transform not available for returning covariance predictions')
            return self.tangent.inverse_transform(y_pred)
        return y_pred

    def score(self, X, y):
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet")
        return self.pipeline.score(self.tangent.transform(self.cov_estimator.transform(X)), y)

class RidgeRiemannRegressor:
    """Ridge regression baseline: covariance -> tangent space -> Ridge.

    This implements the explicit ridge baseline used in the paper. It computes covariance
    matrices from multivariate trials, maps them to tangent space using the chosen metric,
    and fits a sklearn Ridge regressor on those features.
    """

    def __init__(self, alpha: float = 1.0, metric: str = 'riemann'):
        from sklearn.linear_model import Ridge
        self.metric = metric
        self.cov_estimator = Covariances(estimator='lwf')
        self.tangent = TangentSpace(metric=self.metric)
        self.alpha = alpha
        self.reg = Ridge(alpha=self.alpha)
        self.is_fitted = False

    def fit(self, X, y, y_is_cov: bool = False):
        covs = self.cov_estimator.transform(X)
        ts = self.tangent.fit_transform(covs)
        if y_is_cov:
            y_ts = self.tangent.transform(y)
        else:
            y_ts = y
        self.reg.fit(ts, y_ts)
        self.is_fitted = True
        return self

    def predict(self, X, return_cov: bool = False):
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet')
        covs = self.cov_estimator.transform(X)
        ts = self.tangent.transform(covs)
        y_pred = self.reg.predict(ts)
        if return_cov:
            if not hasattr(self.tangent, 'inverse_transform'):
                raise RuntimeError('TangentSpace.inverse_transform not available for returning covariance predictions')
            return self.tangent.inverse_transform(y_pred)
        return y_pred

    def score(self, X, y):
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet')
        covs = self.cov_estimator.transform(X)
        ts = self.tangent.transform(covs)
        return self.reg.score(ts, y)


class BezierRiemannRegressor:
    """Bezier-polynomial features on manifold-valued time series.

    Workflow (fit):
    - For each sample X_i (n_channels, n_times), compute per-time covariance matrices
      (one SPD per timepoint) using a sliding window of width `window`.
    - Stack all timepoint covariances across all samples and fit a TangentSpace on them
      to obtain a common linearization point (global reference).
    - Map each sample's sequence of covariances into the common tangent space
      (sequence of vectors Y_i(t)).
    - For each sample, fit a Euclidean Bézier polynomial of degree `degree` to the
      sequence Y_i(t) by solving a linear least-squares problem for the control
      points b_0..b_n in the tangent space.
    - Flatten the control points and use them as features for a Ridge regressor.

    Prediction follows the same feature extraction pipeline and uses the fitted
    Ridge to predict targets.
    """

    def __init__(self, degree: int = 3, window: int = 5, alpha: float = 1.0, metric: str = 'riemann'):
        self.degree = int(degree)
        self.window = int(window)
        self.alpha = float(alpha)
        self.metric = metric
        self.cov_estimator = Covariances(estimator='lwf')
        # TangentSpace will be fitted on all per-time covariances in fit()
        self.tangent = TangentSpace(metric=self.metric)
        self.reg = Ridge(alpha=self.alpha)
        self.is_fitted = False

    def _bernstein_matrix(self, n: int, t: np.ndarray) -> np.ndarray:
        # t: (m,) in [0,1]
        m = t.shape[0]
        B = np.empty((m, n + 1), dtype=float)
        for j in range(n + 1):
            # binomial coefficient
            coeff = comb(n, j)
            B[:, j] = coeff * (t ** j) * ((1.0 - t) ** (n - j))
        return B

    def _per_time_covs(self, X: np.ndarray) -> np.ndarray:
        # X: (n_channels, n_times) -> returns (n_times, n_channels, n_channels)
        n_channels, n_times = X.shape
        w = max(1, min(self.window, n_times))
        pad = w // 2
        covs = np.empty((n_times, n_channels, n_channels), dtype=float)
        for ti in range(n_times):
            # choose window indices
            lo = max(0, ti - pad)
            hi = min(n_times, lo + w)
            block = X[:, lo:hi]
            # if block has shape (n_channels, k) and k<=1, covariance is zeros
            if block.shape[1] <= 1:
                cov = np.eye(n_channels) * 1e-6
            else:
                cov = np.cov(block)
                # np.cov returns (n_channels,n_channels) if rowvar=True (default when rows are variables)
            covs[ti] = cov
        return covs

    def _extract_bezier_features(self, X: np.ndarray) -> np.ndarray:
        # X: (n_samples, n_channels, n_times)
        n_samples, n_channels, n_times = X.shape
        # compute per-sample per-time covariances
        seqs = [self._per_time_covs(X[i]) for i in range(n_samples)]

        # transform each sequence's covariances to tangent vectors using already-fitted tangent
        features = []
        for seq_covs in seqs:
            # seq_covs: (n_times, n_channels, n_channels)
            seq_vecs = self.tangent.transform(seq_covs)
            # seq_vecs: (n_times, dim)
            m = seq_vecs.shape[0]
            t = np.linspace(0.0, 1.0, m)
            B = self._bernstein_matrix(self.degree, t)
            # solve B @ control = seq_vecs  => control shape (degree+1, dim)
            # use lstsq per-dimension
            # control = np.linalg.lstsq(B, seq_vecs, rcond=None)[0]
            control, *_ = np.linalg.lstsq(B, seq_vecs, rcond=None)
            # flatten control into 1D
            features.append(control.ravel())
        return np.vstack(features)

    def fit(self, X: np.ndarray, y: np.ndarray):
        # X: (n_samples, n_channels, n_times)
        n_samples, n_channels, n_times = X.shape
        # Collect all per-time covariances to fit a common TangentSpace
        all_covs = []
        for i in range(n_samples):
            seq_covs = self._per_time_covs(X[i])
            all_covs.append(seq_covs)
        all_covs = np.vstack(all_covs)

        # fit tangent on global set of covariances
        self.tangent.fit(all_covs)

        # extract Bézier control-point features
        X_feat = self._extract_bezier_features(X)

        # fit ridge on flattened control points
        self.reg.fit(X_feat, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray):
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet')
        X_feat = self._extract_bezier_features(X)
        return self.reg.predict(X_feat)

    def score(self, X: np.ndarray, y: np.ndarray):
        if not self.is_fitted:
            raise RuntimeError('Model is not fitted yet')
        X_feat = self._extract_bezier_features(X)
        return self.reg.score(X_feat, y)
