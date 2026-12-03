import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, LinearRegression
import warnings

class STRREngine:
    """
    Soft-mask Sequential Threshold Ridge Regression (STRR) engine.
    Uses adaptive GIC (Generalized Information Criterion) with geometric threshold search
    to recover a sparse signed global regulatory network W_global from the polarity matrix Pi.
    """

    def __init__(self, n_threshold_paths: int = 50):
        self.n_threshold_paths = n_threshold_paths
        self.W_global_ = None

    def fit_transform(self, df_X: pd.DataFrame, df_Pi: pd.DataFrame) -> pd.DataFrame:
        X = df_X.values
        Pi = df_Pi.values
        gene_names = df_X.columns.tolist()
        n_samples, n_features = X.shape

        print("\n" + "="*60)
        print("  [TEG-Net Physics Engine] Starting STRR sparse network recovery...")
        print("="*60)

        W_global = np.zeros((n_features, n_features))

        for j in range(n_features):
            Y_j = X[:, j]
            Pi_j = Pi[j, :]
            active_sources = np.where(Pi_j > 0)[0]

            if len(active_sources) == 0:
                continue

            # Use raw features for regression; Pi serves as final soft-mask
            Phi_active = X[:, active_sources]
            w_active = self._fit_strr_with_bic(Phi_active, Y_j, Pi_j[active_sources])

            w_full = np.zeros(n_features)
            w_full[active_sources] = w_active
            W_global[j, :] = w_full * Pi_j

            if (j + 1) % max(1, (n_features // 10)) == 0 or (j + 1) == n_features:
                print(f"  -> Target gene progress: {j + 1}/{n_features} complete...")

        self.W_global_ = W_global
        df_W = pd.DataFrame(W_global, index=gene_names, columns=gene_names)

        n_edges = np.sum(np.abs(W_global) > 0)
        print(f"  [+] STRR complete. Converged sparse stationary edges: {n_edges}")
        print("="*60 + "\n")

        return df_W

    def _fit_strr_with_bic(self, Phi: np.ndarray, Y: np.ndarray, Pi_active: np.ndarray) -> np.ndarray:
        N, P = Phi.shape
        if P == 0:
            return np.zeros(P)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ridge = RidgeCV(alphas=np.logspace(-3, 3, 10), fit_intercept=True)
            ridge.fit(Phi, Y)
        w_init = ridge.coef_

        physical_w_init = w_init
        max_w_abs = np.max(np.abs(physical_w_init))

        if max_w_abs < 1e-8:
            return np.zeros(P)

        best_bic = np.inf
        best_w = np.zeros(P)

        # Full-spectrum geometric threshold search, up to 95% pruning
        ratios = np.geomspace(0.01, 0.95, self.n_threshold_paths)

        for ratio in ratios:
            theta = max_w_abs * ratio
            w_current = w_init.copy()
            support = np.ones(P, dtype=bool)

            for _ in range(15):
                physical_w_current = w_current
                new_support = np.abs(physical_w_current) >= theta

                if np.array_equal(support, new_support):
                    break
                support = new_support

                if np.sum(support) == 0:
                    w_current = np.zeros(P)
                    break

                ols = LinearRegression(fit_intercept=True)
                ols.fit(Phi[:, support], Y)
                w_current = np.zeros(P)
                w_current[support] = ols.coef_

            # GIC with adaptive scaling
            if np.sum(support) == 0:
                rss = np.sum((Y - np.mean(Y))**2) + 1e-12
                k = 1
            else:
                ols = LinearRegression(fit_intercept=True)
                ols.fit(Phi[:, support], Y)
                res = Y - ols.predict(Phi[:, support])
                rss = np.sum(res**2) + 1e-12
                k = np.sum(support) + 1

            # Adaptive BIC: moderate penalty scaling for high-dimensional candidates
            adaptive_scale = min(2.0, 1.0 + np.log(max(P, 1)) / np.log(100))
            bic = N * np.log(rss / N) + k * np.log(N) * adaptive_scale

            if bic < best_bic:
                best_bic = bic
                best_w = w_current.copy()

        return best_w
