"""Representations, the four classical classifiers, and their unknown scores.

Convention: score(x) is HIGHER when x looks MORE unknown.

Pipelines
  lsa_lr   : char TF-IDF -> TruncatedSVD(d) -> L2 -> LogisticRegression ; 1 - max p
  lsa_svm  : same features -> LinearSVC (OvR)                          ; -max decision
  lsa_knn  : same features, cosine k-NN vote                           ; distance to k-th neighbour
  lsa_gmm  : same features, one diagonal Gaussian per intent (mixture) ; -log p_mix(x)
  char_lr  : char TF-IDF -> LogisticRegression                         ; 1 - max p
  word_lr  : word TF-IDF -> LogisticRegression                         ; 1 - max p
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from .data import turkish_lower

SVD_SEED = 0


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, preprocessor=turkish_lower
    )


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, preprocessor=turkish_lower)


class LSA:
    """char TF-IDF -> TruncatedSVD(d) -> L2 normalisation. Fitted on known train only."""

    def __init__(self, dim: int):
        self.dim = dim

    def fit(self, texts):
        self.vec = char_vectorizer()
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(self.dim, random_state=SVD_SEED)
        self.svd.fit(X)
        return self

    def transform(self, texts):
        return normalize(self.svd.transform(self.vec.transform(texts)))


# ---------------- classifiers: fit(X, y) / predict_and_score(X) -> (labels, scores) -------------
class LRModel:
    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y):
        self.m = LogisticRegression(C=self.C, max_iter=3000)
        self.m.fit(X, y)
        return self

    def predict_and_score(self, X):
        P = self.m.predict_proba(X)
        idx = P.argmax(1)
        return self.m.classes_[idx], 1.0 - P.max(1)


class SVMModel:
    def __init__(self, C: float):
        self.C = C

    def fit(self, X, y):
        self.m = LinearSVC(C=self.C, max_iter=20000)
        self.m.fit(X, y)
        return self

    def predict_and_score(self, X):
        D = self.m.decision_function(X)
        return self.m.classes_[D.argmax(1)], -D.max(1)


class KNNModel:
    """Majority vote of k cosine neighbours; score = cosine distance to the k-th neighbour."""

    def __init__(self, k: int):
        self.k = k

    def fit(self, X, y):
        self.y = np.asarray(y)
        self.classes_, self.y_idx = np.unique(self.y, return_inverse=True)
        self.nn = NearestNeighbors(n_neighbors=self.k, metric="cosine", algorithm="brute").fit(X)
        return self

    def predict_and_score(self, X):
        dist, ind = self.nn.kneighbors(X, n_neighbors=self.k)
        votes = np.zeros((X.shape[0], len(self.classes_)))
        neigh = self.y_idx[ind]
        for j in range(self.k):
            votes[np.arange(X.shape[0]), neigh[:, j]] += 1.0
        # ties broken by the class of the nearest neighbour among tied classes
        best = votes.max(1, keepdims=True)
        tie_rank = np.full(votes.shape, np.inf)
        for j in range(self.k - 1, -1, -1):
            tie_rank[np.arange(X.shape[0]), neigh[:, j]] = j
        tie_rank[votes < best] = np.inf
        pred = tie_rank.argmin(1)
        return self.classes_[pred], dist[:, -1]


class GMMModel:
    """Gaussian mixture with one diagonal component per known intent.

    Component variances are shrunk towards the pooled within-class variance:
        var_c = (n_c * s2_c + lam * s2_pool) / (n_c + lam)
    Mixture weights = class priors. Prediction = argmax posterior; score = -log p_mix(x).
    """

    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_, yi = np.unique(y, return_inverse=True)
        K, d = len(self.classes_), X.shape[1]
        counts = np.bincount(yi, minlength=K).astype(float)
        means = np.zeros((K, d))
        for c in range(K):
            means[c] = X[yi == c].mean(0)
        resid = X - means[yi]
        s2_pool = (resid**2).mean(0) + 1e-8
        var = np.zeros((K, d))
        for c in range(K):
            if np.isinf(self.lam):  # tied diagonal covariance (all components share the pooled variance)
                var[c] = s2_pool
                continue
            r = resid[yi == c]
            s2_c = (r**2).mean(0)
            var[c] = (counts[c] * s2_c + self.lam * s2_pool) / (counts[c] + self.lam)
        self.means, self.var = means, var + 1e-8
        self.log_prior = np.log(counts / counts.sum())
        return self

    def _log_joint(self, X):
        X = np.asarray(X, dtype=np.float64)
        # log N(x | mu_c, diag var_c) for all c, vectorised
        inv = 1.0 / self.var  # K x d
        quad = (X**2) @ inv.T - 2 * X @ (self.means * inv).T + (self.means**2 * inv).sum(1)
        logdet = np.log(self.var).sum(1)
        d = X.shape[1]
        return self.log_prior - 0.5 * (quad + logdet + d * np.log(2 * np.pi))

    def predict_and_score(self, X):
        lj = self._log_joint(X)
        return self.classes_[lj.argmax(1)], -logsumexp(lj, axis=1)


PIPELINES = {
    # grids widened after the 3-split smoke run, where the chosen value sat on a grid edge
    "lsa_lr": ("lsa", LRModel, "C", [1.0, 10.0, 100.0]),
    "lsa_svm": ("lsa", SVMModel, "C", [0.1, 1.0, 10.0]),
    "lsa_knn": ("lsa", KNNModel, "k", [3, 5, 10, 20]),
    # inf = tied diagonal covariance; added after the full run chose lam=1000 (grid edge) in 55/60 splits
    "lsa_gmm": ("lsa", GMMModel, "lam", [0.3, 1.0, 10.0, 100.0, 1000.0, float("inf")]),
    "char_lr": ("char", LRModel, "C", [1.0, 10.0, 100.0]),
    "word_lr": ("word", LRModel, "C", [10.0, 100.0, 1000.0]),
    # frozen multilingual-E5 (768-d, L2) and its PCA-256 projection (fitted on known train, then L2)
    # e5 grids widened after the first 60-split run (C=100 / C=10 / lam=0.3 sat on grid edges)
    "e5_lr": ("e5", LRModel, "C", [10.0, 100.0, 1000.0, 10000.0]),
    "e5_svm": ("e5", SVMModel, "C", [1.0, 10.0, 100.0]),
    "e5_knn": ("e5", KNNModel, "k", [3, 5, 10, 20]),
    "e5_gmm": ("e5", GMMModel, "lam", [0.03, 0.1, 0.3, 1.0, 10.0, 100.0, 1000.0, float("inf")]),
    "e5p_lr": ("e5p", LRModel, "C", [1.0, 10.0, 100.0]),
    "e5p_svm": ("e5p", SVMModel, "C", [0.1, 1.0, 10.0]),
    "e5p_knn": ("e5p", KNNModel, "k", [3, 5, 10, 20]),
    "e5p_gmm": ("e5p", GMMModel, "lam", [0.3, 1.0, 10.0, 100.0, 1000.0, float("inf")]),
}


class Embedding:
    """Looks up precomputed frozen embeddings by row index; optional PCA fitted on the fit rows only."""

    def __init__(self, matrix: np.ndarray, pca_dim: int | None = None):
        self.E = matrix
        self.pca_dim = pca_dim

    def fit(self, idx):
        if self.pca_dim:
            from sklearn.decomposition import PCA
            self.pca = PCA(self.pca_dim, random_state=SVD_SEED).fit(self.E[idx])
        return self

    def transform(self, idx):
        Z = self.E[idx]
        return normalize(self.pca.transform(Z)) if self.pca_dim else Z
