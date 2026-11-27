"""
Module 2: Predictive Pedestrian Behavior Model
------------------------------------------------
Review-1 prototype.

Objective (from the project brief): "Develop deep learning models to predict
pedestrian actions, such as crossing behavior."

For Review 1 we demonstrate the full ML pipeline (feature engineering ->
training -> inference) on a synthetic dataset built from features that mirror
what the JAAD / PIE datasets provide (bounding-box position, distance to
curb, walking speed, gaze direction, proximity to a crossing). This proves
the pipeline end-to-end without needing the multi-GB video datasets, which
are downloaded and used from Review 2 onward once GPU/dataset access is
arranged (see report Section 7 - Research Scope).

UPGRADE PATH: swap `LogisticIntentModel` for an LSTM / Transformer sequence
model (PyTorch) trained on real JAAD/PIE trajectory sequences. The feature
vector produced by `extract_features()` is designed to extend naturally to a
per-frame sequence for that upgrade.
"""

import numpy as np


FEATURE_NAMES = [
    "distance_to_curb_m",       # smaller = closer to road edge
    "walking_speed_mps",
    "heading_angle_deg",        # 0 = facing directly toward the road
    "gaze_at_vehicle",          # 0/1 proxy for looking toward oncoming traffic
    "distance_to_crossing_m",
]


def synthesize_dataset(n_samples: int = 2000, seed: int = 42):
    """Creates a synthetic but structurally realistic labeled dataset for the
    'will this pedestrian cross in the next ~2 seconds' task."""
    rng = np.random.default_rng(seed)

    distance_to_curb = rng.uniform(0.0, 8.0, n_samples)
    speed = rng.uniform(0.0, 2.2, n_samples)
    heading = rng.uniform(0, 180, n_samples)
    gaze = rng.integers(0, 2, n_samples)
    distance_to_crossing = rng.uniform(0.0, 15.0, n_samples)

    X = np.stack([distance_to_curb, speed, heading, gaze, distance_to_crossing], axis=1)

    # Ground-truth generative rule (stands in for real annotated intent labels):
    # closer to curb + faster + facing the road + looking at traffic + near a
    # crossing => higher probability of crossing soon.
    z = (
        -0.55 * distance_to_curb
        + 1.9 * speed
        - 0.02 * heading
        + 1.1 * gaze
        - 0.30 * distance_to_crossing
        + 1.0
    )
    prob = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n_samples) < prob).astype(int)
    return X, y


def standardize(X, mean=None, std=None):
    if mean is None:
        mean, std = X.mean(axis=0), X.std(axis=0) + 1e-8
    return (X - mean) / std, mean, std


class LogisticIntentModel:
    """Minimal, dependency-free logistic regression classifier (gradient descent)."""

    def __init__(self, n_features: int, lr: float = 0.1, l2: float = 1e-3):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr = lr
        self.l2 = l2

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-z))

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w + self.b)

    def fit(self, X, y, epochs: int = 300, verbose_every: int = 50):
        n = X.shape[0]
        for epoch in range(1, epochs + 1):
            p = self.predict_proba(X)
            grad_w = X.T @ (p - y) / n + self.l2 * self.w
            grad_b = np.mean(p - y)
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            if verbose_every and epoch % verbose_every == 0:
                loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
                acc = ((p > 0.5).astype(int) == y).mean()
                print(f"  epoch {epoch:4d} | loss={loss:.4f} | train_acc={acc:.3f}")


def extract_features(distance_to_curb_m, walking_speed_mps, heading_angle_deg,
                      gaze_at_vehicle, distance_to_crossing_m):
    """Builds a single feature vector for one live observation (used at
    inference time by the fused pipeline in v2i_simulation.py)."""
    return np.array([distance_to_curb_m, walking_speed_mps, heading_angle_deg,
                      gaze_at_vehicle, distance_to_crossing_m], dtype=float)


def main():
    print("Synthesizing pedestrian trajectory dataset ...")
    X, y = synthesize_dataset()
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train_s, mean, std = standardize(X_train)
    X_test_s, _, _ = standardize(X_test, mean, std)

    print(f"Train size: {len(X_train)}  Test size: {len(X_test)}  Features: {FEATURE_NAMES}")
    model = LogisticIntentModel(n_features=X_train_s.shape[1], lr=0.5)
    print("Training logistic crossing-intention model ...")
    model.fit(X_train_s, y_train, epochs=300, verbose_every=100)

    test_proba = model.predict_proba(X_test_s)
    test_pred = (test_proba > 0.5).astype(int)
    test_acc = (test_pred == y_test).mean()
    print(f"\nHeld-out test accuracy: {test_acc:.3f}")

    print("\nSample inference on a new observation:")
    live = extract_features(distance_to_curb_m=0.8, walking_speed_mps=1.4,
                             heading_angle_deg=10, gaze_at_vehicle=1,
                             distance_to_crossing_m=1.2)
    live_s = (live - mean) / std
    p_cross = model.predict_proba(live_s)
    print(f"  features={dict(zip(FEATURE_NAMES, live))}")
    print(f"  P(crosses in ~2s) = {p_cross:.2f} -> "
          f"{'LIKELY TO CROSS - flag risk' if p_cross > 0.5 else 'not crossing'}")


if __name__ == "__main__":
    main()
