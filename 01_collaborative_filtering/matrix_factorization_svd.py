"""
matrix_factorization_svd.py
────────────────────────────
Matrix Factorization via Truncated SVD / Funk SVD

THE KEY IDEA
────────────
  Every user and every item can be described by a small number of
  *latent factors* (hidden preferences/attributes).

  We decompose the rating matrix R ≈ U · Vᵀ where:
    • U  is (n_users × k)  — user latent factors
    • V  is (n_items × k)  — item latent factors
    • k  is the latent dimension (e.g. 50)

  A dot product uᵤ · vᵢ ≈ r(u, i)

FULL OBJECTIVE (with bias terms)
─────────────────────────────────
  Minimise:
    L = Σ(u,i)∈D [rᵤᵢ - (μ + bᵤ + bᵢ + uᵤᵀvᵢ)]²
        + λ(‖uᵤ‖² + ‖vᵢ‖² + bᵤ² + bᵢ²)

  where:
    μ    = global mean rating
    bᵤ   = user bias (e.g. harsh vs lenient rater)
    bᵢ   = item bias (e.g. blockbuster vs niche)
    λ    = L2 regularisation strength

SGD UPDATE RULES
────────────────
  eᵤᵢ = rᵤᵢ - r̂ᵤᵢ          (prediction error)

  bᵤ ← bᵤ + α(eᵤᵢ - λ·bᵤ)
  bᵢ ← bᵢ + α(eᵤᵢ - λ·bᵢ)
  uᵤ ← uᵤ + α(eᵤᵢ·vᵢ - λ·uᵤ)
  vᵢ ← vᵢ + α(eᵤᵢ·uᵤ - λ·vᵢ)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, List, Tuple

DATA_DIR = Path(__file__).parent.parent / "data"


# ═══════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════

def load_ratings(path: Path = DATA_DIR / "ratings.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def train_test_split(
    ratings: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simple random split at rating level."""
    rng  = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < test_size
    return ratings[~mask].reset_index(drop=True), ratings[mask].reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# FUNK SVD WITH BIASES
# ═══════════════════════════════════════════════════════════════════

class FunkSVD:
    """
    Matrix Factorization implemented as Funk SVD with SGD.

    Based on Simon Funk's 2006 Netflix Prize blog post:
    https://sifter.org/~simon/journal/20061211.html

    Parameters
    ----------
    n_factors  : Latent dimension k (typical: 20–200)
    n_epochs   : SGD passes over training data
    lr         : Learning rate (α)
    reg        : L2 regularisation (λ)
    """

    def __init__(
        self,
        n_factors: int  = 50,
        n_epochs:  int  = 20,
        lr:        float = 0.005,
        reg:       float = 0.02,
    ):
        self.n_factors = n_factors
        self.n_epochs  = n_epochs
        self.lr        = lr
        self.reg       = reg

        # Learned parameters (set during fit)
        self.U:          Optional[np.ndarray] = None   # (n_users, k)
        self.V:          Optional[np.ndarray] = None   # (n_items, k)
        self.bu:         Optional[np.ndarray] = None   # user biases
        self.bi:         Optional[np.ndarray] = None   # item biases
        self.mu:         float                = 0.0    # global mean

        self._user_map: dict = {}
        self._item_map: dict = {}
        self.train_losses: List[float] = []

    # ── fit ───────────────────────────────────────────────────────

    def fit(
        self,
        train: pd.DataFrame,
        val:   Optional[pd.DataFrame] = None,
    ) -> "FunkSVD":
        """
        Train via SGD.

        Parameters
        ----------
        train : DataFrame with [user_id, item_id, rating]
        val   : Optional validation set for loss tracking
        """
        # Build index maps
        users = train["user_id"].unique()
        items = train["item_id"].unique()
        self._user_map = {u: i for i, u in enumerate(users)}
        self._item_map = {v: j for j, v in enumerate(items)}

        n_users = len(users)
        n_items = len(items)

        # Global mean
        self.mu = train["rating"].mean()

        # Initialise with small random values
        rng    = np.random.default_rng(42)
        self.U  = rng.normal(0, 0.01, (n_users, self.n_factors))
        self.V  = rng.normal(0, 0.01, (n_items, self.n_factors))
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)

        # Encode training triples
        uid_arr = train["user_id"].map(self._user_map).values
        iid_arr = train["item_id"].map(self._item_map).values
        rat_arr = train["rating"].values.astype(float)

        # ── SGD loop ──────────────────────────────────────────────
        for epoch in range(self.n_epochs):
            # Shuffle order each epoch
            order = rng.permutation(len(rat_arr))
            epoch_loss = 0.0

            for idx in order:
                u, i, r = uid_arr[idx], iid_arr[idx], rat_arr[idx]

                # Prediction
                r_hat     = self.mu + self.bu[u] + self.bi[i] + self.U[u] @ self.V[i]
                err       = r - r_hat
                epoch_loss += err ** 2

                # Gradient updates
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                u_grad      = err * self.V[i] - self.reg * self.U[u]
                v_grad      = err * self.U[u] - self.reg * self.V[i]
                self.U[u]  += self.lr * u_grad
                self.V[i]  += self.lr * v_grad

            rmse = np.sqrt(epoch_loss / len(rat_arr))
            self.train_losses.append(rmse)

            val_str = ""
            if val is not None:
                val_rmse = self.evaluate(val)
                val_str  = f" | val RMSE: {val_rmse:.4f}"
            print(f"  Epoch {epoch+1:2d}/{self.n_epochs}  "
                  f"train RMSE: {rmse:.4f}{val_str}")

        print("✅ Training complete.")
        return self

    # ── predict ───────────────────────────────────────────────────

    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for (user_id, item_id).
        Falls back to global mean for unknown users/items.
        """
        u = self._user_map.get(user_id)
        i = self._item_map.get(item_id)

        if u is None and i is None:
            return float(self.mu)
        if u is None:
            return float(self.mu + self.bi[i])
        if i is None:
            return float(self.mu + self.bu[u])

        r_hat = self.mu + self.bu[u] + self.bi[i] + self.U[u] @ self.V[i]
        return float(np.clip(r_hat, 1.0, 5.0))

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        """Predict ratings for a DataFrame with [user_id, item_id]."""
        return np.array([
            self.predict(row.user_id, row.item_id)
            for row in pairs.itertuples(index=False)
        ])

    # ── evaluate ──────────────────────────────────────────────────

    def evaluate(self, test: pd.DataFrame) -> float:
        """Return RMSE on test set."""
        preds = self.predict_batch(test)
        actuals = test["rating"].values
        return float(np.sqrt(((preds - actuals) ** 2).mean()))

    # ── recommend ─────────────────────────────────────────────────

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Top-N items for user_id. Scores all items in catalogue
        (in practice, use approximate nearest neighbour search at scale).
        """
        u = self._user_map.get(user_id)
        if u is None:
            raise ValueError(f"User {user_id} not in training data.")

        scores = (
            self.mu
            + self.bu[u]
            + self.bi
            + self.U[u] @ self.V.T
        )
        item_ids = list(self._item_map.keys())
        df = pd.DataFrame({"item_id": item_ids, "score": scores})
        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" MATRIX FACTORIZATION (Funk SVD) — DEMO")
    print("=" * 55)

    ratings          = load_ratings()
    train, test = train_test_split(ratings, test_size=0.2)
    print(f"Train: {len(train):,}  |  Test: {len(test):,}\n")

    model = FunkSVD(n_factors=50, n_epochs=15, lr=0.005, reg=0.02)
    model.fit(train, val=test)

    print(f"\nFinal Test RMSE: {model.evaluate(test):.4f}")

    test_user = train["user_id"].iloc[0]
    recs      = model.recommend(user_id=test_user, n=10)
    print(f"\nTop-10 for user {test_user}:")
    print(recs.to_string(index=False))
