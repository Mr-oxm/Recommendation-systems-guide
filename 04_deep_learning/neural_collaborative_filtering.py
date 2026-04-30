"""
neural_collaborative_filtering.py
──────────────────────────────────
Neural Collaborative Filtering (NCF)
He et al., 2017 — "Neural Collaborative Filtering" (WWW 2017)
https://arxiv.org/abs/1708.05031

CONCEPT
───────
  Classic MF computes affinity as a dot product: r̂(u,i) = uᵀv
  But dot product is limited — it can't model complex non-linear
  user-item interactions.

  NCF replaces the dot product with a MULTI-LAYER PERCEPTRON (MLP):
    r̂(u,i) = σ(MLP([eᵤ ⊕ eᵢ]))
  where eᵤ, eᵢ are user/item embedding vectors, ⊕ is concatenation.

  Best version = NeuMF (Neural Matrix Factorization):
    • Generalized MF (GMF) branch: element-wise product
    • MLP branch: deep concatenation
    • Final output: concat(GMF, MLP) → sigmoid

ARCHITECTURE
────────────
  User ──→ Embedding ──┬──→ GMF (element-wise ×) ──┐
                        │                            ├──→ Linear → sigmoid → r̂
  Item ──→ Embedding ──┴──→ MLP ([concat] →         │
                              [Dense layers])  ──────┘

TRAINING (Negative Sampling)
──────────────────────────────
  Treat recommendation as BINARY CLASSIFICATION:
    • Observed interactions → label 1
    • Randomly sampled unobserved → label 0 (4 negatives per positive)
  Loss = Binary Cross-Entropy
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════

class InteractionDataset(Dataset):
    """
    Binary classification dataset with negative sampling.
    For each positive (user, item) pair, we sample `n_neg` negatives.
    """

    def __init__(
        self,
        ratings:   pd.DataFrame,
        all_items: List[int],
        n_neg:     int = 4,
        seed:      int = 42,
    ):
        self.rng = np.random.default_rng(seed)
        positives = ratings[["user_id", "item_id"]].values

        item_set = set(all_items)
        rows = []
        for u, i in positives:
            rows.append((u, i, 1.0))                 # positive
            # Negative sample n_neg items
            seen = set(ratings[ratings["user_id"] == u]["item_id"])
            neg_pool = list(item_set - seen)
            negs = self.rng.choice(neg_pool, min(n_neg, len(neg_pool)), replace=False)
            for n in negs:
                rows.append((u, n, 0.0))

        self.data = np.array(rows, dtype=np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        u, i, label = self.data[idx]
        return (
            torch.tensor(int(u), dtype=torch.long),
            torch.tensor(int(i), dtype=torch.long),
            torch.tensor(label,  dtype=torch.float32),
        )


# ═══════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════

class NeuMF(nn.Module):
    """
    Neural Matrix Factorization (NeuMF) combining GMF and MLP.

    Parameters
    ----------
    n_users    : Total number of users
    n_items    : Total number of items
    emb_dim    : Embedding size for both GMF and MLP paths
    mlp_layers : Hidden layer sizes for the MLP path
    dropout    : Dropout probability for MLP layers
    """

    def __init__(
        self,
        n_users:    int,
        n_items:    int,
        emb_dim:    int       = 32,
        mlp_layers: List[int] = None,
        dropout:    float     = 0.2,
    ):
        super().__init__()
        if mlp_layers is None:
            mlp_layers = [64, 32, 16]

        # ── GMF embeddings ────────────────────────────────────────
        self.gmf_user_emb = nn.Embedding(n_users, emb_dim)
        self.gmf_item_emb = nn.Embedding(n_items, emb_dim)

        # ── MLP embeddings (separate set for flexibility) ─────────
        self.mlp_user_emb = nn.Embedding(n_users, emb_dim)
        self.mlp_item_emb = nn.Embedding(n_items, emb_dim)

        # ── MLP layers ────────────────────────────────────────────
        mlp_input_size = emb_dim * 2    # concat user + item vectors
        mlp_block = []
        in_size = mlp_input_size
        for out_size in mlp_layers:
            mlp_block += [
                nn.Linear(in_size, out_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_size = out_size
        self.mlp = nn.Sequential(*mlp_block)

        # ── Final output layer ────────────────────────────────────
        # GMF output = emb_dim; MLP output = last layer size
        concat_size = emb_dim + mlp_layers[-1]
        self.output_layer = nn.Linear(concat_size, 1)

        self._init_weights()

    def _init_weights(self):
        for emb in [self.gmf_user_emb, self.gmf_item_emb,
                    self.mlp_user_emb, self.mlp_item_emb]:
            nn.init.normal_(emb.weight, std=0.01)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
        nn.init.kaiming_uniform_(self.output_layer.weight)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns
        -------
        Tensor of shape (batch,) with values in (0, 1).
        """
        # GMF path: element-wise product of embeddings
        gmf_u = self.gmf_user_emb(user_ids)
        gmf_i = self.gmf_item_emb(item_ids)
        gmf_out = gmf_u * gmf_i                         # (batch, emb_dim)

        # MLP path: concatenate, then apply deep network
        mlp_u = self.mlp_user_emb(user_ids)
        mlp_i = self.mlp_item_emb(item_ids)
        mlp_input = torch.cat([mlp_u, mlp_i], dim=1)   # (batch, 2*emb_dim)
        mlp_out = self.mlp(mlp_input)                   # (batch, last_layer_size)

        # Fuse and predict
        combined = torch.cat([gmf_out, mlp_out], dim=1)
        logit    = self.output_layer(combined).squeeze(1)
        return torch.sigmoid(logit)


# ═══════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════

class NCFTrainer:
    def __init__(
        self,
        n_factors:  int   = 32,
        mlp_layers: list  = None,
        epochs:     int   = 10,
        lr:         float = 1e-3,
        batch_size: int   = 512,
        n_neg:      int   = 4,
        dropout:    float = 0.2,
    ):
        self.n_factors  = n_factors
        self.mlp_layers = mlp_layers or [64, 32, 16]
        self.epochs     = epochs
        self.lr         = lr
        self.batch_size = batch_size
        self.n_neg      = n_neg
        self.dropout    = dropout

        self.model:    Optional[NeuMF] = None
        self._user_map: dict = {}
        self._item_map: dict = {}

    def fit(self, ratings: pd.DataFrame) -> "NCFTrainer":
        users = sorted(ratings["user_id"].unique())
        items = sorted(ratings["item_id"].unique())
        self._user_map = {u: i for i, u in enumerate(users)}
        self._item_map = {v: j for j, v in enumerate(items)}

        # Re-encode ids
        enc = ratings.copy()
        enc["user_id"] = enc["user_id"].map(self._user_map)
        enc["item_id"] = enc["item_id"].map(self._item_map)

        dataset    = InteractionDataset(enc, list(self._item_map.values()), self.n_neg)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = NeuMF(
            n_users=len(users), n_items=len(items),
            emb_dim=self.n_factors, mlp_layers=self.mlp_layers,
            dropout=self.dropout,
        ).to(DEVICE)

        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.BCELoss()

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for u_batch, i_batch, labels in dataloader:
                u_batch = u_batch.to(DEVICE)
                i_batch = i_batch.to(DEVICE)
                labels  = labels.to(DEVICE)

                preds = self.model(u_batch, i_batch)
                loss  = criterion(preds, labels)

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            print(f"  Epoch {epoch+1:2d}/{self.epochs}  BCE Loss: {avg_loss:.4f}")

        print("✅ NeuMF training complete.")
        return self

    def recommend(self, user_id: int, n: int = 10, seen: Optional[set] = None) -> pd.DataFrame:
        u = self._user_map.get(user_id)
        if u is None:
            raise ValueError(f"User {user_id} not in training set.")

        self.model.eval()
        with torch.no_grad():
            all_items = torch.tensor(
                list(self._item_map.values()), dtype=torch.long
            ).to(DEVICE)
            user_t = torch.full((len(all_items),), u, dtype=torch.long).to(DEVICE)
            scores = self.model(user_t, all_items).cpu().numpy()

        item_ids = list(self._item_map.keys())
        df = pd.DataFrame({"item_id": item_ids, "score": scores})
        if seen:
            df = df[~df["item_id"].isin(seen)]
        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(f" NEURAL COLLABORATIVE FILTERING (NeuMF) — DEMO")
    print(f" Device: {DEVICE}")
    print("=" * 55)

    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    print(f"\nLoaded {len(ratings):,} ratings")

    trainer = NCFTrainer(n_factors=32, epochs=5, batch_size=256, n_neg=4)
    trainer.fit(ratings)

    test_user = ratings["user_id"].iloc[0]
    seen      = set(ratings[ratings["user_id"] == test_user]["item_id"])
    recs      = trainer.recommend(test_user, n=10, seen=seen)
    print(f"\nTop-10 NeuMF recs for user {test_user}:")
    print(recs.to_string(index=False))
