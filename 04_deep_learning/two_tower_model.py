"""
two_tower_model.py
──────────────────
Two-Tower (Dual Encoder) Model for Recommendation

CONCEPT
───────
  The architecture used by YouTube, Google Search, and most large-scale
  industry recommenders for CANDIDATE GENERATION.

  Two independent neural towers:
    • QUERY TOWER  (left):  encodes the user (user_id, features, history)
    • ITEM TOWER   (right): encodes the item (item_id, features)

  Final similarity = dot(user_embedding, item_embedding)

WHY TWO-TOWER?
──────────────
  At inference:
    – Pre-compute ALL item embeddings offline (once)
    – At request time, compute user embedding (once)
    – Use Approximate Nearest Neighbour (ANN) search to find top-K items
    → Scales to BILLIONS of items in milliseconds

TRAINING
────────
  In-batch negative sampling:
    • For each (user, item+) pair in a batch of size B:
    • The other B-1 items in the batch serve as negatives
    • Loss: softmax cross-entropy over dot products

  L = -Σᵢ log [ exp(uᵢ · vᵢ / τ) / Σⱼ exp(uᵢ · vⱼ / τ) ]
  where τ is a temperature hyperparameter.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════
# DATASET — Positive (user, item) pairs
# ═══════════════════════════════════════════════════════════════════

class TwoTowerDataset(Dataset):
    """Pairs of (user_id_enc, item_id_enc) from observed interactions."""

    def __init__(self, ratings: pd.DataFrame):
        self.data = ratings[["user_id", "item_id"]].values.astype(np.int64)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        u, i = self.data[idx]
        return torch.tensor(u, dtype=torch.long), torch.tensor(i, dtype=torch.long)


# ═══════════════════════════════════════════════════════════════════
# TOWER ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════

class Tower(nn.Module):
    """
    A single tower (user or item).
    Input: embedding lookup → MLP → L2-normalised output vector.

    Parameters
    ----------
    n_entities   : Vocabulary size (n_users or n_items)
    emb_dim      : Embedding dimension
    hidden_sizes : MLP hidden layer sizes
    output_dim   : Final embedding dimension (same for both towers!)
    dropout      : Dropout rate
    """

    def __init__(
        self,
        n_entities:   int,
        emb_dim:      int,
        hidden_sizes: List[int],
        output_dim:   int,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(n_entities, emb_dim)

        # Build MLP: emb_dim → h1 → h2 → output_dim
        layers      = []
        in_features = emb_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_features, h), nn.ReLU(), nn.Dropout(dropout)]
            in_features = h
        layers.append(nn.Linear(in_features, output_dim))
        self.mlp = nn.Sequential(*layers)

        nn.init.normal_(self.embedding.weight, std=0.01)

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        """
        Returns L2-normalised embeddings of shape (batch, output_dim).
        Normalisation ensures cosine similarity = dot product.
        """
        x = self.embedding(entity_ids)
        x = self.mlp(x)
        return F.normalize(x, p=2, dim=1)


# ═══════════════════════════════════════════════════════════════════
# TWO-TOWER MODEL
# ═══════════════════════════════════════════════════════════════════

class TwoTowerModel(nn.Module):
    """
    Dual encoder model for recommendation.

    Parameters
    ----------
    n_users, n_items : vocabulary sizes
    emb_dim          : raw embedding lookup dimension
    hidden_sizes     : MLP hidden sizes (same for both towers)
    output_dim       : final embedding dimension
    temperature      : τ for softmax temperature scaling (lower = sharper)
    """

    def __init__(
        self,
        n_users:      int,
        n_items:      int,
        emb_dim:      int       = 64,
        hidden_sizes: List[int] = None,
        output_dim:   int       = 32,
        temperature:  float     = 0.05,
        dropout:      float     = 0.1,
    ):
        super().__init__()
        hidden_sizes = hidden_sizes or [128, 64]

        self.user_tower = Tower(n_users, emb_dim, hidden_sizes, output_dim, dropout)
        self.item_tower = Tower(n_items, emb_dim, hidden_sizes, output_dim, dropout)
        self.temperature = temperature

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute similarity logits matrix.
        For a batch of size B, returns (B, B) logits.
        Row i = scores of user i vs all items in batch.
        Diagonal = positive pairs (correct match).
        """
        u_emb = self.user_tower(user_ids)   # (B, D)
        i_emb = self.item_tower(item_ids)   # (B, D)
        # Dot product — valid because both are L2-normalised
        logits = (u_emb @ i_emb.T) / self.temperature   # (B, B)
        return logits

    def encode_user(self, user_ids: torch.Tensor) -> torch.Tensor:
        """Inference: get user tower embedding."""
        return self.user_tower(user_ids)

    def encode_item(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Inference: get item tower embedding."""
        return self.item_tower(item_ids)


# ═══════════════════════════════════════════════════════════════════
# TRAINER
# ═══════════════════════════════════════════════════════════════════

class TwoTowerTrainer:
    """
    Trains TwoTowerModel using in-batch negatives.
    Labels = diagonal of [B, B] logits matrix → cross-entropy.
    """

    def __init__(
        self,
        emb_dim:      int   = 64,
        hidden_sizes: list  = None,
        output_dim:   int   = 32,
        temperature:  float = 0.05,
        epochs:       int   = 10,
        lr:           float = 1e-3,
        batch_size:   int   = 512,
        dropout:      float = 0.1,
    ):
        self.emb_dim      = emb_dim
        self.hidden_sizes = hidden_sizes or [128, 64]
        self.output_dim   = output_dim
        self.temperature  = temperature
        self.epochs       = epochs
        self.lr           = lr
        self.batch_size   = batch_size
        self.dropout      = dropout

        self.model: Optional[TwoTowerModel] = None
        self._user_map:  dict = {}
        self._item_map:  dict = {}
        self._item_embs: Optional[torch.Tensor] = None

    def fit(self, ratings: pd.DataFrame) -> "TwoTowerTrainer":
        users = sorted(ratings["user_id"].unique())
        items = sorted(ratings["item_id"].unique())
        self._user_map = {u: i for i, u in enumerate(users)}
        self._item_map = {v: j for j, v in enumerate(items)}

        enc = ratings.copy()
        enc["user_id"] = enc["user_id"].map(self._user_map)
        enc["item_id"] = enc["item_id"].map(self._item_map)

        dataset    = TwoTowerDataset(enc)
        dataloader = DataLoader(dataset, batch_size=self.batch_size,
                                shuffle=True, drop_last=True)

        self.model = TwoTowerModel(
            n_users=len(users), n_items=len(items),
            emb_dim=self.emb_dim, hidden_sizes=self.hidden_sizes,
            output_dim=self.output_dim, temperature=self.temperature,
            dropout=self.dropout,
        ).to(DEVICE)

        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # In-batch negatives: labels = identity (diagonal)
        labels_template = None

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for u_batch, i_batch in dataloader:
                u_batch = u_batch.to(DEVICE)
                i_batch = i_batch.to(DEVICE)

                logits = self.model(u_batch, i_batch)  # (B, B)

                B = logits.size(0)
                if labels_template is None or labels_template.size(0) != B:
                    labels_template = torch.arange(B, device=DEVICE)

                # Cross-entropy: correct item is at the diagonal position
                loss = F.cross_entropy(logits, labels_template)

                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            print(f"  Epoch {epoch+1:2d}/{self.epochs}  loss: {avg_loss:.4f}")

        # Pre-compute all item embeddings for fast ANN retrieval
        self._precompute_item_embeddings()
        print("✅ Two-Tower training complete.")
        return self

    def _precompute_item_embeddings(self):
        """
        Pre-compute item embeddings offline.
        At serving time: only recompute user embedding, then do ANN search.
        """
        self.model.eval()
        with torch.no_grad():
            all_items = torch.tensor(
                list(self._item_map.values()), dtype=torch.long
            ).to(DEVICE)
            self._item_embs = self.model.encode_item(all_items).cpu()

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Retrieve top-N items for a user via exact dot product search.
        (In production: swap for Faiss/ScaNN ANN search.)
        """
        u = self._user_map.get(user_id)
        if u is None:
            raise ValueError(f"User {user_id} not in training data.")

        self.model.eval()
        with torch.no_grad():
            u_tensor = torch.tensor([u], dtype=torch.long).to(DEVICE)
            u_emb    = self.model.encode_user(u_tensor).cpu()  # (1, D)

        # Dot product = cosine similarity (both L2-normalised)
        scores   = (self._item_embs @ u_emb.T).squeeze(1).numpy()
        item_ids = list(self._item_map.keys())

        df = pd.DataFrame({"item_id": item_ids, "score": scores})
        return df.sort_values("score", ascending=False).head(n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(f" TWO-TOWER MODEL — DEMO  |  Device: {DEVICE}")
    print("=" * 55)

    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    print(f"\nLoaded {len(ratings):,} ratings")

    trainer = TwoTowerTrainer(
        emb_dim=64, output_dim=32, temperature=0.07,
        epochs=5, batch_size=256, lr=1e-3,
    )
    trainer.fit(ratings)

    test_user = ratings["user_id"].iloc[0]
    recs      = trainer.recommend(test_user, n=10)
    print(f"\nTop-10 Two-Tower recs for user {test_user}:")
    print(recs.to_string(index=False))
