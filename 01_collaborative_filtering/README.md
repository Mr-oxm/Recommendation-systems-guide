# Collaborative Filtering — In-Depth Guide

## What is Collaborative Filtering?

> **Core idea:** Use the collective behaviour of many users to make predictions for an individual user.
> "People who liked what you liked also liked X → you'll probably like X."

No knowledge of item content is required — only interaction data.

---

## Types at a Glance

| Type | Approach | Scales to large catalogues? | Cold start? |
|------|----------|-----------------------------|-------------|
| **User-User CF** | Find similar users, borrow their ratings | ❌ Poor | ❌ Poor |
| **Item-Item CF** | Find similar items, predict from user history | ✅ Better | ⚠️ Partial |
| **Matrix Factorization (SVD, ALS)** | Decompose rating matrix into latent factors | ✅ Good | ⚠️ Partial |
| **Neural CF (NCF, Two-Tower)** | Replace dot product with deep network | ✅ Best | ✅ With side features |

---

## 1. User-Based CF (Memory-Based)

### When to use
- Small-to-medium datasets (< 100K users)
- You need interpretability ("Users like you also liked…")
- You want a quick no-training baseline

### Step-by-step

```
Step 1:  Build the rating matrix R (users × items)
         Each cell R[u][i] = star rating (or 0 if not rated)

Step 2:  Compute user similarity
         sim(u, v) = Pearson correlation over co-rated items

Step 3:  Find K nearest neighbours of target user u

Step 4:  Predict rating for item i:
         r̂(u,i) = r̄ᵤ +  Σ sim(u,v) · (rᵥᵢ - r̄ᵥ)
                          v ∈ Nᵢ(u)
                          ──────────────────────────
                          Σ |sim(u,v)|
                          v ∈ Nᵢ(u)

Step 5:  Recommend top-N items with highest predicted rating
```

### Complexity
- Pre-compute similarity matrix: **O(n²·m)** where n = users, m = items
- Online recommendation: **O(k·m)** per user

---

## 2. Item-Based CF

### Why item-based often beats user-based
- Items are more static than users — item similarity is stable
- Fewer items than users → smaller similarity matrix  
- Can be precomputed offline → fast serving

### Adjusted Cosine Similarity (standard for item-item)

```
adjcos(i,j) = Σᵤ (rᵤᵢ - r̄ᵤ)(rᵤⱼ - r̄ᵤ)
              ─────────────────────────────────────
              √[Σᵤ(rᵤᵢ-r̄ᵤ)²] · √[Σᵤ(rᵤⱼ-r̄ᵤ)²]
```

Why subtract user mean `r̄ᵤ`? Because a "5" from a harsh rater ≠ a "5" from a lenient rater.

---

## 3. Matrix Factorization (Funk SVD)

### The key insight
A rating matrix R is **low-rank**: most ratings can be explained by a small number of latent factors (e.g., "action preference", "indie preference", "recency preference").

```
R (n_users × n_items) ≈ U · Vᵀ
  U = (n_users × k)  — user latent vectors
  V = (n_items × k)  — item latent vectors
  k = latent dimensions (hyperparameter, e.g. 50)
```

### Objective

```
Minimise:
L = Σ(u,i)∈D [rᵤᵢ - (μ + bᵤ + bᵢ + uᵤᵀvᵢ)]²  +  λ(‖uᵤ‖² + ‖vᵢ‖² + bᵤ² + bᵢ²)
```

Where:
- `μ`  = global mean rating  
- `bᵤ` = user bias (do they rate generously?)  
- `bᵢ` = item bias (is this item generally well-liked?)  
- `λ`  = L2 regularisation to prevent overfitting

### SGD update rule per training example

```python
error = r[u,i] - predict(u, i)

b_u += lr * (error - reg * b_u)
b_i += lr * (error - reg * b_i)
U[u] += lr * (error * V[i] - reg * U[u])
V[i] += lr * (error * U[u] - reg * V[i])
```

---

## 4. ALS for Implicit Feedback

### The implicit feedback model (Hu, Koren & Volinsky 2008)

Instead of star ratings, we have confidence-weighted preferences:

```
r[u,i] = raw signal (clicks, play time, purchase count)

p[u,i] = 1 if r[u,i] > 0  else  0   (binary preference)
c[u,i] = 1 + α · r[u,i]              (confidence weight)

Objective:
L = Σ c[u,i] · (p[u,i] - xᵤᵀ yᵢ)²  +  λ(Σ‖xᵤ‖² + Σ‖yᵢ‖²)
```

### Why ALS instead of SGD?
- Fixing one variable at a time allows a **closed-form solution**
- Highly parallelisable → scales to Spotify/Netflix scale
- ALS closed form (fixing Y, solving for xᵤ):

```
xᵤ = (Yᵀ Cᵤ Y + λI)⁻¹ Yᵀ Cᵤ pᵤ
```

---

## Key Hyperparameters

| Hyperparameter | Typical range | Effect |
|----------------|--------------|--------|
| K (neighbours) | 10–50 | More = smooth but slower |
| k (latent dim) | 20–200 | More = expressive but overfit risk |
| λ (regularisation) | 0.001–0.1 | Higher = more regularised |
| learning rate | 0.001–0.01 | Lower = stable but slow |
| α (ALS confidence) | 20–100 | Higher = trust implicit clicks more |

---

## Files in this section

| File | Algorithm | Feedback type |
|------|-----------|--------------|
| `user_based_cf.py` | User-User CF | Explicit (ratings) |
| `item_based_cf.py` | Item-Item CF | Explicit (ratings) |
| `matrix_factorization_svd.py` | Funk SVD + biases | Explicit (ratings) |
| `als_implicit.py` | ALS | Implicit (clicks, views) |
