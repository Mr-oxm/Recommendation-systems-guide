# Scalability Strategies for Recommendation Systems

## The Scale Problem

| Users | Items | Interactions | Bottleneck |
|-------|-------|-------------|------------|
| 1K      | 100    | 10K      | None — any model works |
| 100K    | 10K    | 1M       | CF similarity matrix |
| 10M     | 1M     | 1B       | Training time, ANN retrieval |
| 1B+     | 100M+  | 100B+    | Everything — distributed training, approximate everything |

---

## 1. Approximating Similarity Search

### Exact search: O(n·d) per query — too slow at scale
### ANN (Approximate Nearest Neighbour): O(log n) to O(√n)

### Three main approaches

#### LSH (Locality Sensitive Hashing)
- Random projections create "buckets"
- Items in same bucket are likely similar
- Very fast but lower recall

```python
# Conceptual
def lsh_hash(vector, random_planes):
    return tuple(
        1 if vector @ plane > 0 else 0
        for plane in random_planes
    )
```

#### HNSW (Hierarchical Navigable Small World)
- Graph-based, navigates from coarse to fine
- Best accuracy/speed tradeoff in practice
- Used by Faiss, Milvus, Weaviate

#### Product Quantisation (PQ)
- Compress embedding from 512 floats → 64 bytes
- Enables storing 100M embeddings in RAM
- Slight accuracy loss, huge memory savings

### Industry ANN Libraries

| Library | Company | Notes |
|---------|---------|-------|
| `faiss` | Meta | GPU support, best speed |
| `scann` | Google | Best recall/speed tradeoff |
| `annoy` | Spotify | File-based, memory mapped |
| `hnswlib` | nmslib | HNSW implementation |
| `Milvus` | Zilliz | Full-service vector DB |

```python
# Faiss quick start
import faiss, numpy as np

d = 64       # embedding dimension
n = 1_000_000  # number of items

embeddings = np.random.randn(n, d).astype(np.float32)
faiss.normalize_L2(embeddings)  # for cosine similarity

index = faiss.IndexHNSWFlat(d, 32)   # 32 = HNSW M parameter
index.add(embeddings)

query = np.random.randn(1, d).astype(np.float32)
faiss.normalize_L2(query)
scores, indices = index.search(query, k=100)
```

---

## 2. Distributed Matrix Factorization

### Challenge: User-item matrices don't fit on one machine

### Distributed ALS (used at Spark / Databricks)
```python
# PySpark MLlib — runs on cluster
from pyspark.ml.recommendation import ALS

als = ALS(
    maxIter=15,
    rank=50,
    regParam=0.01,
    alpha=40,
    implicitPrefs=True,
    userCol="user_id",
    itemCol="item_id",
    ratingCol="weight",
)
model = als.fit(train_df)
recs  = model.recommendForAllUsers(10)
```

### Data parallelism in neural models
```
Mini-batch SGD on GPU clusters
AllReduce for gradient synchronisation (Horovod, PyTorch DDP)
```

---

## 3. Serving Architecture

### Pre-computation strategy
```
OFFLINE (batch, every hour/day):
  ┌───────────────────────────────────┐
  │ Retrain model                     │
  │ Pre-compute item embeddings       │
  │ Build ANN index                   │
  │ Store in cache (Redis/Memcached)  │
  └───────────────────────────────────┘

ONLINE (real-time, <100ms):
  ┌─────────────────────────────────────────────┐
  │ Encode user (lightweight user encoder)      │
  │ ANN search against pre-built item index     │
  │ Apply ranking model (with real-time feats)  │
  │ Apply business rules + diversity            │
  └─────────────────────────────────────────────┘
```

### Caching patterns
```
User-item scores too slow to compute at request time →
  1. Pre-compute top-1000 candidates for each user (stored in Redis)
  2. Real-time re-ranking using fresh features (context, time)
  3. Cache TTL = 1–24 hours depending on update frequency
```

---

## 4. Model Update Frequency

| Type | Update frequency | Technique |
|------|-----------------|-----------|
| Full retrain | Daily / Weekly | Offline batch |
| Fine-tune | Hourly | Online SGD |
| Embedding refresh | Hourly | Efficient ANN re-indexing |
| Business rule updates | Real-time | Config-based, no model retrain |

### Online learning (real-time model updates)
```
New interaction → feature computation → gradient step → updated weights
Challenges: concept drift, feedback loops, training stability
```

---

## 5. Feature Store

A feature store ensures that:
1. Features are computed once and reused across models
2. Training and serving use **identical** feature values (avoiding training-serving skew)

```
┌────────────────────────────────────────┐
│           FEATURE STORE                │
├──────────────────┬─────────────────────┤
│ Offline Store    │ Online Store        │
│ (historical)     │ (low-latency)       │
│ S3 / BigQuery    │ Redis / DynamoDB    │
└──────────────────┴─────────────────────┘
         ↑                    ↑
     Training             Serving
```

Popular feature stores: **Feast** (open source), **Tecton**, **Hopsworks**

---

## Scalability Anti-Patterns

| Anti-pattern | Problem | Fix |
|-------------|---------|-----|
| Computing user-user similarity online | O(n²) per request | Precompute + cache |
| Returning all items for CF | Scans entire catalogue | Use ANN or heuristic filtering |
| No fallback model | User gets errors when model fails | Popularity fallback |
| Single GPU training | Can't saturate data pipeline | Distributed (DDP, DeepSpeed) |
| Recomputing item embeddings per request | Wasteful | Pre-compute, refresh periodically |
