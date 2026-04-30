# Math Foundations — Recommendation Systems

## 1. Similarity Measures

### Cosine Similarity
$$\cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_i A_i B_i}{\sqrt{\sum_i A_i^2} \cdot \sqrt{\sum_i B_i^2}}$$

- Range: [-1, 1]
- Independent of vector magnitude
- Standard for sparse, high-dimensional vectors (TF-IDF, embeddings)

### Pearson Correlation
$$r(u,v) = \frac{\sum_{i \in I_{uv}} (r_{ui} - \bar{r}_u)(r_{vi} - \bar{r}_v)}{\sqrt{\sum_{i \in I_{uv}} (r_{ui} - \bar{r}_u)^2} \cdot \sqrt{\sum_{i \in I_{uv}} (r_{vi} - \bar{r}_v)^2}}$$

Where $I_{uv}$ = items rated by both u and v.  
Mean-centering removes individual rating bias.

### Jaccard Index (for sets)
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

Best for implicit feedback where you only know "interacted" or "not".

---

## 2. Matrix Factorization

### Basic MF
$$R \approx U \cdot V^\top$$

Where:
- $R \in \mathbb{R}^{m \times n}$ — rating matrix (m users, n items)
- $U \in \mathbb{R}^{m \times k}$ — user latent factors
- $V \in \mathbb{R}^{n \times k}$ — item latent factors

### Full Model with Biases
$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{u}_u^\top \mathbf{v}_i$$

### Loss Function
$$\mathcal{L} = \sum_{(u,i) \in \mathcal{D}} (r_{ui} - \hat{r}_{ui})^2 + \lambda (\|\mathbf{u}_u\|^2 + \|\mathbf{v}_i\|^2 + b_u^2 + b_i^2)$$

### SGD Updates
$$e_{ui} = r_{ui} - \hat{r}_{ui}$$
$$b_u \leftarrow b_u + \alpha(e_{ui} - \lambda b_u)$$
$$b_i \leftarrow b_i + \alpha(e_{ui} - \lambda b_i)$$
$$\mathbf{u}_u \leftarrow \mathbf{u}_u + \alpha(e_{ui} \mathbf{v}_i - \lambda \mathbf{u}_u)$$
$$\mathbf{v}_i \leftarrow \mathbf{v}_i + \alpha(e_{ui} \mathbf{u}_u - \lambda \mathbf{v}_i)$$

---

## 3. ALS (Alternating Least Squares)

Closed-form solution when fixing one set of factors:

**Fixing V (items), solving for $\mathbf{x}_u$ (user u):**
$$\mathbf{x}_u = (V^\top C^u V + \lambda I)^{-1} V^\top C^u \mathbf{p}_u$$

Where:
- $C^u = \text{diag}(c_{u1}, \ldots, c_{un})$ — diagonal confidence matrix per user
- $c_{ui} = 1 + \alpha \cdot r_{ui}$ — confidence weight
- $p_{ui} = \mathbf{1}[r_{ui} > 0]$ — binary preference

**Efficiency trick:** $V^\top C^u V = V^\top V + V^\top (C^u - I) V$  
Only the non-zero terms change — exploits sparsity.

---

## 4. Evaluation Metrics

### DCG and NDCG
$$DCG@K = \sum_{k=1}^{K} \frac{rel_k}{\log_2(k+1)}$$

$$NDCG@K = \frac{DCG@K}{IDCG@K}$$

Where $IDCG@K$ is the DCG of the ideal (perfect) ranking.

**Example:**  
Recommended = [A, B, C], Relevant = {A, C}

$$DCG = \frac{1}{\log_2 2} + \frac{0}{\log_2 3} + \frac{1}{\log_2 4} = 1.0 + 0 + 0.5 = 1.5$$

$$IDCG = \frac{1}{\log_2 2} + \frac{1}{\log_2 3} = 1.0 + 0.631 = 1.631$$

$$NDCG = 1.5 / 1.631 \approx 0.92$$

### MRR (Mean Reciprocal Rank)
$$MRR = \frac{1}{|U|} \sum_{u \in U} \frac{1}{\text{rank}_u}$$

Where $\text{rank}_u$ = position of first relevant item in u's recommendation list.

---

## 5. TF-IDF

$$TF(t, d) = \frac{f_{t,d}}{\sum_{t' \in d} f_{t',d}}$$

$$IDF(t, D) = \log \frac{N}{|\{d \in D : t \in d\}|}$$

$$TFIDF(t, d) = TF(t, d) \times IDF(t, D)$$

Where:
- $f_{t,d}$ = count of term t in document d
- $N$ = total number of documents
- Denominator of IDF = number of documents containing t

---

## 6. Softmax Temperature (Two-Tower / NCF)

$$P(i | u) = \frac{\exp(\mathbf{u}^\top \mathbf{v}_i / \tau)}{\sum_j \exp(\mathbf{u}^\top \mathbf{v}_j / \tau)}$$

- $\tau \to 0$: distribution peaks sharply (winner-takes-all)
- $\tau \to \infty$: uniform distribution
- Typical in production: $\tau \in [0.05, 0.2]$

---

## 7. MMR (Maximal Marginal Relevance) for Diversity

$$\text{MMR}(i) = \lambda \cdot \text{relevance}(u, i) - (1 - \lambda) \cdot \max_{j \in S} \text{sim}(i, j)$$

Where $S$ = already selected items.  
Pick item with highest MMR at each step until top-K filled.

- $\lambda = 1$ → pure relevance ranking
- $\lambda = 0$ → pure diversity (no redundancy)
- $\lambda = 0.5$ → typical production setting
