# Why is the soft silhouette negative at epoch 0? (DCSS, EMNIST-MNIST)

**Question (from advisor):** In `DCSS_Demo.ipynb`, epoch 0 prints a negative SSil. Why?

**Verdict so far:** It comes from the nature of the problem, not from a code mistake. We're working out the cause step by step.

**Checkpoint (2026-12-19):** Steps 1 and 2 are done. Step 3: Q1 to Q3 are done. **Next is Step 3, Q4.** Mode: guide (mentor: Claude asks the questions, the user answers, Claude checks).

---

## Code changes made (`Autoencoder.py`, `train_autoencoder` only)

| Line | Change |
|---|---|
| `:175` | New `sum_scaled_entropy = 0` |
| `:201` | `sum_entropy += mean_entropy.item()` (no λ) |
| `:202` | New `sum_scaled_entropy += self.entr_lambda * mean_entropy.item()` |
| `:203` | `sum_soft_silhouette += soft_sil.item()` (no λ) |
| `:222-223` | New `avg_soft_silhouette` and `avg_entropy` = sum / `len(self.dataloader)` (274 batches) |
| `:224` | The print now shows `Entropy` (λ-weighted sum, as before), `Avg Entropy`, `SSil` (plain sum) and `Avg SSil` |

The other two loops (`train_semi_supervised_autoencoder`, `train_semi_forces_autoencoder`) are unchanged. They still multiply SSil by λ.

The `Soft_Sil` column in `df_eval` (`:221`) now stores the sum without λ, so it's 100× larger than in older saved results.

### What each printed value is

| Print | What it is | Range (K = 10) |
|---|---|---|
| Cl L | Σ over batches of λ × (1 − s) | — |
| Entropy | Σ over batches of λ × `mean_entropy` | 0 – 9.10 |
| Avg Entropy | Average over batches of `mean_entropy` | 0 – 3.32 |
| SSil | Σ over batches of `soft_sil` | −274 – 274 |
| Avg SSil | Average over batches of `soft_sil` | −1 – 1 |

"Average over batches" means the average of the batch averages. The last batch (112 points) counts the same as a full one, but the difference is tiny.

---

## Current run (DCSS_Demo.ipynb, new prints)

| Ep | Avg Entropy | Avg SSil | ACC |
|---|---|---|---|
| 0 | 3.0130 | −0.0796 | 0.84 |
| 1 | 2.1432 | 0.0039 | 0.87 |
| 2 | 1.6227 | 0.1780 | 0.89 |
| 3 | 1.5039 | 0.2363 | 0.90 |
| 4 | 1.4522 | 0.2657 | 0.90 |

---

## Steps

### 1. Un-scale the epoch 0 numbers ✅
- Avg SSil at epoch 0 is about −0.08: negative, but small.
- Avg Entropy at epoch 0 is about 3.01. The maximum with K = 10 is log₂10 ≈ 3.32.

**Conclusions:**
- SSil is negative when entropy is at its highest.
- An average entropy close to the maximum means P is nearly uniform for (almost) all points. Strictly, the average only guarantees *most* points: the share below t bits is at most (3.32 − avg) / (3.32 − t). We accepted "almost all" as good enough for this argument.
- It's **not** because the RBF centres are at the same spot:
  - The centres start as the 10 separate k-means centroids (`Autoencoder.py:110-114`, called with `n_init=100`).
  - ACC at epoch 0 is 0.84, and ACC comes from the argmax of P (`Autoencoder.py:134`). If the centres were in one spot, ACC would be near chance.
  - So P is **flat but correctly ordered**: the correct cluster is usually the largest, only a little above the others.

**Side notes:**
- Entropy "in bits" just means log base 2 (`base=2` at `Autoencoder.py:195`, conversion at `Objectives.py:40`). It's a unit, not storage.
- For one point the maximum is log₂K, reached when P is uniform. With K = 2 the maximum is 1, with K = 10 it's 3.32.
- K = 2 examples: [1, 0] → 0, [0.8, 0.2] → 0.7219, [0.5, 0.5] → 1.

### 2. Thought experiment: P exactly uniform (every P_I(xⱼ) = 1/K) ✅
Using `Objectives.py:12` (`alphas = distances @ soft_clustering`):
- What are all the a_I(xᵢ) for one point?
- Then what are b and s?

**Conclusion:** every a_I(xᵢ) = (1/K)·Σⱼ d(xᵢ, xⱼ), so all K values of a are equal. Then b_I = a_I, every s_I = 0, and s = 0.

### 3. P almost uniform, with small differences ⬅ in progress (next: Q4)
For one point you have K values of a that are all close together. b_I is the **minimum of the other K − 1** (`Objectives.py:16-21`). s_I = (b_I − a_I) / max(a_I, b_I) (`Objectives.py:23`).

The method: sort the a's for one point, e.g. a1 < a2 < a4 < a3.

- **Q1 ✅** Cluster with the smallest a: b is the second smallest a, so b − a > 0 and **s > 0**. It's the only positive one.
- **Q2 ✅** Every other cluster: **s < 0**.
- **Q3 ✅** 1 cluster positive, K − 1 negative.
- **Q4 ⬅ next** One positive against K − 1 negatives isn't enough on its own: the positive could be large and the negatives small. With the order a1 < a2 < a4 < a3 and `Objectives.py:23`:
  - Write s₁ and s₂ in terms of a1 and a2.
  - Compare their sizes (ignore the sign).
  - Without working it out exactly, is |s₃| bigger or smaller than |s₂|?
  - Each s_I is weighted by P_I(xᵢ) ≈ 1/K (Eq. 13, `Objectives.py:24`). Which sign wins the sum?

### 4. (Optional) Why P is so flat at the start
Not the centres (see Step 1). Look at:
- `RBF.py:48` (σ = exp(`log_sigmas`); `log_sigmas` starts at 0, `RBF.py:42`, and `kmeans_initialization` only sets the centres).
- `RBF.py:54` (the Gaussian).
- Temperature at `Autoencoder.py:75`.
- What does φ come out as for a point at distance ~3 from its nearest centre?

---

## Progress
- [x] Step 1
- [x] Step 2
- [ ] Step 3 (Q1 to Q3 done, Q4 next)
- [ ] Step 4 (optional)
