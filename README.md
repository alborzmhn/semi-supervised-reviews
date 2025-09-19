# Semi-Supervised Text Embedding and Classification

This repository contains a Jupyter Notebook that demonstrates **semi-supervised learning (SSL)** for text classification using **Sentence Transformers** and **Word2Vec**.
The notebook walks through text vectorization, supervised baselines, and two SSL strategies: **Pseudo-Labeling** and **Active Learning**.

---

## Repository Structure

- `notebook.ipynb` → Main Jupyter Notebook with full workflow.
- `labeled-data.csv` → Dataset with labeled game reviews.
- `unlabeled-data.csv` → Dataset with unlabeled game reviews.
- `*.npy` → Precomputed embeddings (SentenceTransformer and Word2Vec).

---

## Workflow Overview

### 1. Text Vectorization

- **Sentence Embeddings** with `all-MiniLM-L6-v2` (Sentence-Transformers).
- **Word Embeddings** with Word2Vec.
- **Dimensionality Reduction** with PCA for visualization.

### 2. Baseline (Supervised)

- Random Forest classifier trained only on labeled embeddings.
- Evaluation using accuracy, precision, recall, F1, MAE, MSE, R².

### 3. Semi-Supervised Learning

- **Pseudo-Labeling**:

  - Train on small labeled set.
  - Predict on unlabeled data, keep high-confidence predictions as pseudo-labels.
  - Retrain iteratively with expanded dataset.
- **Active Learning**:

  - Model interactively selects the most **informative unlabeled samples**.
  - Query strategies: Least confidence, margin sampling, entropy-based.
  - Human oracle provides labels, model retrains with new labeled set.

### 4. Evaluation

- Compare **Baseline**, **Pseudo-Labeling**, and **Active Learning**.
- Metrics: Accuracy, F1-score, ROC-AUC, learning curves.
- Discussion of trade-offs and pitfalls of each SSL method.

---

## Results

- **Baseline**: Limited by small labeled dataset.
- **Pseudo-Labeling**: Improved performance when model confidence was reliable.
- **Active Learning**: Most label-efficient; achieved strong performance with fewer annotated samples.
