# 🧠 Sentiment Analysis from Amazon Reviews

## 📌 Overview

This project performs **sentiment analysis** on Amazon product reviews.
The pipeline includes **data scraping**, **preprocessing**, **slang normalization**, **text labeling**, **feature engineering**, and **model training** using both **TF-IDF** and **BERT embeddings**.

The goal is to classify each review as either **positive** or **negative**.

---

## 🗂 Dataset Description

* **Raw Data:** ~400,000 Amazon reviews scraped from the web.
* **After Preprocessing:** 19,500 clean samples used.
* **Final Filtered Dataset:** 13,000 reviews labeled as `positive` or `negative`.
* **Output Dataset:** `data_clean.csv`

During preprocessing:

* Removed HTML tags, emojis, and special characters.
* Normalized **slang words** to formal equivalents.
* Used **word cloud visualization** to analyze frequent words.
* Saved the final preprocessed text into `dataset_labeled.csv`.

---

## ⚙️ Preprocessing & Feature Engineering

1. **Label Encoding:**
   Converted labels into numerical form (`negative` → 0, `positive` → 1).

2. **TF-IDF Vectorization:**

   * `max_features=120000`, `ngram_range=(1,3)`
   * Reduced using `SelectKBest(chi2, k=55000)` → then `TruncatedSVD(n_components=800)`
   * Final TF-IDF feature shape: `(13000, 800)`

3. **BERT Embedding Extraction:**

   * Model: `distilbert-base-uncased-finetuned-sst-2-english`
   * Extracted CLS and mean embeddings with weights (0.7 * CLS + 0.3 * Mean).
   * Reduced using PCA to 384 dimensions and standardized using `StandardScaler`.

4. **Combined Feature Matrix:**
   Concatenated TF-IDF (800) + BERT (384) → Total 1184 features per sample.

---

## 🧩 Model Architecture

A **stacking ensemble model** was built combining:

* **Base Models:**

  * `LinearSVC`
  * `LogisticRegression`
* **Final Meta-Model:**

  * `CatBoostClassifier` (GPU accelerated)

Training and testing split:

* Train: 9,750 samples
* Test: 3,250 samples

---

## 📊 Model Performance

| Metric        | Negative | Positive | Average            |
| ------------- | -------- | -------- | ------------------ |
| **Precision** | 0.91     | 0.92     | 0.92               |
| **Recall**    | 0.92     | 0.91     | 0.92               |
| **F1-Score**  | 0.92     | 0.91     | 0.92               |
| **Accuracy**  | —        | —        | **0.9151 (91.5%)** |

✅ The model demonstrates **high performance and balance** between both sentiment classes, achieving an **overall accuracy of 91.5%**.

---

## 💾 Artifacts Saved

All trained models and preprocessors are saved under the `./artifacts/` directory:

```
stacking_model.pkl
tfidf_vectorizer.pkl
tfidf_svd.pkl
bert_pca.pkl
bert_scaler.pkl
label_encoder.pkl
```

---

## 🚀 Usage

```python
# Load trained model and preprocessors
import joblib

model = joblib.load("artifacts/stacking_model.pkl")
tfidf = joblib.load("artifacts/tfidf_vectorizer.pkl")
svd = joblib.load("artifacts/tfidf_svd.pkl")
pca = joblib.load("artifacts/bert_pca.pkl")
scaler = joblib.load("artifacts/bert_scaler.pkl")
encoder = joblib.load("artifacts/label_encoder.pkl")

# Predict sentiment on new review text
text = ["This product works perfectly!"]
# (apply the same preprocessing + TF-IDF + BERT pipeline before prediction)
```

---

## 🧩 Dependencies

* Python 3.10+
* PyTorch
* Transformers
* Scikit-learn
* CatBoost
* Joblib
* Pandas, NumPy, Matplotlib

---

## 📈 Summary

This project showcases a **hybrid sentiment classification model** combining **traditional NLP (TF-IDF)** with **deep contextual embeddings (BERT)** and **ensemble learning** using **StackingClassifier**.
It efficiently merges classic and modern NLP techniques to achieve strong accuracy and robustness on large-scale Amazon review data.
