# 🌊 Flood Prediction using Machine Learning

Predicts the probability of a flood from 20 environmental and infrastructure factors (monsoon intensity, deforestation, urbanization, drainage systems, dam quality and more). It compares five models on regression (flood probability) and on classification (high or low flood risk).

▶️ **Open in Colab:** [FLOOD_PREDICTION_FINAL.ipynb](https://colab.research.google.com/github/LaxmikantRakhade/Flood-Prediction-MACHINE_LEARNING_PROJECT/blob/main/FLOOD_PREDICTION_FINAL.ipynb). It runs as is, and loads the dataset from this repo.

---

## 🔍 Key finding

While checking why Linear Regression scored a perfect R² = 1.0, I found that the target is an exact formula:

```
FloodProbability = 0.005 × (sum of all 20 features)
```

- Every feature has the same weight (0.005) and the intercept is 0, so this is a **synthetic dataset**.
- The perfect score is **not data leakage**: the test rows are never seen in training, and the relationship is exactly linear.
- This explains the results: **linear models are perfect**, while tree models (Decision Tree, Random Forest) score lower, because they split one feature at a time and can only approximate a sum of 20 features with steps.

---

## 📊 Dataset

- **50,000 rows**, 20 features + target (`FloodProbability`, from 0.285 to 0.725)
- No missing values or duplicate rows
- Classification label: **high risk** when `FloodProbability > 0.5` (47% of rows)

---

## 🔄 Workflow

1. Data loading and exploration (distribution, boxplot, correlations)
2. Recovering the formula behind the target
3. Regression with 5 models: 80:20 test split + 5-fold cross-validation
4. Classification with 5 models: stratified 80:20 split + 5-fold cross-validation, confusion matrices and ROC curves
5. Feature importance
6. A `predict_flood()` helper to try the final model on one region

Scaling is done inside scikit-learn pipelines, so it is fitted on training data only, and a fixed random seed makes every run reproducible.

---

## 📈 Results (test set, 10,000 rows)

**Regression (flood probability)**

| Model | R² | RMSE | MAE |
|---|---|---|---|
| **Linear Regression** ⭐ | **1.000** | 0.0000 | 0.0000 |
| SVM (SVR) | 0.987 | 0.0058 | 0.0042 |
| KNN | 0.775 | 0.0237 | 0.0186 |
| Random Forest | 0.729 | 0.0260 | 0.0205 |
| Decision Tree | 0.092 | 0.0475 | 0.0378 |

**Classification (high / low flood risk)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **1.000** | 1.000 | 1.000 | **1.000** | 1.000 |
| SVM (SVC) | 0.991 | 0.989 | 0.991 | 0.990 | 1.000 |
| Random Forest | 0.891 | 0.921 | 0.840 | 0.879 | 0.967 |
| KNN | 0.848 | 0.893 | 0.767 | 0.825 | 0.927 |
| Decision Tree | 0.692 | 0.677 | 0.660 | 0.669 | 0.691 |

Cross-validation scores are within about 0.01 of these. SVM is cross-validated on a 10,000-row sample for speed, so its CV scores are slightly lower (R² 0.970, F1 0.978). The notebook has the full tables.

---

## 💡 What I learned

- **Look at the data before picking a model.** A simple linear model beats Random Forest here, because the target is linear.
- **A perfect score needs an explanation.** I checked R² = 1.0 by recovering the formula instead of trusting it or hiding it.
- **Tree models struggle with additive targets** made of many features with equal weight.
- **Default hyperparameters can silently fail.** SVR's default `epsilon=0.1` is larger than the target's spread (std 0.05), so it learned from only about 70 rows and scored R² = 0.72. Setting `epsilon=0.01` raised it to 0.987.
- **Pipelines and cross-validation** prevent test data from leaking into scaling, and show that the scores are stable.

## ⚠️ Limitations

- The dataset is synthetic. Real flood data is noisy, non-linear and depends on location and time, so these scores would not carry over to real-world use.
- The 0.5 threshold for "high risk" is a choice made for this project, not an official standard.

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Jupyter / Google Colab

---

## 🚀 Run locally

```bash
pip install -r requirements.txt
jupyter notebook FLOOD_PREDICTION_FINAL.ipynb
```

The dataset is in `datasets/flood.csv`. The notebook takes about 1 to 2 minutes to run.

---

## 📁 Notebooks

| Notebook | Description |
|---|---|
| `FLOOD_PREDICTION_FINAL.ipynb` | Final version: formula check, pipelines, cross-validation, regression and classification |
| `FLOOD_PREDICTION.ipynb` | Earlier working version (loads the data from Google Drive) |
| `FLOOD_PREDICTION_varun.ipynb` | Varun's version of the analysis (loads the data from Google Drive) |

---

## 👥 Team

- **Laxmikant Rakhade** · [LinkedIn](https://www.linkedin.com/in/laxmikant-rakhade2006/) · [GitHub](https://github.com/LaxmikantRakhade)
- **Varun**: contributor
