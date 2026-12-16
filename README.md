# 🌊 Flood Prediction using Machine Learning

Predicts the probability of a flood from 20 environmental and infrastructure factors (monsoon intensity, deforestation, urbanization, drainage systems, dam quality and more), and compares five machine learning models on both regression and classification.

▶️ **Open in Colab:** [FLOOD_PREDICTION_FINAL.ipynb](https://colab.research.google.com/github/LaxmikantRakhade/Flood-Prediction-MACHINE_LEARNING_PROJECT/blob/main/FLOOD_PREDICTION_FINAL.ipynb)

---

## 📊 Dataset

- **50,000 rows**, 20 features + target (`FloodProbability`)
- No missing values or duplicate rows
- Features are scaled with `StandardScaler` before training

---

## 🔄 Workflow

1. Data loading and exploration
2. Cleaning (duplicates, missing values) and visualisation (histogram, boxplot, correlation)
3. Train/test split (80:20 and 70:30) and feature scaling
4. Training 5 models: Linear Regression, KNN, Decision Tree, Random Forest, SVM
5. Evaluation with R², RMSE and MAE (regression)
6. Converting predictions to flood / no-flood (threshold 0.5) and evaluating with accuracy, precision, recall, F1, confusion matrices and ROC curves
7. Feature importance with Random Forest

---

## 📈 Results (80:20 split)

**Classification (flood / no flood)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Random Forest** ⭐ | **0.897** | 0.878 | 0.910 | **0.894** |
| KNN | 0.874 | 0.902 | 0.824 | 0.861 |
| SVM | 0.832 | 0.739 | 0.997 | 0.849 |
| Decision Tree | 0.693 | 0.677 | 0.672 | 0.675 |

**Regression (flood probability)**

| Model | R² |
|---|---|
| Linear Regression | 1.000 |
| KNN | 0.775 |
| Random Forest | 0.731 |
| SVM | 0.720 |
| Decision Tree | 0.110 |

> Linear Regression fits perfectly (R² = 1.0), which shows that in this dataset `FloodProbability` is a linear combination of the input features. Random Forest gives the best results on the flood / no-flood classification task.

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-Learn · Matplotlib · Seaborn · Google Colab

---

## 🚀 Run

Open the notebook in Google Colab using the link above, or locally:
```bash
pip install -r requirements.txt
jupyter notebook FLOOD_PREDICTION_FINAL.ipynb
```
The dataset is in `datasets/flood.csv`. Update the dataset path in the notebook if you are not using Google Drive.

---

## 📁 Notebooks

| Notebook | Description |
|---|---|
| `FLOOD_PREDICTION_FINAL.ipynb` | Final version with all models, metrics and comparisons |
| `FLOOD_PREDICTION.ipynb` | Earlier working version |
| `FLOOD_PREDICTION_varun.ipynb` | Varun's version of the analysis |

---

## 👥 Team

- **Laxmikant Rakhade** · [LinkedIn](https://www.linkedin.com/in/laxmikant-rakhade2006/) · [GitHub](https://github.com/LaxmikantRakhade)
- **Varun**: contributor
