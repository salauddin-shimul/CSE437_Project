# PCOS Clinical Risk Analysis & Machine Learning Prediction

A data-driven analysis and leakage-free machine learning pipeline for predicting **Polycystic Ovary Syndrome (PCOS)** from clinical, demographic, and hormonal lab data (`n = 541` patients, `42` features). Built for **CSE437: Data Science with Real World Data**.

---

## Key Highlights

- **Leakage-free supervised modeling:** Achieved **0.945 ± 0.008 AUROC** (AdaBoost) and **0.941 ± 0.007 AUROC** (Linear SVM) under 5-fold Stratified Cross-Validation, with all imputation, log-transforms, and scaling fit strictly inside each training fold.
- **Data-quality & preprocessing audit:** Identified and corrected **8 physiologically implausible data-entry errors** (e.g., FSH = `5052 mIU/mL`, pulse = `13 bpm`, blood pressure = `12/8 mmHg`) and fixed nominal category codes (`Blood Group`, `Cycle(R/I)`) via one-hot encoding.
- **Engineered clinical indicator:** Constructed an aggregate `Symptom_Score` separating PCOS-positive patients (`mean = 3.15`) from non-PCOS patients (`mean = 1.29`); inferential tests confirmed significant associations for AMH and Weight Gain (`p < 0.001`).
- **Methodological rigor:** Documented how extreme right-skewed hormone values artificially inflate K-Means silhouette (`~0.97` raw vs. `0.079` after `log1p` scaling) and explicitly addressed **diagnostic circularity** (follicle count and AMH are part of the Rotterdam diagnostic criteria).

---

## Dataset & Preprocessing Pipeline

- **Source:** Clinical PCOS dataset (`PCOS_data.csv`) — `541` patients, `32.7%` PCOS-positive (mild class imbalance), `67.3%` negative.
- **Split:** Stratified 80/20 train/test split (`432` train / `109` test) plus 5-fold Stratified Cross-Validation.
- **Column-aware `scikit-learn` `Pipeline`:**
  - **Continuous clinical features:** Median imputation + `RobustScaler`.
  - **Heavily right-skewed hormone/lab features (`skew > 2`):** `beta-HCG`, `FSH`, `LH`, `FSH/LH`, `TSH`, `AMH`, `PRL`, `PRG`, `RBS`, and `No. of abortions` → `log1p` transform before `RobustScaler`.
  - **Nominal category codes:** `Blood Group` and `Cycle(R/I)` → most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.

---

## Results

### 5-Fold Stratified Cross-Validation (Leakage-Free Full Pipelines)

| Model | AUROC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **AdaBoost (`n_estimators=100`)** | **0.945 ± 0.008** | 0.814 | 0.803 | 0.806 ± 0.041 |
| **Linear SVM (`class_weight="balanced"`)** | 0.941 ± 0.007 | 0.798 | **0.865** | 0.828 ± 0.037 |
| **Decision Tree (`max_depth=3`, tuned)** | 0.912 ± 0.043 | **0.815** | 0.848 | **0.829 ± 0.038** |

### Held-Out Test Set (`n = 109`)

| Model | AUROC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree (`max_depth=3`)** | **0.956** | **0.861** | 0.861 | 0.861 |
| **AdaBoost** | 0.947 | 0.842 | **0.889** | **0.865** |
| **Linear SVM (`balanced`)** | 0.925 | 0.738 | 0.861 | 0.795 |

### Visual Highlights

![Hold-out Test Metrics by Model](assets/model_comparison.png)

![5-Fold Stratified CV F1-Score Stability](assets/cv_f1_stability.png)

![Engineered Symptom Score vs PCOS](assets/symptom_score.png)

---

## Additional Analyses

- **Feature Selection (Train-Only RFE):** Top 10 predictors included `Follicle No. (L/R)`, `Avg. F size (L)`, `AMH (log)`, `FSH/LH (log)`, `PRL (log)`, `RBS (log)`, `Symptom_Score`, `Age`, and `Pregnant(Y/N)`. Zero one-hot `Blood Group` or `Cycle(R/I)` codes entered the top 10.
- **Continuous Target Regression:** Predicting average follicle count excluding directly correlated follicle/PCOS target columns yielded `R² = 0.136`, `MAE = 2.93`, `RMSE = 3.75`—an honest baseline showing demographic/lab predictors explain ~14% of follicle-count variance.
- **Unsupervised Learning & Pattern Mining:** PCA, t-SNE, K-Means (`silhouette = 0.079`), and custom K-Medoids (`silhouette = 0.035`) indicate PCOS manifests as a physiological spectrum rather than sharply separated clusters; FP-Growth mined co-occurring symptom patterns.

---

## Repository Structure

```text
CSE437_Project/
├── cse437_project_file.ipynb          # Complete EDA, preprocessing, modeling & evaluation notebook
├── PCOS_data.csv                      # Clinical dataset (541 patient records)
├── CSE437_group_6_report.pdf          # Full written project report
├── CSE437_group_6_presentation.pptx   # Project presentation slides
└── assets/                            # Exported plots for README visualization
```

## Limitations

- Single-site clinical dataset (`n = 541`), limiting external demographic generalization.
- Subjective binary symptom flags (`hair growth`, `skin darkening`, etc.).
- **Diagnostic circularity:** Follicle count and AMH are part of the Rotterdam criteria used to diagnose PCOS, so classifier performance partly reflects recognizing diagnostic criteria rather than pure pre-clinical risk prediction.

## Tech Stack

`Python` · `Pandas` · `NumPy` · `scikit-learn` · `SciPy` · `Matplotlib` · `Seaborn` · `Jupyter Notebook`