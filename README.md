# Multivariate Wearable-Sensor Activity Classifier

A multi-class classifier built for the CSL2010 Introduction to Machine Learning course project to predict 12 physical activities from five-second wearable sensor windows.

## Dataset Overview

- **Training set (`train.csv`):** 679 labeled windows collected across 5 subjects.
- **Test set (`test.csv`):** 403 unlabeled windows collected from 3 held-out subjects.
- **Input structure:** 23 sensor channels (chest, left ankle, and right lower arm) sampled at 50 Hz over 5 seconds (250 timesteps), yielding 5,750 numeric features (`t000_<channel>` to `t249_<channel>`) per window.
- **Target classes (12):** `standing`, `sitting`, `lying`, `walking`, `climbing_stairs`, `waist_bends`, `arm_elevation`, `knees_bending`, `cycling`, `jogging`, `running`, `jump_front_back`.

## Methodology

1. **Data Cleaning:** Normalized string-formatted decimal commas to standard floats, identified `9999` sentinel values as invalid sensor readings, and replaced them with `NaN`.
2. **Feature Engineering:** Grouped raw columns by sensor channel and computed 6 time-domain summary statistics per channel (`mean`, `std`, `min`, `max`, `median`, `rms`), compressing 5,750 raw signals into 138 features.
3. **Validation & Preprocessing:** Used an 80/20 stratified train-validation split (`random_state=42`). Fitted median imputation (`SimpleImputer`) strictly on the training split to prevent data leakage.
4. **Model Training:** Trained a balanced Random Forest classifier (`n_estimators=300`, `max_features="sqrt"`, `class_weight="balanced"`) on both raw imputed features and extracted statistical features, evaluating performance via validation accuracy, per-class precision/recall/F1, and confusion matrices.
5. **Submission Generation:** Retrained the final feature-based Random Forest model on the full preprocessed training dataset to generate `submission.csv`.

## Repository Contents

- `b25ec1043_tanish_iml_project.py`: End-to-end preprocessing, feature extraction, validation, model comparison, and prediction script.
- `submission.csv`: Final predicted activity labels formatted with `id` and `target` columns.

## Dependencies

- Python 3
- `numpy`
- `pandas`
- `scikit-learn`
- `matplotlib`
