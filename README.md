# Corporate Bankruptcy Prediction

**Table of Contents**
1. [Overview](#overview)
2. [Project Goal](#project-goal)
3. [The Dataset](#the-dataset)
4. [Methodology & Architecture](#methodology--architecture)
5. [Model Performance](#model-performance)
6. [Interpretability with SHAP](#interpretability-with-shap)
7. [Installation & Usage](#installation--usage)

---

## Overview

This project builds an interpretable machine learning pipeline to predict corporate bankruptcy using historical financial ratios. By applying an XGBoost classifier balanced with SMOTE, the model identifies early warning signs of insolvency. The architecture prioritizes recall to minimize the financial risk of missed bankruptcies, while integrating SHAP values to provide clear, actionable explanations for every prediction.

## Project Goal

The primary objective is to build a robust binary classification model that accurately flags companies at high risk of going bankrupt. 

In financial risk modeling, missing a bankrupt company (a False Negative) is significantly more costly than incorrectly flagging a healthy company for a manual review (a False Positive). Therefore, the critical evaluation metric for this project is **Recall** (Sensitivity) for the minority class (Bankrupt).

## The Dataset

The project relies on a historical dataset of corporate financial metrics.

* **Size:** 6,819 instances (companies) with 96 distinct financial features.
* **Target Variable:** `Bankrupt?` (1 = Bankrupt, 0 = Healthy).
* **The Challenge:** The data is extremely imbalanced. Only ~3.2% of the companies in the dataset actually went bankrupt.

### Feature Engineering & Preprocessing
* **Cleaning:** Removed zero-variance features and standardized column names for programmatic access.
* **Scaling:** Applied `StandardScaler` to normalize the numerical features, ensuring baseline models evaluate weights correctly.
* **Balancing:** Addressed the severe class imbalance using **SMOTE** (Synthetic Minority Over-sampling Technique) on the training set, generating synthetic examples to create a 1:1 ratio of healthy to bankrupt samples for model training.

---

## Methodology & Architecture

The project explores two primary modeling approaches to establish value:

### 1. The Baseline: Logistic Regression
We established a baseline using a standard Logistic Regression model. While highly interpretable and computationally light, it struggled to capture the complex, non-linear relationships within the financial data, achieving a Recall of approximately 79.5%.

### 2. The Champion: XGBoost (Gradient Boosting)
To capture the underlying complexity of the financial variables, we engineered an **XGBoost Classifier**. 

* **Handling Imbalance (Algorithm Level):** In addition to SMOTE, we leveraged XGBoost's `scale_pos_weight` parameter to heavily penalize the model for missing bankruptcy cases, forcing the tree-building process to prioritize the minority class.
* **Hyperparameter Tuning:** Optimized tree depth, learning rate, and regularization parameters to prevent overfitting while maintaining high sensitivity.
* **Threshold Tuning:** Shifted the classification decision threshold down to 0.06 to maximize the recall rate for the bankrupt class.

---

## Model Performance

The tuned XGBoost model significantly outperformed the baseline, specifically in our targeted business metric.

| Metric | Logistic Regression (Baseline) | XGBoost (Tuned & Threshold Adjusted) |
| :--- | :--- | :--- |
| **Overall Accuracy** | 88% | 80% |
| **Precision (Bankrupt)**| 19% | 13% |
| **Recall (Bankrupt)** | **79.5%** | **90.9%** |

*Results based on unseen test data evaluation.*

**Conclusion:** The champion model successfully identifies 90.9% of all bankrupt companies. While Precision is comparatively low (resulting in a higher volume of false alarms), this is the optimal and expected trade-off for a conservative, early-warning financial system.

---

## Interpretability with SHAP

Machine learning in finance cannot operate as a "black box." To ensure stakeholders can trust and understand the model's reasoning, we integrated **SHAP (SHapley Additive exPlanations)**.

SHAP values map exactly how each feature contributes to the final prediction. The model identified the following primary drivers of bankruptcy risk:

1.  **Net Income to Total Assets (ROA):** Core profitability relative to total asset base.
2.  **ROA(A) before interest and % after tax:** A strict measure of operational efficiency.
3.  **ROA(B) before interest and depreciation after tax:** Highlighting the critical, overriding importance of sustained profitability.
4.  **Net worth/Assets:** The proportion of assets financed by shareholders, acting as a key indicator of dangerous leverage.
5.  **Continuous interest rate (after tax):** The cost of debt burdening the company.

Using SHAP waterfall plots, the pipeline can generate an individual report for *any specific company*, visually breaking down exactly which financial ratios are pulling its risk score into the danger zone.

---

## Installation & Usage

1. Clone the repository:
```bash
git clone [https://github.com/yourusername/corporate-bankruptcy-prediction.git](https://github.com/yourusername/corporate-bankruptcy-prediction.git)
cd corporate-bankruptcy-prediction
