# 🏠 California Housing Price Prediction

An end-to-end Machine Learning project that predicts median house prices in California using structured data and a complete preprocessing + modeling pipeline.

---

## 🧱 Project Overview

This project builds a **production-style ML pipeline** to predict California median house prices. It includes data preprocessing, stratified sampling, advanced model training, evaluation, and model persistence.

Key features:
- Stratified Train-Test split
- Numeric and Categorical preprocessing using pipelines
- Cross-validation for model evaluation
- Saving and loading models with Joblib

---

## 📊 Dataset Details

The dataset contains housing information from California, including:

| Feature | Description |
|---------|-------------|
| `median_income` | Median income in block group |
| `total_rooms` | Total rooms in block group |
| `ocean_proximity` | Categorical feature indicating relative proximity to ocean |
| and more... | ... |

Target variable:
- `median_house_value`

---

## 🛠️ How to Use

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/amanrohilla23/House-price-predication.git
cd House-price-predication
