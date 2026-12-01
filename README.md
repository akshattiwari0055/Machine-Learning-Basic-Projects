# Machine Learning Basic Projects

A collection of foundational Machine Learning projects built in Python using Jupyter Notebooks, focusing on Exploratory Data Analysis (EDA), data cleaning, feature engineering, preprocessing, and regression modeling.

---

## Repository Structure

```text
├── Machine Learning Project 1.ipynb   # Medical Insurance Cost Prediction (EDA + Linear Regression)
├── insurance.csv                      # Dataset for Project 1 (1,338 rows × 7 columns)
├── Machine Learning Project 2.ipynb   # Heart Disease Dataset (EDA + Data Preprocessing)
├── heart.csv                          # Dataset for Project 2 (918 rows × 12 columns)
└── README.md
```

---

## Projects Overview

### 1. Medical Insurance Cost Prediction
- **Notebook:** `Machine Learning Project 1.ipynb`
- **Dataset:** `insurance.csv` (1,338 rows, 7 columns: `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`)
- **Objective:** Predict individual medical insurance charges based on demographic and health attributes.
- **Key Steps:**
  - **EDA:** Distribution plots (histograms with KDE), outlier inspection (boxplots), categorical countplots (`children`, `sex`, `smoker`), and correlation heatmap.
  - **Data Cleaning & Preprocessing:** Removed duplicate rows, mapped binary features (`sex` → `is_female`, `smoker` → `is_smoker`), and applied one-hot encoding to `region`.
  - **Feature Engineering & Selection:** Created `bmi_category` (`Underweight`, `Normal`, `Overweight`, `Obese`), standardized numeric features (`age`, `bmi`, `children`) with `StandardScaler`, and performed feature selection using Pearson correlation and Chi-Square (`chi2_contingency`) tests.
  - **Modeling & Evaluation:** Trained a `LinearRegression` model (80/20 train-test split, `random_state=42`) on 7 selected features (`age`, `bmi`, `children`, `is_smoker`, `region_southeast`, `is_female`, `bmi_category_Obese`):
    - **$R^2$ Score:** `0.8041`
    - **Adjusted $R^2$ Score:** `0.7988`

---

### 2. Heart Disease EDA & Preprocessing
- **Notebook:** `Machine Learning Project 2.ipynb`
- **Dataset:** `heart.csv` (918 rows, 12 columns: `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`, `HeartDisease`)
- **Objective:** Explore clinical features associated with heart disease and prepare a clean, scaled dataset for machine learning models.
- **Key Steps:**
  - **EDA:** Checked data types, missing values, duplicates, and `HeartDisease` class distribution; visualized feature distributions (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`), categorical relationships (`Sex`, `ChestPainType`, `FastingBS`), box/violin plots against `HeartDisease`, and a correlation heatmap.
  - **Data Cleaning & Preprocessing:** Imputed invalid `0` values in `Cholesterol` and `RestingBP` using their non-zero column means, applied one-hot encoding (`pd.get_dummies(..., drop_first=True)`), and standardized numeric columns (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) using `StandardScaler`.

---

## Tech Stack
- **Language:** Python 3
- **Libraries:** `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`

---

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/akshattiwari0055/Machine-Learning-Basic-Projects.git
   cd Machine-Learning-Basic-Projects
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
   Open either `Machine Learning Project 1.ipynb` or `Machine Learning Project 2.ipynb` and run the cells.
