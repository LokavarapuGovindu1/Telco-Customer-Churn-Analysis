[Uploading README (1).md…]()
# Telco Customer Churn Analysis

A machine learning project that analyzes customer churn behavior for a telecom company and builds classification models to predict which customers are likely to churn.

## 📌 Overview

Customer churn is a critical metric for subscription-based businesses. This project explores the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 21 features) to understand churn drivers and build predictive models.

## 📊 Dataset

- **Source:** WA_Fn-UseC_-Telco-Customer-Churn.csv
- **Rows:** 7,043 customers
- **Target variable:** `Churn` (Yes/No)
- **Features:** Demographics (gender, senior citizen, partner, dependents), account info (tenure, contract, payment method), and services subscribed (phone, internet, streaming, tech support, etc.)

## 🔍 Exploratory Data Analysis

Key findings from the EDA:

- **Contract type** is a strong churn driver — month-to-month customers churn far more than one/two-year contract customers.
- **Tenure** — newer customers are significantly more likely to churn than long-tenured ones.
- **Internet service** — Fiber optic customers show higher churn rates than DSL customers.
- **Payment method** — customers paying via electronic check churn more than those on automatic payment methods.
- **Monthly charges** — churned customers tend to have higher monthly charges on average.

## 🛠️ Data Preprocessing

- Removed `customerID` (non-predictive identifier)
- Fixed 11 blank `TotalCharges` values (new customers with 0 tenure) and converted to numeric
- Standardized `"No internet/phone service"` labels to `"No"`
- Binary-encoded Yes/No and gender columns
- One-hot encoded multi-category columns (`InternetService`, `Contract`, `PaymentMethod`)
- Scaled `tenure`, `MonthlyCharges`, `TotalCharges` with `MinMaxScaler`
- Applied **SMOTE** to address class imbalance in the training set

## 🤖 Models Trained

| Model | Accuracy |
|---|---|
| Support Vector Machine (SVC) | ~76.3% |
| Random Forest Classifier | ~77.9% |

Random Forest was selected as the final model, and feature importances were extracted to identify the top churn predictors (contract type, tenure, and monthly charges ranked highest).

## 📁 Project Structure

```
├── Telco_Customer_Churn_Analysis.ipynb   # Main notebook: EDA, preprocessing, modeling
├── random_forest_model.pkl               # Trained Random Forest model (pickled)
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/LokavarapuGovindu1/Telco-Customer-Churn-Analysis.git
cd Telco-Customer-Churn-Analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
Open `Telco_Customer_Churn_Analysis.ipynb` in Jupyter, Colab, or VS Code and run all cells. The dataset zip should be placed in the working directory (or update the path in the first cell).

### 4. Load the trained model
```python
import pickle

with open("random_forest_model.pkl", "rb") as f:
    model = pickle.load(f)

predictions = model.predict(X_new)
```

## 📈 Future Improvements

- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- Try gradient boosting models (XGBoost, LightGBM)
- Cross-validation for more robust performance estimates
- Deploy as a simple web app (Streamlit/Flask) for interactive churn prediction

## 👤 Author

**Lokavarapu Govindu**
- GitHub: [@LokavarapuGovindu1](https://github.com/LokavarapuGovindu1)
- Portfolio: [lokavarapu-govindu-portfolio.vercel.app](https://lokavarapu-govindu-portfolio.vercel.app)

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
