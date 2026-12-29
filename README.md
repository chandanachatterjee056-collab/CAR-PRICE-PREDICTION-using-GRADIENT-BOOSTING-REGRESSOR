# Used Car Price Prediction — Gradient Boosting Regressor

## 1. Project Overview

This project develops a supervised machine-learning regression pipeline to estimate the selling price of used cars in the Indian automotive market. It uses vehicle specifications and usage information to predict `selling_price` in Indian rupees (₹).

The primary model is **Gradient Boosting Regressor**. A **Random Forest Regressor** is trained as a comparison baseline. Both models are evaluated on the same held-out test set.

## 2. Problem Definition

Used-car prices depend on several interacting factors, including vehicle age, distance driven, brand/model, fuel type, transmission, mileage, engine capacity, and maximum power. The objective is to learn these relationships from historical listings and provide a data-driven estimate of a vehicle's selling price.

This is a **supervised continuous regression** problem because the target (`selling_price`) is numeric and continuous in meaning.

## 3. Dataset

**File:** `cardekho_imputated (4).csv`

The supplied dataset contains 15,411 rows and 14 columns. It includes a generated index column (`Unnamed: 0`), which is removed during loading. The target is `selling_price`.

| Column | Description |
|---|---|
| `car_name` | Full car name |
| `brand` | Vehicle manufacturer/brand |
| `model` | Car model |
| `vehicle_age` | Age of the vehicle in years |
| `km_driven` | Distance driven in kilometres |
| `seller_type` | Type of seller |
| `fuel_type` | Fuel used by the vehicle |
| `transmission_type` | Transmission category |
| `mileage` | Vehicle mileage |
| `engine` | Engine capacity in cc |
| `max_power` | Maximum engine power in BHP |
| `seats` | Number of seats |
| `selling_price` | Listed selling price in ₹ |

The dataset supplied for this project has no missing values in its initial inspection. The notebook still includes imputers so the training pipeline can handle missing values in future data.

`km_driven` is present in the actual CSV and is retained as a predictor. `car_name` is excluded from model input because `brand` and `model` already provide vehicle identity and the full-name field can introduce redundant high-cardinality categories.

## 4. Concepts and Techniques

- **Supervised regression:** Predicting a numeric selling price from labelled examples.
- **Exploratory Data Analysis (EDA):** Inspecting distributions, summary statistics, correlations, and relationships between vehicle features and price.
- **Preprocessing:** Median imputation for numerical columns and most-frequent imputation for categorical columns.
- **Categorical encoding:** One-hot encoding with `handle_unknown="ignore"` so unseen categories do not break inference.
- **Gradient Boosting:** Sequentially builds decision trees, with later trees correcting errors made by the existing ensemble.
- **Random Forest:** A bagged tree ensemble used as a baseline comparison.
- **Evaluation:** R², Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).
- **Explainability:** Tree-based feature importance to identify influential model inputs.

## 5. Tech Stack

- Python
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- joblib
- Jupyter Notebook / Google Colab

## 6. Implementation Workflow

1. Load the CSV and remove the generated index column.
2. Inspect dataset dimensions, data types, descriptive statistics, and missing values.
3. Explore the target distribution and feature relationships using plots.
4. Separate the target (`selling_price`) from input features.
5. Detect numerical and categorical columns from the dataset schema.
6. Split data into training (80%) and testing (20%) partitions.
7. Build a preprocessing and model pipeline.
8. Train Gradient Boosting and Random Forest models.
9. Compare R², MAE, and RMSE on the held-out test data.
10. Visualize actual-versus-predicted prices and residuals.
11. Plot and export feature importances.
12. Demonstrate prediction for a sample vehicle and save trained pipelines.

## 7. Model Configuration

The primary model uses `GradientBoostingRegressor` with:

- `n_estimators=250`
- `learning_rate=0.05`
- `max_depth=3`
- `min_samples_leaf=2`
- `loss="huber"`
- `random_state=42`

The baseline uses `RandomForestRegressor` with 250 trees and a fixed random state.

These are project starting parameters, not guaranteed optimal hyperparameters. Further tuning can be performed using `GridSearchCV` or `RandomizedSearchCV`.

## 8. Evaluation Metrics

- **MAE:** Average absolute prediction error, expressed in rupees. Lower is better.
- **RMSE:** Square root of mean squared error, expressed in rupees. It penalizes large errors more strongly than MAE. Lower is better.
- **R²:** Proportion of target variance explained by the model. Values closer to 1 indicate stronger fit; a negative value indicates performance worse than predicting the test-set mean.

The actual scores are generated when the notebook is run. They are deliberately not hard-coded in this README because results depend on the dataset and execution.

## 9. Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Create a new notebook.
3. Upload `used_car_price_prediction.py` or copy its complete code into one cell.
4. Run the cell.
5. When prompted, upload `cardekho_imputated (4).csv`.
6. Wait for EDA plots, model training, evaluation, and inference output.
7. The notebook saves trained models, metadata, metric tables, feature importance, and plots inside `used_car_model_outputs/`.
8. To download the output folder as a ZIP, run the final two download commands printed by the notebook.

## 10. Run Locally

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

Place the CSV in the same directory as the script, then run:

```bash
python used_car_price_prediction.py
```

The script is designed primarily for notebook/Colab use because it uses `display()` for rich tables and plots. If running as a plain Python script, add `from IPython.display import display` or replace `display(...)` with `print(...)`.

## 11. Inference Example

The notebook defines:

```python
predict_used_car_price(car_attributes)
```

Pass a dictionary containing all model input columns (all columns other than `selling_price` and `car_name`). The function applies the fitted preprocessing pipeline and returns the predicted selling price in rupees.

The pipeline is saved as:

- `used_car_model_outputs/gradient_boosting_used_car_pipeline.joblib`
- `used_car_model_outputs/random_forest_baseline_pipeline.joblib`

Load the primary model later with:

```python
import joblib
model = joblib.load("used_car_model_outputs/gradient_boosting_used_car_pipeline.joblib")
```

## 12. Output Artifacts

After execution, the output directory contains:

- `model_comparison.csv`
- `feature_importance.csv`
- `model_metadata.json`
- `gradient_boosting_used_car_pipeline.joblib`
- `random_forest_baseline_pipeline.joblib`
- EDA plots
- Actual-versus-predicted plot
- Residual distribution plot
- Feature-importance plot

## 13. Limitations and Future Improvements

- The data represents historical listings; market prices may change over time and across locations.
- Listing price may differ from the final negotiated transaction price.
- The dataset may not include condition, accident history, ownership count, service records, registration city, or insurance status.
- Feature importance describes model reliance, not causation.
- Improve generalization with hyperparameter tuning, cross-validation, location/condition features, and periodic retraining.
- Evaluate errors across price bands and vehicle segments, not only with aggregate metrics.

## 14. Disclaimer

Predictions are estimates based on patterns learned from the supplied dataset. They are not a certified vehicle valuation and should be considered alongside physical inspection, documentation, local market listings, and professional assessment.
