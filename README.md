# Machine Learning-Based Crop Yield Prediction for Kenyan Smallholder Farmers

**A Case Study of Maize in Trans Nzoia County, Kenya (2015–2024)**

## 1. Project Overview

Agricultural productivity is influenced by several environmental factors, including rainfall, temperature, and humidity. Unfavorable climatic conditions can affect crop development and contribute to variations in agricultural yields.

This research explores the application of machine learning techniques to maize yield prediction in Trans Nzoia County, Kenya, using historical agricultural yield records and climate data.

The study investigates the relationship between selected climatic variables and annual maize yield, evaluates different regression models, and examines the contribution of individual predictors using SHAP (SHapley Additive exPlanations).

The project also includes an interactive Streamlit application for exploring the research findings and illustrating model predictions.

## 2. Research Objectives

The study aims to:

1. Investigate the relationship between climatic conditions and maize yield in Trans Nzoia County.
2. Develop and evaluate machine learning regression models for maize yield prediction.
3. Compare the performance of machine learning models with Linear Regression.
4. Examine the relative contributions of selected climatic predictors using SHAP.

## 3. Dataset and Data Sources

The study uses annual observations covering **2015–2024**.

The datasets were obtained from the following sources:

| Data | Source | Description |
|---|---|---|
| Maize yield | Kenya National Bureau of Statistics (KNBS) and supporting agricultural data | Annual production and harvested area |
| Climate | NASA POWER | Daily climate estimates used to derive seasonal climate indicators |
| Soil | iSDAsoil | Topsoil characteristics for the study location |
| Supporting agricultural data | Kilimodata | Supporting agricultural information |

The target variable is **maize yield (tonnes per hectare)**, calculated using:

\[
\text{Yield (t/ha)} =
\frac{\text{Production (tonnes)}}{\text{Harvested Area (ha)}}
\]

The analysis focuses on the main rain-fed maize growing season, April to October.

## 4. Data Preparation and Feature Engineering

Data preparation involved:

- Inspecting and cleaning the source datasets.
- Verifying annual maize production and harvested area records.
- Calculating yield in tonnes per hectare.
- Extracting April–October climate observations.
- Calculating seasonal rainfall.
- Deriving Growing Degree Days (GDD) using a base temperature of 10°C.
- Calculating mean relative humidity.
- Integrating the prepared yield and climate datasets.

The final primary modeling dataset contains three climatic predictors:

| Feature | Description |
|---|---|
| `seasonal_rainfall_mm` | Total rainfall during April–October |
| `growing_degree_days` | Accumulated heat units above the 10°C base temperature |
| `mean_relative_humidity` | Average relative humidity during the growing season |

Soil characteristics were explored during the research but excluded from the final predictive models because the available soil information represented one sampling location and was static across the study period.

## 5. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand annual yield patterns, examine relationships between climatic variables and maize yield, and identify potential predictors.

Key observations included:

- Annual maize yield varied across the study period.
- The highest observed yield occurred in 2018, at approximately 5.09 tonnes per hectare.
- Mean annual yield was approximately 3.95 tonnes per hectare.
- Mean temperature showed a strong negative correlation with yield in the exploratory analysis.
- Relative humidity and seasonal rainfall showed positive correlations with yield.

The final modeling stage focused on seasonal rainfall, Growing Degree Days, and mean relative humidity.

## 6. Model Development and Evaluation

Five regression models were developed and evaluated:

1. Linear Regression
2. Random Forest Regressor
3. XGBoost Regressor
4. Support Vector Regression (SVR)
5. Partial Least Squares (PLS) Regression

### Validation Strategy

Leave-One-Year-Out Cross-Validation (LOYOCV) was used to evaluate model performance.

For each iteration, one year's observation was held out for testing while the remaining nine observations were used for training. This process was repeated until every year had served as the test observation.

### Evaluation Metrics

The models were assessed using:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of Determination (R²)

### Model Performance

The following results were obtained using the three primary climatic predictors:

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| **PLS Regression** | **0.4552** | **0.3331** | **0.1769** |
| Random Forest | 0.5089 | 0.3925 | -0.0286 |
| SVR | 0.5153 | 0.3850 | -0.0549 |
| XGBoost | 0.5284 | 0.3818 | -0.1089 |
| Mean Baseline | 0.5575 | 0.4242 | -0.2346 |
| Linear Regression | 0.6421 | 0.5027 | -0.6375 |

**PLS Regression achieved the best overall performance**, recording the lowest RMSE and MAE and the highest R² among the evaluated models.

However, its R² of 0.1769 indicates limited explanatory performance. The results should therefore be interpreted as exploratory rather than evidence of a reliable operational prediction system.

## 7. Model Interpretability Using SHAP

SHAP was used to examine the relative contribution of the three predictors to the selected PLS model's predictions.

The mean absolute SHAP values were:

| Feature | Mean Absolute SHAP Value |
|---|---:|
| Growing Degree Days | 0.172389 |
| Mean Relative Humidity | 0.113592 |
| Seasonal Rainfall | 0.078346 |

Growing Degree Days had the highest mean absolute SHAP value, followed by mean relative humidity and seasonal rainfall.

These values describe the relative contribution of each feature to model predictions. They do not establish causal relationships between climatic conditions and maize yield.

## 8. Streamlit Application

An interactive Streamlit application was developed to present the research findings.

The application includes five main sections:

- **Overview:** Introduction to the research and its key findings.
- **Data Explorer:** Exploration of the prepared climate and yield dataset.
- **Model Benchmark:** Comparison of model performance.
- **Feature Importance:** Exploration of SHAP-based feature contributions.
- **What-if Predictor:** An illustrative interface for exploring predictions under different climate conditions.

The application is a research prototype and has not been validated for operational agricultural decision-making.

## 9. Project Structure

```text
trans-nzoia-maize-yield-prediction/
│
├── data/
│   ├── raw/
│   │   ├── POWER_Point_Daily_20150101_20141231.csv
│   │   ├── trans_nzoia_soil_data.xlsx
│   │   └── yield_data.csv
│   │
│   └── processed/
│       ├── prepared_yield_data.csv
│       ├── prepared_soil_features.csv
│       ├── prepared_climate_yield_dataset.csv
│       ├── final_modeling_dataset.csv
│       ├── growing_season_window_comparison.csv
│       ├── model_evaluation_metrics.csv
│       ├── model_predictions.csv
│       ├── shap_feature_importance.csv
│       └── shap_values.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preparation_and_feature_engineering_CLEAN.ipynb
│   ├── 03_exploratory_data_analysis_and_model_preparation.ipynb
│   ├── 04_model_development_and_evaluation.ipynb
│   └── 05_research_findings_discussion_and_recommendations.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## 10. Installation and Setup

### Prerequisites

- Python 3
- Git
- pip

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd trans-nzoia-maize-yield-prediction
```

### Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 11. Research Limitations

The findings should be interpreted in light of the following limitations:

1. **Small sample size:** The study uses only ten annual observations, limiting the complexity of models that can be reliably evaluated.
2. **Climate data:** NASA POWER provides gridded climate estimates rather than direct measurements from individual local weather stations.
3. **Soil data:** Available soil information represents one location and does not capture spatial or annual soil variability across the county.
4. **Agricultural factors:** Other factors, including seed varieties, fertilizer application, pests, diseases, and farm management practices, were not incorporated into the final models.
5. **Crop growth stages:** Flowering-window dry-spell duration was not operationalized because year-specific planting and flowering dates were unavailable.
6. **Model validation:** LOYOCV provides an exploratory assessment but does not establish reliable generalization to future growing seasons.

## 12. Recommendations and Future Work

Future research could improve the study by:

- Incorporating longer historical records and additional annual observations.
- Collecting farm-level agricultural and management data.
- Obtaining more spatially representative soil measurements.
- Incorporating planting dates and crop growth-stage-specific climate indicators.
- Evaluating additional modeling approaches as more data become available.
- Expanding the research to other maize-producing counties in Kenya.
- Engaging farmers and agricultural extension officers in the development and evaluation of practical decision-support tools.

## 13. Conclusion

This research explored the use of machine learning to investigate the relationship between climatic conditions and maize yield in Trans Nzoia County, Kenya.

Among the five evaluated regression models, PLS Regression achieved the best overall performance using seasonal rainfall, Growing Degree Days, and mean relative humidity.

SHAP analysis identified Growing Degree Days as the most influential predictor in the selected model.

Although the findings demonstrate the potential of machine learning for agricultural data analysis, the limited number of observations and availability of supporting agricultural data restrict the conclusions that can be drawn.

The study provides an exploratory foundation for future research into data-driven approaches that could support agricultural planning and climate-informed decision-making for Kenyan smallholder farmers.

---

**Research Area:** Data Science | Machine Learning | Agricultural Analytics | Climate-Smart Agriculture

**Tools and Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, SHAP, Streamlit, Jupyter Notebook