from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Trans Nzoia Maize Yield Research",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS AND RESEARCH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PRIMARY_DIR = BASE_DIR / "data" / "processed"

PRIMARY_METRICS = PRIMARY_DIR / "model_evaluation_metrics.csv"
PRIMARY_PREDICTIONS = PRIMARY_DIR / "model_predictions.csv"
PRIMARY_SHAP = PRIMARY_DIR / "shap_feature_importance.csv"
PRIMARY_SHAP_VALUES = PRIMARY_DIR / "shap_values.csv"
PRIMARY_DATA = PRIMARY_DIR / "prepared_climate_yield_dataset.csv"

FEATURES = [
    "seasonal_rainfall_mm",
    "growing_degree_days",
    "mean_relative_humidity",
]
TARGET = "yield_t_ha"

# Latest values from the final three-predictor PLS SHAP analysis.
# These are used if the exported SHAP importance file is unavailable or
# does not contain the expected three features.
FINAL_SHAP_VALUES = pd.DataFrame(
    {
        "Feature": [
            "growing_degree_days",
            "mean_relative_humidity",
            "seasonal_rainfall_mm",
        ],
        "Importance": [0.172389, 0.113592, 0.078346],
    }
)


# ============================================================
# COLOR PALETTE
# ============================================================

GREEN = "#285943"
DARK_GREEN = "#183D2C"
LIGHT_GREEN = "#E7EFE7"
CREAM = "#F8F6EF"
GOLD = "#C69B45"
TEXT = "#28362D"
MUTED = "#788579"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

    .stApp {{
        background-color: {CREAM};
        color: {TEXT};
        font-family: 'DM Sans', sans-serif;
    }}
    [data-testid="stSidebar"] {{ background-color: {DARK_GREEN}; }}
    [data-testid="stSidebar"] * {{ color: #F7F5ED; }}
    h1, h2, h3 {{
        font-family: 'Playfair Display', serif;
        color: {DARK_GREEN};
    }}
    [data-testid="stMetric"] {{
        background-color: #FFFFFF;
        border: 1px solid #E5E8DF;
        padding: 18px;
        border-radius: 12px;
    }}
    [data-testid="stMetricLabel"] {{ color: {MUTED}; }}
    [data-testid="stMetricValue"] {{ color: {DARK_GREEN}; }}
    div.stButton > button {{
        background-color: {GREEN};
        color: white;
        border-radius: 8px;
        border: none;
    }}
    div.stButton > button:hover {{
        background-color: {DARK_GREEN};
        color: white;
    }}
    .hero {{
        background: linear-gradient(120deg, #183D2C, #39704F);
        padding: 38px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
    }}
    .hero h1 {{ color: white; font-size: 38px; margin-bottom: 10px; }}
    .hero p {{ color: #E4EDE4; font-size: 16px; line-height: 1.7; }}
    .section-label {{
        color: {GOLD};
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        font-size: 11px;
    }}
    .note {{
        background-color: {LIGHT_GREEN};
        padding: 15px 18px;
        border-left: 4px solid {GREEN};
        border-radius: 5px;
        margin: 15px 0;
        color: {TEXT};
    }}
    footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data

def load_csv(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        return None


primary_metrics_raw = load_csv(str(PRIMARY_METRICS))
primary_predictions_raw = load_csv(str(PRIMARY_PREDICTIONS))
primary_shap_raw = load_csv(str(PRIMARY_SHAP))
primary_shap_values = load_csv(str(PRIMARY_SHAP_VALUES))
primary_data = load_csv(str(PRIMARY_DATA))


# ============================================================
# DATA PREPARATION HELPERS
# ============================================================

def find_column(df, candidates):
    if df is None:
        return None
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def standardize_metrics(df):
    if df is None or df.empty:
        return None

    result = df.copy()
    rename_map = {}

    for col in result.columns:
        lower = str(col).strip().lower().replace(" ", "_")
        if lower in ["model", "model_name"]:
            rename_map[col] = "Model"
        elif lower in ["rmse", "root_mean_squared_error"]:
            rename_map[col] = "RMSE"
        elif lower in ["mae", "mean_absolute_error"]:
            rename_map[col] = "MAE"
        elif lower in ["r2", "r_squared", "r2_score"]:
            rename_map[col] = "R2"

    result = result.rename(columns=rename_map)
    required = ["Model", "RMSE", "MAE", "R2"]
    if not all(col in result.columns for col in required):
        return None

    for col in ["RMSE", "MAE", "R2"]:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    return result.dropna(subset=required)


def standardize_shap(df):
    if df is None or df.empty:
        return None

    feature_col = find_column(df, ["feature", "features", "feature_name"])
    value_col = None
    for col in df.columns:
        lower = str(col).strip().lower()
        if "shap" in lower or lower in [
            "importance", "mean_abs_importance", "mean_absolute_shap"
        ]:
            value_col = col
            break

    if feature_col is None or value_col is None:
        return None

    result = df[[feature_col, value_col]].copy()
    result.columns = ["Feature", "Importance"]
    result["Importance"] = pd.to_numeric(result["Importance"], errors="coerce")
    result = result.dropna()

    # Only retain the three predictors used in the final primary model.
    result = result[result["Feature"].isin(FEATURES)]
    if set(result["Feature"]) != set(FEATURES):
        return None
    return result


def metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


def show_metrics_table(df):
    if df is None or df.empty:
        st.warning("The primary model metrics could not be loaded. Check the CSV file and its columns.")
        return
    display = df.copy()
    for col in ["RMSE", "MAE", "R2"]:
        display[col] = display[col].round(4)
    st.dataframe(display, use_container_width=True, hide_index=True)


def plot_model_metrics(df, metric):
    if df is None or df.empty:
        st.warning("No model metrics are available.")
        return

    # Lower RMSE and MAE are better; higher R2 is better.
    ascending = metric != "R2"
    chart_df = df.sort_values(metric, ascending=ascending)
    fig = px.bar(
        chart_df,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3f",
        title=f"Primary model comparison: {metric}",
        template="plotly_white",
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="Model",
        yaxis_title=metric,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_shap(df):
    chart_data = df.sort_values("Importance", ascending=True)
    fig = px.bar(
        chart_data,
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".4f",
        title="PLS Regression: Mean Absolute SHAP Importance",
        template="plotly_white",
    )
    fig.update_traces(marker_color=GREEN)
    fig.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Mean absolute SHAP value",
        yaxis_title="",
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_predictions(df):
    if df is None or df.empty:
        st.warning("Primary prediction data is unavailable.")
        return

    actual_col = find_column(df, ["actual_yield", "actual", "Actual_Yield", "Actual"])
    predicted_col = find_column(df, ["predicted_yield", "predicted", "Predicted_Yield", "Predicted"])
    year_col = find_column(df, ["year", "Year"])
    model_col = find_column(df, ["model", "Model", "model_name"])

    if actual_col is None or predicted_col is None:
        st.warning("Could not identify the actual and predicted yield columns in model_predictions.csv.")
        st.caption(f"Available columns: {', '.join(map(str, df.columns))}")
        return

    chart_df = df.copy()
    if model_col:
        models = chart_df[model_col].dropna().astype(str).unique().tolist()
        # Put PLS first when present, while retaining all model results.
        models = sorted(models, key=lambda name: ("pls" not in name.lower(), name.lower()))
        selected_model = st.selectbox("Select model", models, key="prediction_model")
        chart_df = chart_df[chart_df[model_col].astype(str) == selected_model]

    if year_col:
        chart_df = chart_df.sort_values(year_col)
        x_values = chart_df[year_col]
        x_title = "Year"
    else:
        x_values = np.arange(len(chart_df))
        x_title = "Observation"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=chart_df[actual_col],
            mode="lines+markers",
            name="Actual yield",
            line=dict(color=GREEN, width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=chart_df[predicted_col],
            mode="lines+markers",
            name="Predicted yield",
            line=dict(color=GOLD, width=3, dash="dash"),
        )
    )
    fig.update_layout(
        title="Actual versus predicted maize yield",
        xaxis_title=x_title,
        yaxis_title="Maize yield (tonnes/ha)",
        template="plotly_white",
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)


# Prepare final primary outputs once.
primary_metrics = standardize_metrics(primary_metrics_raw)
primary_shap = standardize_shap(primary_shap_raw)
if primary_shap is None:
    primary_shap = FINAL_SHAP_VALUES.copy()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <div style="font-size: 34px;">🌱</div>
            <h2 style="color:white; margin:0;">Crop Yield</h2>
            <p style="color:#C7D7C9; font-size:13px;">Research Dashboard</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Data Explorer",
            "Model Benchmark",
            "Feature Importance",
            "What-if Predictor",
        ],
    )

    st.divider()
    st.caption("RESEARCH SCOPE")
    st.markdown("Trans Nzoia County, Kenya")
    st.markdown("2015–2024")
    st.markdown("Annual maize yield")
    st.divider()
    st.caption("PRIMARY MODELING SETUP")
    st.markdown("**Predictors:** 3 climate variables")
    st.markdown("**Validation:** LOYOCV")
    st.markdown("**Best model:** PLS Regression")


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    st.markdown(
        """
        <div class="hero">
            <div class="section-label">MACHINE LEARNING RESEARCH</div>
            <h1>Understanding Maize Yield Patterns in Trans Nzoia</h1>
            <p>
                Exploring the relationship between climate conditions and maize yield
                through machine learning, model evaluation, and explainable artificial intelligence.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Research overview")
    st.write(
        "This project investigates climate-based maize yield prediction in Trans Nzoia County, Kenya, "
        "using annual observations from 2015 to 2024. Five regression models were evaluated with "
        "Leave-One-Year-Out Cross-Validation (LOYOCV), and SHAP was used to interpret the fitted PLS model."
    )

    st.markdown("### At a glance")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Study period", "2015–2024")
    with c2:
        metric_card("Annual observations", "10")
    with c3:
        metric_card("Climate predictors", "3")
    with c4:
        metric_card("Regression models", "5")

    st.divider()
    st.subheader("Predictors used in the primary experiment")
    predictor_cols = st.columns(3)
    predictor_descriptions = [
        ("Seasonal rainfall", "Total rainfall during the April–October growing season."),
        ("Growing degree days", "Accumulated heat units using a 10°C base temperature."),
        ("Mean relative humidity", "Average relative humidity during the growing season."),
    ]
    for col, (name, description) in zip(predictor_cols, predictor_descriptions):
        with col:
            st.markdown(f"**{name}**")
            st.write(description)

    st.divider()
    st.subheader("Primary experiment: best-performing model")
    if primary_metrics is not None and not primary_metrics.empty:
        best = primary_metrics.loc[primary_metrics["RMSE"].idxmin()]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Best model", str(best["Model"]))
        with c2:
            metric_card("RMSE", f'{best["RMSE"]:.4f} t/ha')
        with c3:
            metric_card("MAE", f'{best["MAE"]:.4f} t/ha')
        with c4:
            metric_card("R²", f'{best["R2"]:.4f}')
    else:
        st.warning("Primary model metrics were not found. Check data/processed/model_evaluation_metrics.csv.")

    st.markdown(
        """
        <div class="note">
            <strong>Interpretation:</strong> The study contains only ten annual observations.
            Model results are exploratory and should not be treated as proof of reliable
            generalization, causal relationships, or farm-level forecasting capability.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# DATA EXPLORER
# ============================================================

elif page == "Data Explorer":
    st.title("Data Explorer")
    st.write("Explore the prepared annual dataset used in the primary three-predictor modeling experiment.")

    if primary_data is None:
        st.error(f"Primary dataset not found: {PRIMARY_DATA.relative_to(BASE_DIR)}")
    else:
        df = primary_data.copy()
        st.success(f"Dataset loaded: {df.shape[0]} rows and {df.shape[1]} columns.")
        st.subheader("Dataset preview")
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Dataset information")
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Rows", f"{df.shape[0]:,}")
        with c2:
            metric_card("Columns", f"{df.shape[1]:,}")
        with c3:
            metric_card("Missing values", f"{df.isna().sum().sum():,}")

        st.subheader("Summary statistics")
        st.dataframe(df.describe(include="all").T, use_container_width=True)

        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_columns:
            st.subheader("Explore a variable")
            selected_column = st.selectbox("Select numerical variable", numeric_columns)
            fig = px.histogram(
                df,
                x=selected_column,
                nbins=15,
                title=f"Distribution of {selected_column}",
                template="plotly_white",
            )
            fig.update_traces(marker_color=GREEN)
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# MODEL BENCHMARK
# ============================================================

elif page == "Model Benchmark":
    st.title("Model Benchmark")
    st.write(
        "Compare the five primary regression models and the mean baseline using "
        "Leave-One-Year-Out Cross-Validation (LOYOCV)."
    )

    if primary_metrics is None or primary_metrics.empty:
        st.error(f"Model metrics could not be loaded from {PRIMARY_METRICS.relative_to(BASE_DIR)}.")
    else:
        st.subheader("Primary model performance")
        show_metrics_table(primary_metrics)

        st.subheader("Compare evaluation metrics")
        selected_metric = st.selectbox("Choose evaluation metric", ["RMSE", "MAE", "R2"])
        plot_model_metrics(primary_metrics, selected_metric)

        best_rmse = primary_metrics.loc[primary_metrics["RMSE"].idxmin()]
        best_mae = primary_metrics.loc[primary_metrics["MAE"].idxmin()]
        best_r2 = primary_metrics.loc[primary_metrics["R2"].idxmax()]

        st.subheader("Best result by metric")
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("Lowest RMSE", str(best_rmse["Model"]), f'{best_rmse["RMSE"]:.4f}')
        with c2:
            metric_card("Lowest MAE", str(best_mae["Model"]), f'{best_mae["MAE"]:.4f}')
        with c3:
            metric_card("Highest R²", str(best_r2["Model"]), f'{best_r2["R2"]:.4f}')

    st.divider()
    st.subheader("Actual versus predicted yield")
    plot_predictions(primary_predictions_raw)
    st.caption(
        "The plotted predictions are the held-out annual predictions generated during LOYOCV. "
        "They are not predictions from a model trained on all observations."
    )

    st.markdown(
        """
        <div class="note">
            <strong>Metric guidance:</strong> Lower RMSE and MAE indicate smaller prediction errors.
            Higher R² indicates a better fit relative to the evaluation baseline. Negative R² values
            indicate performance worse than predicting the evaluation-set mean.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":
    st.title("Explainable AI: Feature Importance")
    st.write(
        "SHAP (SHapley Additive exPlanations) is used to examine the contributions "
        "of the three climate predictors to the fitted PLS Regression model's predictions."
    )

    st.subheader("PLS Regression: three-predictor model")
    st.caption("Mean absolute SHAP values from the final primary experiment.")
    plot_shap(primary_shap)

    display = primary_shap.sort_values("Importance", ascending=False).copy()
    display["Importance"] = display["Importance"].round(6)
    st.subheader("Feature importance values")
    st.dataframe(display, use_container_width=True, hide_index=True)

    if primary_shap_values is not None:
        st.divider()
        st.subheader("Observation-level SHAP values")
        st.write(
            "Positive SHAP values indicate a contribution that increases the model output "
            "relative to its expected value; negative values indicate a contribution that decreases it."
        )
        st.dataframe(primary_shap_values.round(4), use_container_width=True)
    else:
        st.info("Observation-level SHAP values were not found. The feature-importance summary is still displayed.")

    st.markdown(
        """
        <div class="note">
            <strong>Interpretation note:</strong> SHAP values describe model-specific feature
            contributions. They do not establish causation or prove that a feature independently
            determines maize yield. In this study, the SHAP analysis explains the fitted PLS model,
            not all possible drivers of maize production.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# WHAT-IF PREDICTOR
# ============================================================

elif page == "What-if Predictor":
    st.title("What-if Predictor")
    st.write(
        "Explore how changing the three primary climate inputs affects an illustrative "
        "PLS Regression output."
    )

    st.markdown(
        """
        <div class="note">
            This is an illustrative research demonstration, not a validated operational forecasting
            tool. The model is fitted using only ten annual observations. Its output should not be
            used for farm, financial, or planting decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if primary_data is None:
        st.error(f"The primary modeling dataset was not found: {PRIMARY_DATA.relative_to(BASE_DIR)}")
    else:
        missing_columns = [col for col in FEATURES + [TARGET] if col not in primary_data.columns]
        if missing_columns:
            st.error("The primary dataset is missing required columns: " + ", ".join(missing_columns))
            st.caption("Expected the three primary predictors and yield_t_ha.")
        else:
            model_df = primary_data[FEATURES + [TARGET]].copy()
            model_df = model_df.apply(pd.to_numeric, errors="coerce").dropna()

            if len(model_df) < 3:
                st.warning("There are not enough complete annual observations to fit the illustrative PLS model.")
            else:
                X = model_df[FEATURES]
                y = model_df[TARGET]

                model = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("model", PLSRegression(n_components=1)),
                    ]
                )
                model.fit(X, y)

                st.subheader("Set climate conditions")
                st.caption("Adjust the sliders within the observed historical ranges of the dataset.")

                columns = st.columns(3)
                input_values = {}
                for column, feature in zip(columns, FEATURES):
                    values = pd.to_numeric(model_df[feature], errors="coerce").dropna()
                    minimum = float(values.min())
                    maximum = float(values.max())
                    median = float(values.median())

                    with column:
                        label = feature.replace("_", " ").title()
                        if minimum == maximum:
                            input_values[feature] = minimum
                            st.metric(label, f"{minimum:.2f}")
                        else:
                            input_values[feature] = st.slider(
                                label,
                                min_value=minimum,
                                max_value=maximum,
                                value=median,
                                key=f"whatif_{feature}",
                            )

                if st.button("Generate illustrative prediction", use_container_width=True):
                    input_df = pd.DataFrame([input_values], columns=FEATURES)
                    prediction = float(np.asarray(model.predict(input_df)).reshape(-1)[0])
                    historical_mean = float(model_df[TARGET].mean())
                    difference = prediction - historical_mean

                    st.divider()
                    st.subheader("Illustrative model output")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.metric("Illustrative predicted yield", f"{prediction:.3f} tonnes/ha")
                    with c2:
                        st.metric("Historical average yield", f"{historical_mean:.3f} tonnes/ha")

                    st.write(f"Difference from historical average: **{difference:+.3f} tonnes/ha**")
                    st.subheader("Selected climate conditions")
                    st.dataframe(
                        input_df.rename(columns={col: col.replace("_", " ").title() for col in FEATURES}).T.rename(
                            columns={0: "Selected value"}
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        "This output is generated by fitting PLS Regression to all available annual "
                        "observations. It is an in-sample illustrative model output, not an independent forecast."
                    )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.markdown(
    f"""
    <div style="text-align:center; padding:20px 0; color:{MUTED};">
        <p style="margin-bottom:5px;"><strong>Trans Nzoia Maize Yield Research Dashboard</strong></p>
        <p style="font-size:12px;">Machine Learning · Model Evaluation · Explainable AI</p>
        <p style="font-size:11px;">Research prototype | 2015–2024</p>
    </div>
    """,
    unsafe_allow_html=True,
)
