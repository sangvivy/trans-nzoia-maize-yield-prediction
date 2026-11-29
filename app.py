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
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

PRIMARY_DIR = BASE_DIR / "data" / "processed"
SUPPLEMENTARY_DIR = BASE_DIR / "results_original_7_features"

PRIMARY_METRICS = PRIMARY_DIR / "model_evaluation_metrics.csv"
PRIMARY_PREDICTIONS = PRIMARY_DIR / "model_predictions.csv"
PRIMARY_SHAP = PRIMARY_DIR / "shap_feature_importance.csv"
PRIMARY_SHAP_VALUES = PRIMARY_DIR / "shap_values.csv"
PRIMARY_DATA = PRIMARY_DIR / "prepared_climate_yield_dataset.csv"

SUPP_METRICS = SUPPLEMENTARY_DIR / "loyocv_model_performance.csv"
SUPP_PREDICTIONS = SUPPLEMENTARY_DIR / "per_year_errors.csv"
SUPP_DATA = SUPPLEMENTARY_DIR / "master_modelling_table.csv"
SUPP_SHAP = SUPPLEMENTARY_DIR / "shap_importance.csv"
SUPP_SHAP_IMAGE = SUPPLEMENTARY_DIR / "shap_summary_plot.png"
SUPP_ACTUAL_PREDICTED = SUPPLEMENTARY_DIR / "actual_vs_predicted.png"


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

    [data-testid="stSidebar"] {{
        background-color: {DARK_GREEN};
    }}

    [data-testid="stSidebar"] * {{
        color: #F7F5ED;
    }}

    [data-testid="stSidebar"] .stRadio label {{
        color: #F7F5ED;
    }}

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

    [data-testid="stMetricLabel"] {{
        color: {MUTED};
    }}

    [data-testid="stMetricValue"] {{
        color: {DARK_GREEN};
    }}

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

    .hero h1 {{
        color: white;
        font-size: 38px;
        margin-bottom: 10px;
    }}

    .hero p {{
        color: #E4EDE4;
        font-size: 16px;
        line-height: 1.7;
    }}

    .section-label {{
        color: {GOLD};
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        font-size: 11px;
    }}

    .info-card {{
        background-color: white;
        border: 1px solid #E5E8DF;
        border-radius: 12px;
        padding: 20px;
        min-height: 130px;
    }}

    .info-card h3 {{
        margin-top: 0;
        font-size: 19px;
    }}

    .info-card p {{
        color: {MUTED};
        line-height: 1.6;
    }}

    .note {{
        background-color: {LIGHT_GREEN};
        padding: 15px 18px;
        border-left: 4px solid {GREEN};
        border-radius: 5px;
        margin: 15px 0;
        color: {TEXT};
    }}

    footer {{
        visibility: hidden;
    }}
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def load_image(path):
    return path.exists()


primary_metrics = load_csv(PRIMARY_METRICS)
primary_predictions = load_csv(PRIMARY_PREDICTIONS)
primary_shap = load_csv(PRIMARY_SHAP)
primary_shap_values = load_csv(PRIMARY_SHAP_VALUES)
primary_data = load_csv(PRIMARY_DATA)

supp_metrics = load_csv(SUPP_METRICS)
supp_predictions = load_csv(SUPP_PREDICTIONS)
supp_data = load_csv(SUPP_DATA)
supp_shap = load_csv(SUPP_SHAP)

primary_data = load_csv(PRIMARY_DATA)

# Other data-loading statements remain unchanged

st.cache_data.clear()


# ============================================================
# DATA PREPARATION HELPERS
# ============================================================

def standardize_metrics(df):
    """Standardize common model metric column names."""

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

    return result.dropna(subset=["Model", "RMSE", "MAE", "R2"])


def standardize_shap(df):
    """Standardize SHAP feature importance column names."""

    if df is None or df.empty:
        return None

    result = df.copy()

    feature_col = None
    value_col = None

    for col in result.columns:
        lower = str(col).strip().lower()

        if lower in ["feature", "features", "feature_name"]:
            feature_col = col

        if "shap" in lower or lower in [
            "importance",
            "mean_abs_importance",
            "mean_absolute_shap"
        ]:
            value_col = col

    if feature_col is None or value_col is None:
        return None

    result = result[[feature_col, value_col]].copy()
    result.columns = ["Feature", "Importance"]

    result["Importance"] = pd.to_numeric(
        result["Importance"], errors="coerce"
    )

    return result.dropna()


def metric_card(label, value, help_text=None):
    st.metric(label=label, value=value, help=help_text)


def missing_file_message(path):
    st.info(f"File not found: `{path.relative_to(BASE_DIR)}`")


def show_metrics_table(df):
    if df is None:
        st.warning("The model performance file could not be loaded or has unexpected columns.")
        return

    display = df.copy()
    display["RMSE"] = display["RMSE"].round(4)
    display["MAE"] = display["MAE"].round(4)
    display["R2"] = display["R2"].round(4)

    st.dataframe(display, use_container_width=True, hide_index=True)


def plot_model_metrics(df, metric):
    if df is None or df.empty:
        st.warning("No model metrics are available.")
        return

    fig = px.bar(
        df.sort_values(metric),
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3f",
        title=f"Model comparison: {metric}",
        template="plotly_white"
    )

    fig.update_layout(
        showlegend=False,
        title_font_size=18,
        xaxis_title="Model",
        yaxis_title=metric,
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_shap(df, title):
    if df is None or df.empty:
        st.warning("SHAP importance data is unavailable.")
        return

    chart_data = df.sort_values("Importance", ascending=True)

    fig = px.bar(
        chart_data,
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".4f",
        title=title,
        template="plotly_white"
    )

    fig.update_traces(marker_color=GREEN)

    fig.update_layout(
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Mean absolute SHAP value",
        yaxis_title=""
    )

    st.plotly_chart(fig, use_container_width=True)


def find_column(df, candidates):
    if df is None:
        return None

    lookup = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def plot_predictions(df, title):
    if df is None or df.empty:
        st.warning("Prediction data is unavailable.")
        return

    actual_col = find_column(
        df,
        ["Actual_Yield", "actual", "actual_yield", "Actual"]
    )

    predicted_col = find_column(
        df,
        ["Predicted_Yield", "predicted", "predicted_yield", "Predicted"]
    )

    year_col = find_column(df, ["Year", "year"])

    if actual_col is None or predicted_col is None:
        st.warning("Could not identify actual and predicted yield columns.")
        return

    model_col = find_column(df, ["Model", "model"])

    chart_df = df.copy()

    if model_col:
        models = chart_df[model_col].dropna().unique().tolist()

        selected_model = st.selectbox(
            "Select model",
            models,
            key=f"model_{title}"
        )

        chart_df = chart_df[chart_df[model_col] == selected_model]

    if year_col:
        chart_df = chart_df.sort_values(year_col)
        x = chart_df[year_col]
        x_title = "Year"
    else:
        x = np.arange(len(chart_df))
        x_title = "Observation"

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=chart_df[actual_col],
            mode="lines+markers",
            name="Actual yield",
            line=dict(color=GREEN, width=3)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=chart_df[predicted_col],
            mode="lines+markers",
            name="Predicted yield",
            line=dict(color=GOLD, width=3, dash="dash")
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Maize yield (tonnes/ha)",
        template="plotly_white",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <div style="font-size: 34px;">🌱</div>
            <h2 style="color:white; margin:0;">Crop Yield</h2>
            <p style="color:#C7D7C9; font-size:13px;">
                Research Dashboard
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Data Explorer",
            "Model Benchmark",
            "Feature Importance",
            "What-if Predictor"
        ]
    )

    st.divider()

    st.caption("RESEARCH SCOPE")
    st.markdown("Trans Nzoia County, Kenya")
    st.markdown("2015–2024")
    st.markdown("Annual maize yield")

    st.divider()

    st.caption("EXPERIMENTS")
    st.markdown("**Primary:** Three predictors")
    st.markdown("**Supplementary:** Seven predictors")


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
                Exploring the relationship between climate conditions and
                maize yield through machine learning, model evaluation,
                and explainable artificial intelligence.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Research overview")

    st.write(
        """
        This project investigates the use of machine learning to explore
        annual maize yield patterns in Trans Nzoia County, Kenya.

        It compares different regression approaches using
        Leave-One-Year-Out Cross-Validation (LOYOCV) and applies
        SHAP-based explanations to examine how selected climate
        predictors contribute to model predictions.
        """
    )

    st.markdown("### At a glance")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Study period", "2015–2024")

    with c2:
        metric_card("Annual observations", "10")

    with c3:
        metric_card("Primary predictors", "3")

    with c4:
        metric_card("Models compared", "5")

    st.divider()

    st.subheader("The two experiments")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="info-card">
                <div class="section-label">PRIMARY EXPERIMENT</div>
                <h3>Three-predictor experiment</h3>
                <p>
                    Evaluates growing degree days, mean relative humidity,
                    and seasonal rainfall. PLS Regression achieved the
                    lowest RMSE and MAE among the evaluated models.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="info-card">
                <div class="section-label">SUPPLEMENTARY EXPERIMENT</div>
                <h3>Seven-predictor experiment</h3>
                <p>
                    Extends the climate feature set to seven predictors.
                    XGBoost achieved the lowest RMSE in this experiment.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Primary experiment: leading model")

    metrics = standardize_metrics(primary_metrics)

    if metrics is not None and not metrics.empty:

        best = metrics.sort_values("RMSE").iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Best model", str(best["Model"]))

        with c2:
            metric_card("RMSE", f'{best["RMSE"]:.4f}')

        with c3:
            metric_card("MAE", f'{best["MAE"]:.4f}')

        with c4:
            metric_card("R²", f'{best["R2"]:.4f}')

    else:
        st.info("Primary model metrics have not been loaded.")

    st.markdown(
        """
        <div class="note">
            <strong>Research limitation:</strong> The analysis uses ten
            annual observations. Results are exploratory and should not
            be interpreted as conclusive evidence of causal relationships
            or as reliable farm-level forecasts.
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# DATA EXPLORER
# ============================================================

elif page == "Data Explorer":

    st.title("Data Explorer")

    st.write(
        "Explore the datasets used in the two modeling experiments."
    )

    experiment = st.selectbox(
        "Choose dataset",
        [
            "Primary experiment",
            "Supplementary experiment"
        ]
    )

    if experiment == "Primary experiment":
        df = primary_data

    else:
        df = supp_data

    if df is None:
        st.warning(
            "Dataset not found. Check that the corresponding CSV "
            "file has been copied into the dashboard folder."
        )

    else:

        st.success(
            f"Dataset loaded successfully: {df.shape[0]} rows and "
            f"{df.shape[1]} columns."
        )

        st.subheader("Dataset preview")
        st.dataframe(df, use_container_width=True)

        st.subheader("Dataset information")

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card("Rows", f"{df.shape[0]:,}")

        with c2:
            metric_card("Columns", f"{df.shape[1]:,}")

        with c3:
            metric_card(
                "Missing values",
                f"{df.isna().sum().sum():,}"
            )

        st.subheader("Summary statistics")

        st.dataframe(
            df.describe(include="all").T,
            use_container_width=True
        )

        numeric_columns = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            st.subheader("Explore a variable")

            selected_column = st.selectbox(
                "Select numerical variable",
                numeric_columns
            )

            fig = px.histogram(
                df,
                x=selected_column,
                nbins=15,
                title=f"Distribution of {selected_column}",
                template="plotly_white"
            )

            fig.update_traces(marker_color=GREEN)

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ============================================================
# MODEL BENCHMARK
# ============================================================

elif page == "Model Benchmark":

    st.title("Model Benchmark")

    st.write(
        """
        Compare the predictive performance of the regression models
        across the two experiments.
        """
    )

    experiment = st.radio(
        "Select experiment",
        [
            "Primary: Three predictors",
            "Supplementary: Seven predictors"
        ],
        horizontal=True
    )

    if experiment == "Primary: Three predictors":
        raw_metrics = primary_metrics
        predictions = primary_predictions

        st.markdown(
            "### Primary experiment"
        )

        st.caption(
            "Three climate predictors evaluated using LOYOCV."
        )

    else:
        raw_metrics = supp_metrics
        predictions = supp_predictions

        st.markdown(
            "### Supplementary experiment"
        )

        st.caption(
            "Seven climate predictors evaluated using LOYOCV."
        )

    metrics = standardize_metrics(raw_metrics)

    if metrics is not None and not metrics.empty:

        st.subheader("Performance results")

        show_metrics_table(metrics)

        st.subheader("Compare model performance")

        selected_metric = st.selectbox(
            "Choose evaluation metric",
            ["RMSE", "MAE", "R2"],
            key="benchmark_metric"
        )

        plot_model_metrics(metrics, selected_metric)

        best_rmse = metrics.loc[metrics["RMSE"].idxmin()]
        best_mae = metrics.loc[metrics["MAE"].idxmin()]
        best_r2 = metrics.loc[metrics["R2"].idxmax()]

        st.subheader("Best results by metric")

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Lowest RMSE",
                str(best_rmse["Model"]),
                f'{best_rmse["RMSE"]:.4f}'
            )

        with c2:
            metric_card(
                "Lowest MAE",
                str(best_mae["Model"]),
                f'{best_mae["MAE"]:.4f}'
            )

        with c3:
            metric_card(
                "Highest R²",
                str(best_r2["Model"]),
                f'{best_r2["R2"]:.4f}'
            )

    else:
        st.warning(
            "The selected experiment's metrics file is missing "
            "or its columns could not be identified."
        )

    st.divider()

    st.subheader("Actual versus predicted yield")

    plot_predictions(
        predictions,
        f"Actual versus predicted yield: {experiment}"
    )

    if experiment == "Primary: Three predictors":
        st.caption(
            "Predictions are the held-out annual predictions from "
            "Leave-One-Year-Out Cross-Validation."
        )

    else:
        st.caption(
            "The supplementary prediction file is used for the "
            "annual prediction comparison."
        )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

elif page == "Feature Importance":

    st.title("Explainable AI: Feature Importance")

    st.write(
        """
        SHAP (SHapley Additive exPlanations) is used to examine
        how individual features contribute to model predictions.
        """
    )

    experiment = st.radio(
        "Select experiment",
        [
            "Primary: PLS Regression",
            "Supplementary: XGBoost"
        ],
        horizontal=True
    )

    if experiment == "Primary: PLS Regression":

        shap_df = standardize_shap(primary_shap)

        st.markdown("### Primary experiment")

        st.caption(
            "SHAP explanations generated for the PLS Regression model "
            "using three climate predictors."
        )

        if shap_df is not None:

            plot_shap(
                shap_df,
                "PLS Regression: Mean absolute SHAP importance"
            )

            st.subheader("Feature importance values")

            display = shap_df.sort_values(
                "Importance",
                ascending=False
            ).copy()

            display["Importance"] = display["Importance"].round(6)

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )

            if primary_shap_values is not None:

                st.divider()

                st.subheader("Observation-level SHAP values")

                st.write(
                    """
                    Each row represents an observation. Positive SHAP
                    values indicate a contribution that increases the
                    model output relative to its expected value, while
                    negative values indicate a contribution that
                    decreases it.
                    """
                )

                st.dataframe(
                    primary_shap_values.round(4),
                    use_container_width=True
                )

        else:
            st.warning(
                "Primary SHAP importance file is unavailable or "
                "has an unexpected structure."
            )

    else:

        shap_df = standardize_shap(supp_shap)

        st.markdown("### Supplementary experiment")

        st.caption(
            "SHAP explanations generated for the XGBoost model "
            "using seven climate predictors."
        )

        if shap_df is not None:

            plot_shap(
                shap_df,
                "XGBoost: Mean absolute SHAP importance"
            )

            st.subheader("Feature importance values")

            display = shap_df.sort_values(
                "Importance",
                ascending=False
            ).copy()

            display["Importance"] = display["Importance"].round(6)

            st.dataframe(
                display,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "Supplementary SHAP importance file is unavailable "
                "or has an unexpected structure."
            )

        if load_image(SUPP_SHAP_IMAGE):

            st.divider()
            st.subheader("SHAP summary plot")

            st.image(
                str(SUPP_SHAP_IMAGE),
                use_container_width=True
            )

    st.markdown(
        """
        <div class="note">
            <strong>Interpretation note:</strong> SHAP values describe
            model-specific feature contributions. They do not establish
            causation or prove that a feature independently determines
            maize yield.
        </div>
        """,
        unsafe_allow_html=True
    )


#
# ============================================================
# WHAT-IF PREDICTOR
# ============================================================

elif page == "What-if Predictor":

    st.title("What-if Predictor")

    st.write(
        """
        Explore how changing the three primary climate inputs
        affects the predicted maize yield using PLS Regression.
        """
    )

    st.markdown(
        """
        <div class="note">
            This is an illustrative research demonstration, not a
            validated operational forecasting tool. Predictions
            are based on a very small annual dataset and should not
            be used for farm, financial, or planting decisions.
        </div>
        """,
        unsafe_allow_html=True
    )

    # Primary experiment predictors from Notebook 04
    required_features = [
        "seasonal_rainfall_mm",
        "growing_degree_days",
        "mean_relative_humidity"
    ]

    target_col = "yield_t_ha"

    if primary_data is None:

        st.warning(
            "The primary modeling dataset was not found. "
            "Ensure prepared_climate_yield_dataset.csv is "
            "available in data/processed/ and is loaded correctly."
        )

    else:

        df = primary_data.copy()

        # Check required columns
        missing_columns = [
            col for col in required_features + [target_col]
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                "The loaded dataset is missing required columns: "
                + ", ".join(missing_columns)
            )

            st.info(
                "The What-if Predictor requires the dataset used "
                "in Notebook 04: prepared_climate_yield_dataset.csv."
            )

            st.write("Available columns:", df.columns.tolist())

        else:

            # Prepare modeling data
            model_df = df[
                required_features + [target_col]
            ].copy()

            model_df = model_df.apply(
                pd.to_numeric,
                errors="coerce"
            ).dropna()

            if len(model_df) < 3:

                st.warning(
                    "There are not enough complete observations "
                    "to fit the illustrative PLS model."
                )

            else:

                X = model_df[required_features]
                y = model_df[target_col]

                # Fit illustrative PLS model
                model = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", PLSRegression(n_components=1))
                ])

                model.fit(X, y)

                st.subheader("Set climate conditions")

                st.caption(
                    "Adjust the sliders within the observed "
                    "historical ranges of the dataset."
                )

                col1, col2, col3 = st.columns(3)

                input_values = {}

                for col, feature in zip(
                    [col1, col2, col3],
                    required_features
                ):

                    values = pd.to_numeric(
                        model_df[feature],
                        errors="coerce"
                    ).dropna()

                    minimum = float(values.min())
                    maximum = float(values.max())
                    median = float(values.median())

                    # Handle constant-valued predictors
                    if minimum == maximum:

                        input_values[feature] = minimum

                        with col:
                            st.metric(
                                feature.replace("_", " ").title(),
                                f"{minimum:.2f}"
                            )

                    else:

                        with col:

                            input_values[feature] = st.slider(
                                feature.replace("_", " ").title(),
                                min_value=minimum,
                                max_value=maximum,
                                value=median,
                                key=f"slider_{feature}"
                            )

                if st.button(
                    "Generate illustrative prediction",
                    use_container_width=True
                ):

                    input_df = pd.DataFrame(
                        [input_values],
                        columns=required_features
                    )

                    prediction = float(
                        np.asarray(
                            model.predict(input_df)
                        ).reshape(-1)[0]
                    )

                    st.divider()

                    st.subheader("Model output")

                    st.metric(
                        "Illustrative predicted yield",
                        f"{prediction:.3f} tonnes/ha"
                    )

                    historical_mean = float(
                        model_df[target_col].mean()
                    )

                    st.metric(
                        "Historical average yield",
                        f"{historical_mean:.3f} tonnes/ha"
                    )

                    difference = prediction - historical_mean

                    st.write(
                        f"Difference from historical average: "
                        f"{difference:+.3f} tonnes/ha"
                    )

                    st.caption(
                        "The prediction is generated by fitting "
                        "PLS Regression to all available annual "
                        "observations. It is an in-sample illustrative "
                        "model output, not an independent forecast."
                    )

                    st.subheader("Selected climate conditions")

                    st.dataframe(
                        input_df.T.rename(
                            columns={0: "Selected value"}
                        ),
                        use_container_width=True
                    )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    f"""
    <div style="text-align:center; padding:20px 0; color:{MUTED};">
        <p style="margin-bottom:5px;">
            <strong>Trans Nzoia Maize Yield Research Dashboard</strong>
        </p>
        <p style="font-size:12px;">
            Machine Learning · Model Evaluation · Explainable AI
        </p>
        <p style="font-size:11px;">
            Research prototype | 2015–2024
        </p>
    </div>
    """,
    unsafe_allow_html=True
)