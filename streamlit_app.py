import math
import os
import sys
from datetime import date, datetime, time
from typing import Any

import streamlit as st

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from train_model import fit_model


CATEGORICAL_FEATURES = [
    "complaint_type",
    "descriptor",
    "descriptor_2",
    "agency",
    "borough",
    "location_type",
    "address_type",
    "open_data_channel_type",
]

INPUT_SCHEMA = StructType(
    [
        *[StructField(column, StringType(), False) for column in CATEGORICAL_FEATURES],
        StructField("hour", DoubleType(), False),
        StructField("day_of_week", DoubleType(), False),
        StructField("is_weekend", DoubleType(), False),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("has_coords", DoubleType(), False),
    ]
)

st.set_page_config(
    page_title="NYC 311 Resolution Estimator",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] { background: #f3f6fb; color: #142b45; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1280px; }
    h1, h2, h3, h4 { color: #102a43; }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] p { color: #334e68; }
    .hero {
        background: #12345a;
        border: 1px solid #244c74;
        border-radius: 18px;
        color: #fff;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 22px rgba(16, 42, 67, .12);
    }
    .hero-kicker { color: #bfdbfe; font-size: .76rem; font-weight: 700; letter-spacing: .12em; }
    .hero h1 { color: #fff; margin: .3rem 0; font-size: 2.05rem; }
    .hero p { color: #e6eef8; margin: 0; max-width: 760px; }
    .result-card {
        background: #fff;
        border: 2px solid #2563eb;
        border-left-width: 7px;
        border-radius: 16px;
        padding: 1.5rem 1.4rem;
        min-height: 220px;
        box-shadow: 0 10px 24px rgba(16, 42, 67, .1);
        position: sticky;
        top: 1rem;
    }
    .result-label { color: #1d4ed8; font-size: .78rem; font-weight: 800; letter-spacing: .1em; }
    .result-number { color: #102a43; font-size: clamp(2.7rem, 5vw, 4.2rem); font-weight: 800; line-height: 1.05; margin: .65rem 0; }
    .result-unit { font-size: 1.15rem; font-weight: 700; }
    .result-caption { color: #334e68; font-size: 1rem; font-weight: 600; }
    .result-help { color: #486581; font-size: .9rem; margin-top: .8rem; }
    div[data-testid="stMetric"], div[data-testid="stForm"] {
        background: #fff;
        border: 1px solid #d5e0ed;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] { padding: .9rem 1rem; }
    div[data-testid="stForm"] { padding: 1rem; }
    div[data-testid="stFormSubmitButton"] button {
        background: #1d4ed8;
        color: #fff !important;
        border: 1px solid #1d4ed8;
        border-radius: 10px;
        min-height: 2.8rem;
        font-weight: 700;
    }
    div[data-testid="stFormSubmitButton"] button * { color: #fff !important; }
    div[data-testid="stFormSubmitButton"] button:hover {
        background: #1e40af;
        border-color: #1e40af;
        color: #fff !important;
    }
    div[data-testid="stFormSubmitButton"] button:hover * { color: #fff !important; }
    [data-testid="stWidgetLabel"] p { color: #183b5b; font-weight: 650; }
    [data-testid="stTabs"] button { color: #334e68; font-weight: 650; }
    @media (max-width: 850px) {
        .hero h1 { font-size: 1.65rem; }
        .result-card { position: static; min-height: auto; margin-bottom: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> tuple[SparkSession, Any, dict[str, Any]]:
    spark = (
        SparkSession.builder.appName("NYC311ResolutionApp")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    model, metadata = fit_model(spark)
    return spark, model, metadata


def present_category(value: str, kept_values: list[str]) -> str:
    if value == "MISSING":
        return "MISSING"
    if value == "OTHER" or value not in kept_values:
        return "OTHER"
    return value


def category_default_index(options: list[str]) -> int:
    return next(
        (index for index, value in enumerate(options) if value not in {"MISSING", "OTHER"}),
        0,
    )


def predict_hours(
    spark: SparkSession,
    model: PipelineModel,
    values: dict[str, Any],
) -> float:
    features = spark.createDataFrame([values], schema=INPUT_SCHEMA)
    log_prediction = float(model.transform(features).select("prediction").first()[0])
    if not math.isfinite(log_prediction):
        raise ValueError("The model returned a non-finite prediction.")
    return max(0.0, math.expm1(log_prediction))


with st.spinner("Training the selected Random Forest on the project dataset..."):
    spark, model, metadata = load_model()
category_values = metadata["category_values"]
category_indices = {
    column: category_default_index(options)
    for column, options in category_values.items()
}

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">NEW YORK CITY · 311 SERVICE REQUESTS</div>
      <h1>Resolution time, estimated.</h1>
      <p>Explore how a request’s category, reporting time, and location relate to its
      likely resolution time. This is a data-driven estimate, not a service-level promise.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

predict_tab, model_tab = st.tabs(["Make a prediction", "Model & methodology"])

with predict_tab:
    input_column, result_column = st.columns([1.15, 0.85], gap="large")
    with input_column:
        st.subheader("Describe the service request")
        st.caption(
            "Choose the details available when a request is submitted. The app estimates "
            "elapsed time from creation to closure."
        )

        include_location = st.checkbox(
            "Include approximate coordinates", value=True
        )
        with st.form("request_form"):
            left, right = st.columns(2, gap="medium")
            with left:
                complaint_type = st.selectbox(
                    "Complaint type",
                    category_values["complaint_type"],
                    index=category_indices["complaint_type"],
                )
                descriptor = st.selectbox(
                    "Descriptor",
                    category_values["descriptor"],
                    index=category_indices["descriptor"],
                )
                descriptor_2 = st.selectbox(
                    "Additional descriptor",
                    category_values["descriptor_2"],
                    index=category_indices["descriptor_2"],
                )
                agency = st.selectbox(
                    "Responsible agency",
                    category_values["agency"],
                    index=category_indices["agency"],
                )
                borough = st.selectbox(
                    "Borough",
                    category_values["borough"],
                    index=category_indices["borough"],
                )
            with right:
                location_type = st.selectbox(
                    "Location type",
                    category_values["location_type"],
                    index=category_indices["location_type"],
                )
                address_type = st.selectbox(
                    "Address type",
                    category_values["address_type"],
                    index=category_indices["address_type"],
                )
                channel = st.selectbox(
                    "How was it submitted?",
                    category_values["open_data_channel_type"],
                    index=category_indices["open_data_channel_type"],
                )
                submitted_date = st.date_input("Submission date", value=date.today())
                submitted_time = st.time_input(
                    "Submission time", value=time(hour=12, minute=0)
                )

            latitude = longitude = None
            if include_location:
                lat_col, lon_col = st.columns(2)
                with lat_col:
                    latitude = st.number_input(
                        "Latitude", min_value=40.0, max_value=41.5, value=40.7128,
                        format="%.5f",
                    )
                with lon_col:
                    longitude = st.number_input(
                        "Longitude", min_value=-75.0, max_value=-73.0, value=-74.0060,
                        format="%.5f",
                    )
            submitted = st.form_submit_button(
                "Estimate resolution time",
                type="primary",
                use_container_width=True,
            )

        estimated_hours = None
        if submitted:
            submitted_at = datetime.combine(submitted_date, submitted_time)
            # Spark uses Sunday=1 through Saturday=7.
            spark_day = float((submitted_at.weekday() + 1) % 7 + 1)
            keep_values = metadata["keep_values"]
            request = {
                "complaint_type": present_category(
                    complaint_type, keep_values["complaint_type"]
                ),
                "descriptor": present_category(descriptor, keep_values["descriptor"]),
                "descriptor_2": present_category(
                    descriptor_2, keep_values["descriptor_2"]
                ),
                "agency": present_category(agency, keep_values["agency"]),
                "borough": present_category(borough, keep_values["borough"]),
                "location_type": present_category(
                    location_type, keep_values["location_type"]
                ),
                "address_type": present_category(
                    address_type, keep_values["address_type"]
                ),
                "open_data_channel_type": present_category(
                    channel, keep_values["open_data_channel_type"]
                ),
                "hour": float(submitted_at.hour),
                "day_of_week": spark_day,
                "is_weekend": float(submitted_at.weekday() >= 5),
                "latitude": float(latitude) if latitude is not None else None,
                "longitude": float(longitude) if longitude is not None else None,
                "has_coords": float(include_location),
            }
            estimated_hours = predict_hours(spark, model, request)

    with result_column:
        st.subheader("Your estimate")
        if estimated_hours is None:
            st.markdown(
                """
                <div class="result-card">
                  <div class="result-label">PREDICTED RESOLUTION TIME</div>
                  <div class="result-number">—</div>
                  <div class="result-caption">Your estimate will appear here</div>
                  <div class="result-help">Complete the request details and select
                  “Estimate resolution time”.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            days, remaining_hours = divmod(estimated_hours, 24)
            st.markdown(
                f"""
                <div class="result-card">
                  <div class="result-label">PREDICTED RESOLUTION TIME</div>
                  <div class="result-number">{estimated_hours:,.1f}
                    <span class="result-unit">hours</span>
                  </div>
                  <div class="result-caption">About {days:.0f} days and
                    {remaining_hours:.1f} hours</div>
                  <div class="result-help">A model estimate, not a guaranteed
                    completion time.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.info(
                "Actual resolution times can be shorter or much longer; "
                "the model does not provide a confidence interval."
            )

with model_tab:
    test_metrics = metadata["notebook_test_metrics"]
    st.subheader("Why this model?")
    st.write(
        "The notebook compared Linear Regression, a tuned Random Forest, and tuned "
        "Gradient-Boosted Trees. The tuned Random Forest had the lowest held-out RMSE "
        "and the highest R² of those three, so this app uses that model."
    )
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric(
        "Test RMSE · log1p(hours)", f"{test_metrics['rmse_log1p_hours']:.3f}"
    )
    metric_b.metric(
        "Test MAE · log1p(hours)", f"{test_metrics['mae_log1p_hours']:.3f}"
    )
    metric_c.metric("Test R²", f"{test_metrics['r2']:.3f}")
    st.caption(
        "Notebook test-set results. The median absolute error after converting back "
        f"to hours was {test_metrics['median_absolute_error_hours']:.2f} hours; "
        "it is a useful typical-error reference, not a "
        "guaranteed error bound."
    )

    st.markdown("#### Model details")
    st.markdown(
        """
        - **Estimator:** Random Forest Regressor (40 trees, maximum depth 8)
        - **Target:** `log(1 + resolution_hours)`; the app converts the prediction
          back to hours with `expm1`
        - **Inputs:** complaint and location categories, submission hour and day,
          weekend flag, and optional coordinates
        - **Preprocessing:** categories are grouped using the notebook’s minimum
          frequency rule, indexed for tree models, and missing coordinates are
          median-imputed
        - **Evaluation:** the notebook used a seeded 80/20 random split and tuned
          hyperparameters with 3-fold cross-validation on the training data
        """
    )
    st.info(
        "The notebook reports metrics on the log-transformed target. NYC 311 data is "
        "highly skewed, so individual requests may differ substantially from the estimate."
    )
