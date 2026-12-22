import os
from pathlib import Path
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import Imputer, StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import SparkSession, functions as F


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Dataset" / "nyc_311_model_ready.csv"

SEED = 42
MIN_CATEGORY_COUNT = 30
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
NUMERIC_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "has_coords",
    "latitude_imp",
    "longitude_imp",
]
REQUIRED_COLUMNS = {
    "resolution_hours",
    "label",
    "hour",
    "day_of_week",
    "is_weekend",
    "latitude",
    "longitude",
    "has_coords",
    *CATEGORICAL_FEATURES,
}


def group_rare_categories(data, kept_values):
    for column in CATEGORICAL_FEATURES:
        if kept_values[column]:
            is_kept = F.col(column).isin(kept_values[column])
        else:
            is_kept = F.lit(False)
        data = data.withColumn(
            column,
            F.when(F.col(column) == "MISSING", F.lit("MISSING"))
            .when(is_kept, F.col(column))
            .otherwise(F.lit("OTHER")),
        )
    return data


def fit_model(spark: SparkSession) -> tuple[PipelineModel, dict[str, object]]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Model-ready dataset not found: {DATA_PATH}. "
            "Keep Dataset/nyc_311_model_ready.csv in this project."
        )

    data = spark.read.csv(str(DATA_PATH), header=True, inferSchema=True)
    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"Model-ready CSV is missing required columns: {sorted(missing_columns)}"
        )

    data = (
        data.filter(
            F.col("resolution_hours").isNotNull()
            & (F.col("resolution_hours") >= 0)
            & F.col("label").isNotNull()
        )
        .fillna("MISSING", subset=CATEGORICAL_FEATURES)
        .select(
            *CATEGORICAL_FEATURES,
            "hour",
            "day_of_week",
            "is_weekend",
            "latitude",
            "longitude",
            "has_coords",
            "resolution_hours",
            "label",
        )
        .cache()
    )
    training_data, _ = data.randomSplit([0.8, 0.2], seed=SEED)
    training_data = training_data.cache()
    grouped_data = None
    try:
        training_count = training_data.count()
        if training_count == 0:
            raise ValueError("No valid training rows were found in the model-ready CSV.")

        kept_values = {
            column: [
                row[column]
                for row in training_data.groupBy(column)
                .count()
                .filter(
                    (F.col("count") >= MIN_CATEGORY_COUNT)
                    & (F.col(column) != "MISSING")
                )
                .collect()
            ]
            for column in CATEGORICAL_FEATURES
        }
        grouped_data = group_rare_categories(training_data, kept_values).cache()

        category_arity = max(
            grouped_data.agg(F.countDistinct(column)).first()[0]
            for column in CATEGORICAL_FEATURES
        ) + 1
        max_bins = max(32, category_arity)

        indexers = [
            StringIndexer(
                inputCol=column,
                outputCol=f"{column}_idx",
                handleInvalid="keep",
            )
            for column in CATEGORICAL_FEATURES
        ]
        imputer = Imputer(
            strategy="median",
            inputCols=["latitude", "longitude"],
            outputCols=["latitude_imp", "longitude_imp"],
        )
        assembler = VectorAssembler(
            inputCols=[f"{column}_idx" for column in CATEGORICAL_FEATURES]
            + NUMERIC_FEATURES,
            outputCol="features",
        )
        forest = RandomForestRegressor(
            labelCol="label",
            featuresCol="features",
            numTrees=40,
            maxDepth=8,
            maxBins=max_bins,
            seed=SEED,
        )

        pipeline = Pipeline(stages=indexers + [imputer, assembler, forest]).fit(
            grouped_data
        )

        metadata = {
            "model": "Random Forest Regressor",
            "num_trees": 40,
            "max_depth": 8,
            "max_bins": max_bins,
            "seed": SEED,
            "min_category_count": MIN_CATEGORY_COUNT,
            "training_rows": training_count,
            "keep_values": kept_values,
            "category_values": {
                column: sorted({"MISSING", "OTHER", *kept_values[column]})
                for column in CATEGORICAL_FEATURES
            },
            "notebook_test_metrics": {
                "rmse_log1p_hours": 1.057,
                "mae_log1p_hours": 0.706,
                "r2": 0.821,
                "median_absolute_error_hours": 5.031,
            },
        }
        return pipeline, metadata
    finally:
        if grouped_data is not None:
            grouped_data.unpersist()
        training_data.unpersist()
        data.unpersist()
