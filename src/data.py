import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter
from pyspark.sql import functions as F
from databricks.connect import DatabricksSession
from pyspark.sql import SparkSession

DATASET_HANDLE = "karansarpal/fremtpl2-french-motor-tpl-insurance-claims"


def load_kaggle_data(file_path: str, preview_rows: int = 5) -> pd.DataFrame:
    """Load a CSV from the freMTPL2 Kaggle dataset and preview the first few rows."""
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        DATASET_HANDLE,
        file_path,
    )
    print(f"\nLoaded '{file_path}' — shape: {df.shape}")
    print(df.head(preview_rows))
    return df

def get_spark() -> SparkSession:
    """Create a remote Spark session via Databricks Connect (Serverless)."""
    return DatabricksSession.builder.serverless().getOrCreate()


def save_to_databricks(
    df: pd.DataFrame,
    target_table: str,
    spark: SparkSession | None = None,
) -> None:
    """Convert a pandas DataFrame to Spark and save it as a Bronze Delta table."""
    if spark is None:
        spark = SparkSession.builder.getOrCreate()

    spark_df = spark.createDataFrame(df).withColumn(
        "_ingested_at", F.current_timestamp()
    )

    (
        spark_df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target_table)
    )
    print(f"Saved {spark_df.count():,} rows to {target_table}")


if __name__ == "__main__":
    CATALOG = "workspace"
    SCHEMA = "nonlife_pricing"

    spark = get_spark()

    # 1. Frequency table (policies & claim counts)
    freq_df = load_kaggle_data("freMTPL2freq.csv")
    save_to_databricks(freq_df, f"{CATALOG}.{SCHEMA}.bronze_freq", spark=spark)

    # 2. Severity table (claim amounts)
    sev_df = load_kaggle_data("freMTPL2sev.csv")
    save_to_databricks(sev_df, f"{CATALOG}.{SCHEMA}.bronze_sev", spark=spark)