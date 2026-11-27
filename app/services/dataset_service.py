import uuid
from pathlib import Path
import pandas as pd
from io import BytesIO
from fastapi import UploadFile


async def read_csv_upload(file: UploadFile) -> pd.DataFrame:

    if not file.filename:
        raise ValueError("No file was uploaded")

    if not file.filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are allowed")

    content = await file.read()

    # 4. Check whether the uploaded file is empty
    if not content:
        raise ValueError("Uploaded file is empty")

    try:
        df = pd.read_csv(BytesIO(content))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        raise ValueError(
            "Invalid or malformed CSV file"
        ) from exc

    return df


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset storage directory
DATASET_STORAGE_DIR = PROJECT_ROOT / "data" / "uploads"


def store_dataset(df: pd.DataFrame) -> str:
    """
    Store a DataFrame as a CSV file and return its unique reference.
    """

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot store an empty dataset.")

    # Ensure storage directory exists.
    DATASET_STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate a unique dataset reference.
    dataset_reference = str(uuid.uuid4())

    # Create storage path.
    file_path = DATASET_STORAGE_DIR / f"{dataset_reference}.csv"

    # Save DataFrame.
    df.to_csv(file_path, index=False)

    return dataset_reference


def load_dataset(dataset_reference: str) -> pd.DataFrame:
    """
    Retrieve a stored DataFrame using its unique reference.
    """

    if not isinstance(dataset_reference, str):
        raise ValueError("Invalid dataset reference.")

    try:
        # Validate UUID format.
        validated_reference = str(uuid.UUID(dataset_reference))
    except (ValueError, AttributeError):
        raise ValueError("Invalid dataset reference.")

    file_path = (
        DATASET_STORAGE_DIR / f"{validated_reference}.csv"
    )

    if not file_path.is_file():
        raise ValueError("Dataset not found.")

    try:
        df = pd.read_csv(file_path)
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        raise ValueError("Stored dataset is invalid or corrupted.") from exc

    return df
