
import hashlib
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import UploadFile


async def read_csv_upload(file: UploadFile) -> pd.DataFrame:
    """Read and validate an uploaded CSV file."""

    if not file.filename:
        raise ValueError("No file was uploaded")

    if not file.filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are allowed")

    content = await file.read()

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


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_STORAGE_DIR = PROJECT_ROOT / "data" / "uploads"


def store_dataset(df: pd.DataFrame) -> str:
    """Store a DataFrame and return its unique reference."""

    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a Pandas DataFrame.")  # noqa: TRY004

    if df.empty:
        raise ValueError("Cannot store an empty dataset.")

    DATASET_STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_reference = str(uuid.uuid4())

    file_path = DATASET_STORAGE_DIR / f"{dataset_reference}.csv"

    df.to_csv(file_path, index=False)

    return dataset_reference


def get_dataset_metadata(dataset_reference: str) -> dict:
    """
    Retrieve metadata for a stored dataset.

    SHA-256 is calculated from the actual stored CSV bytes.
    """

    if not isinstance(dataset_reference, str):
        raise ValueError("Invalid dataset reference.")  # noqa: TRY004

    try:
        validated_reference = str(
            uuid.UUID(dataset_reference)
        )
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid dataset reference.") from exc

    file_path = (
        DATASET_STORAGE_DIR / f"{validated_reference}.csv"
    )

    if not file_path.is_file():
        raise ValueError("Dataset not found.")

    content = file_path.read_bytes()

    return {
        "dataset_reference": validated_reference,
        "dataset_filename": file_path.name,
        "dataset_size_bytes": len(content),
        "dataset_hash": hashlib.sha256(content).hexdigest(),
    }


def load_dataset(dataset_reference: str) -> pd.DataFrame:
    """Retrieve a stored DataFrame using its unique reference."""

    if not isinstance(dataset_reference, str):
        raise ValueError("Invalid dataset reference.")  # noqa: TRY004

    try:
        validated_reference = str(
            uuid.UUID(dataset_reference)
        )
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid dataset reference.") from exc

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
        raise ValueError(
            "Stored dataset is invalid or corrupted."
        ) from exc

    return df


def load_dataset_snapshot(dataset_reference: str) -> tuple[pd.DataFrame, dict]:
    """Load the dataset and identity metadata from the same immutable byte read."""
    if not isinstance(dataset_reference, str):
        raise ValueError("Invalid dataset reference.")  # noqa: TRY004
    try:
        validated_reference = str(uuid.UUID(dataset_reference))
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid dataset reference.") from exc

    file_path = DATASET_STORAGE_DIR / f"{validated_reference}.csv"
    if not file_path.is_file():
        raise ValueError("Dataset not found.")
    content = file_path.read_bytes()
    try:
        df = pd.read_csv(BytesIO(content))
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
    ) as exc:
        raise ValueError("Stored dataset is invalid or corrupted.") from exc
    metadata = {
        "dataset_reference": validated_reference,
        "dataset_filename": file_path.name,
        "dataset_size_bytes": len(content),
        "dataset_hash": hashlib.sha256(content).hexdigest(),
    }
    return df, metadata
