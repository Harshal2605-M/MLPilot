
import pandas as pd
import pytest

from app.services.dataset_service import (
    store_dataset,
    load_dataset,
)


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame({
        "age": [22, 25, 30, 35],
        "salary": [25000, 35000, 45000, 55000],
        "churn": [0, 1, 0, 1],
    })


def test_store_dataset_returns_reference(sample_dataframe):
    reference = store_dataset(sample_dataframe)

    assert isinstance(reference, str)
    assert len(reference) == 36


def test_load_stored_dataset(sample_dataframe):
    reference = store_dataset(sample_dataframe)

    loaded_df = load_dataset(reference)

    pd.testing.assert_frame_equal(
        loaded_df,
        sample_dataframe,
    )


def test_store_empty_dataset_raises_error():
    empty_df = pd.DataFrame()

    with pytest.raises(ValueError, match="empty dataset"):
        store_dataset(empty_df)


def test_store_invalid_input_raises_error():
    with pytest.raises(ValueError, match="Pandas DataFrame"):
        store_dataset([1, 2, 3])


def test_load_invalid_reference_raises_error():
    with pytest.raises(ValueError, match="Invalid dataset reference"):
        load_dataset("../../invalid")


def test_load_nonexistent_dataset_raises_error():
    import uuid

    reference = str(uuid.uuid4())

    with pytest.raises(ValueError, match="Dataset not found"):
        load_dataset(reference)
