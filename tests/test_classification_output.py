
import pytest

from src.classification.output_schema import (
    create_classification_result
)


def test_valid_classification_result():
    result = create_classification_result(
        module="clothing",
        prediction="upper_body_clothing",
        confidence=0.94
    )

    assert result["module"] == "clothing"
    assert result["prediction"] == "upper_body_clothing"
    assert result["confidence"] == 0.94
    assert result["status"] == "success"


def test_confidence_must_be_between_zero_and_one():
    with pytest.raises(ValueError):
        create_classification_result(
            module="clothing",
            prediction="upper_body_clothing",
            confidence=1.5
        )


def test_confidence_must_be_numeric():
    with pytest.raises(TypeError):
        create_classification_result(
            module="clothing",
            prediction="upper_body_clothing",
            confidence="high"
        )
