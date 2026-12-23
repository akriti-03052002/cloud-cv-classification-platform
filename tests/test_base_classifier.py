
import pytest

from src.classification.base_classifier import BaseClassifier


def test_base_classifier_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseClassifier("clothing")


def test_concrete_classifier_implements_predict():

    class ExampleClassifier(BaseClassifier):

        def predict(self, image):
            return self.create_result(
                prediction="upper_body_clothing",
                confidence=0.94
            )

    classifier = ExampleClassifier("clothing")
    result = classifier.predict(None)

    assert result["module"] == "clothing"
    assert result["prediction"] == "upper_body_clothing"
    assert result["confidence"] == 0.94
    assert result["status"] == "success"
