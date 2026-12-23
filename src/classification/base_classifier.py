
from abc import ABC, abstractmethod

from src.classification.output_schema import (
    create_classification_result
)


class BaseClassifier(ABC):

    def __init__(self, module_name):
        self.module_name = module_name

    @abstractmethod
    def predict(self, image):
        pass

    def create_result(self, prediction, confidence):
        return create_classification_result(
            module=self.module_name,
            prediction=prediction,
            confidence=confidence
        )
