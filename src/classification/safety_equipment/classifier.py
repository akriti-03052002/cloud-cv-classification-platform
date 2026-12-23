
from src.classification.base_classifier import BaseClassifier
from src.classification.config_loader import load_classification_config

class SafetyEquipmentClassifier(BaseClassifier):
    def __init__(self, config_path="configs/safety_equipment_classes.yaml"):
        super().__init__("safety_equipment")
        config = load_classification_config(config_path)
        self.classes = config["classes"]

    def predict(self, image):
        raise NotImplementedError(
            "Safety equipment model has not been configured yet."
        )
