
from src.classification.base_classifier import BaseClassifier
from src.classification.config_loader import load_classification_config

class ColourClassifier(BaseClassifier):
    def __init__(self, config_path="configs/colour_classes.yaml"):
        super().__init__("colour")
        config = load_classification_config(config_path)
        self.classes = config["classes"]

    def predict(self, image):
        raise NotImplementedError(
            "Colour model has not been configured yet."
        )
