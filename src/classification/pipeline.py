
from pathlib import Path
from src.classification.validator import validate_classification_request
from src.preprocessing.image_preprocessor import preprocess_image
from src.classification.clothing.classifier import ClothingClassifier
from src.classification.colour.classifier import ColourClassifier
from src.classification.posture.classifier import PostureClassifier
from src.classification.safety_equipment.classifier import SafetyEquipmentClassifier

# Map supported module names to their corresponding classifier classes
CLASSIFIER_MAP = {
    "clothing": ClothingClassifier,
    "colour": ColourClassifier,
    "posture": PostureClassifier,
    "safety_equipment": SafetyEquipmentClassifier
}

def run_classification_pipeline(module_name, image_path):
    """
    Runs the unified classification pipeline for a single image and module.

    Args:
        module_name (str): Target classification module.
        image_path (str or Path): Path to the image file.

    Returns:
        dict: Standardized classification result dictionary.
    """
    # Step 1: Validate request (checks module support, image existence/decoding, and config)
    validation_info = validate_classification_request(module_name, image_path)
    
    # Step 2: Preprocess the validated image
    image_array = preprocess_image(image_path)

    # Step 3: Select and instantiate the appropriate classifier module
    classifier_cls = CLASSIFIER_MAP[module_name]
    classifier = classifier_cls()

    # Step 4: Execute model prediction (gracefully handling stub NotImplementedError)
    try:
        result = classifier.predict(image_array)
    except NotImplementedError as e:
        # Formulate a structured return highlighting that the model is in development/stub status
        result = {
            "module": module_name,
            "prediction": None,
            "confidence": 0.0,
            "status": f"stub_not_implemented: {str(e)}"
        }

    return result
