
import pytest
from src.classification.base_classifier import BaseClassifier
from src.classification.clothing.classifier import ClothingClassifier
from src.classification.colour.classifier import ColourClassifier
from src.classification.posture.classifier import PostureClassifier
from src.classification.safety_equipment.classifier import SafetyEquipmentClassifier

@pytest.mark.parametrize(
    "classifier_class,expected_name,expected_num_classes",
    [
        (ClothingClassifier, "clothing", 6),
        (ColourClassifier, "colour", 12),
        (PostureClassifier, "posture", 6),
        (SafetyEquipmentClassifier, "safety_equipment", 7),
    ]
)
def test_classifier_yaml_integration(classifier_class, expected_name, expected_num_classes):
    # 1. Instantiate classifier and check BaseClassifier inheritance
    classifier = classifier_class()
    assert isinstance(classifier, BaseClassifier)
    
    # 2. Verify module metadata
    assert classifier.module_name == expected_name
    
    # 3. Verify class labels are successfully loaded from YAML files
    assert isinstance(classifier.classes, list)
    assert len(classifier.classes) == expected_num_classes
    
    # 4. Ensure predict() remains a placeholder raising NotImplementedError
    with pytest.raises(NotImplementedError):
        classifier.predict(None)
