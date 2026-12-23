
def create_classification_result(
    module,
    prediction,
    confidence,
    status="success"
):
    if not isinstance(confidence, (int, float)):
        raise TypeError("Confidence must be numeric")

    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1")

    return {
        "module": module,
        "prediction": prediction,
        "confidence": float(confidence),
        "status": status
    }
