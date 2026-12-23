# System Architecture

## Main pipeline

Input
  -> Preprocessing
  -> Classification modules
  -> Evaluation
  -> Inference
  -> API
  -> Dashboard

## Input types
- Images
- Uploaded videos
- Webcam streams
- CCTV streams (where authorized)

## Classification modules
- Clothing category
- Clothing colour
- Posture
- Safety equipment

Each module should be independently testable.

## Future integration
An external person detector may provide bounding boxes,
temporary tracking IDs and image crops through a documented interface.
