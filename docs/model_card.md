# Model Card

## Model

- Task: single-class object detection
- Class: `solar-panel`
- Architecture family: YOLOv8-s
- Framework: MMYOLO / MMDetection / MMEngine
- Training input: `640 × 640`
- Deployment context: UAV visible-light imagery and DJI quantization workflow

## Intended Use

The model is intended to locate solar-panel regions in visible-light aerial or inspection images. It can support offline image review, inspection-result visualization, and quantization workflow validation.

It should not be treated as a safety-critical autonomous decision system. Predictions require confidence filtering, visual review, and scenario-specific validation.

## Evaluation Evidence

| Checkpoint / evaluation context | mAP50-95 | mAP50 | mAP75 |
| --- | ---: | ---: | ---: |
| Main collaborative baseline / fixed test split | ~0.977 | 1.000 | ~0.989 |
| Small-dataset fine-tune / matching test split | 0.285 | 0.663 | 0.229 |
| Small-dataset fine-tune / external test split | 0.011 | 0.092 | 0.000 |

The splits differ in source and annotation style. The table documents observed behavior; it is not a controlled same-split comparison.

## Ownership and Provenance

The strongest checkpoint was provided by a project collaborator. Work represented in this repository includes model evaluation, small-dataset adaptation, data conversion, badcase analysis, configuration management, and DJI handoff preparation. Private checkpoints and datasets are intentionally excluded.

## Limitations

- Sensitivity to flight altitude, viewing angle, compression, reflection, occlusion, and target scale.
- False positives on dark roofs, repeated rectangular textures, awnings, vehicles, shadows, and grass.
- Performance degradation when annotation policy changes from a whole-panel box to component-level boxes.
- No public artifact is provided to independently recompute the historical metrics.
- Quantized-device accuracy and latency must be measured on the target DJI hardware.

## Recommended Validation Before Deployment

1. Build a unified, versioned validation set with one annotation policy.
2. Report mAP50-95, mAP50, mAP75 and size-specific metrics on that same set.
3. Review false positives and false negatives by scene source.
4. Compare FP32 and quantized outputs on identical images.
5. Record score threshold, NMS threshold, input resolution and device latency with the released result.
