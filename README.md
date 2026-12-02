# Detectron2 workshop: object detection & instance segmentation

Hands-on course material I designed and taught as lead instructor for engineering students at the Department of Electrical Engineering, Silpakorn University. (สื่อการสอนเวิร์กช็อป Detectron2 สำหรับนักศึกษาวิศวกรรม)

Students go from running a pretrained model to training their own detector and segmentation model on data they annotate themselves.

## Contents

| Part | Topic |
|---|---|
| `pycnn01–14.py` | Warm-up scripts: environment check, pretrained Faster R-CNN / RetinaNet / Mask R-CNN / Keypoint R-CNN from the model zoo, visualisation, webcam inference |
| `workshop_1/` | Inference with the model zoo, reading predictions (boxes, classes, scores, masks) |
| `workshop_2/` | Training a detector on a custom COCO-format dataset (leaf) |
| `workshop_3/` | Road-sign detection, a multi-class custom dataset |
| `workshop_4/` | Pothole detection, a real-world inspection use case |
| `workshop_5/` | Students annotate their own objects (LabelMe), convert them to COCO, and train **RetinaNet**; evaluation and inference scripts |
| `workshop_6/` | **Mask R-CNN** instance segmentation on a custom dataset |

Each workshop has a Colab-ready notebook (`pycnn_wsXX_*.ipynb`) and, where needed, standalone `.py` scripts and the `config.yaml` used for training.

## Notes

- Images, trained weights (`.pth`, `.pkl`) and offline install wheels are **not included** to keep the repository small. COCO annotation JSONs are kept so the dataset structure is visible.
- Built for Detectron2 0.6 with PyTorch on Windows / Colab.

Related: my thesis uses Detectron2 Mask R-CNN and Faster R-CNN as baselines → [pollen-counting](https://github.com/knjtk/pollen-counting)
