from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.data import MetadataCatalog
from detectron2 import model_zoo
import cv2, os, torch, warnings

warnings.filterwarnings("ignore")

pretrained_config = model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml")
pretrained_weight = 'faster_rcnn_R_50_FPN_1x.pkl'

config = get_cfg()
config.merge_from_file(pretrained_config)
config.MODEL.WEIGHTS = pretrained_weight
config.MODEL.DEVICE = "cpu"
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5 # Threshold

predictor = DefaultPredictor(config)

video_path = "source/person.mp4"
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

while True:
    ret, image = cap.read()

    if not ret:
        break

    outputs = predictor(image)

    instances = outputs["instances"]
    bboxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.numpy()
    classes = instances.pred_classes.numpy()

    class_names = MetadataCatalog.get(config.DATASETS.TRAIN[0]).thing_classes

    for bbox, score, class_id in zip(bboxes, scores, classes):
        x1, y1, x2, y2 = map(int, bbox)
        label = class_names[int(class_id)]

        # bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # label
        text = f"{label}: {score*100:.2f}%"
        fontFace = cv2.FONT_HERSHEY_COMPLEX
        fontScale = 1
        thickness = 1

        (w, h), baseline = cv2.getTextSize(text, fontFace, fontScale, thickness)
        cv2.rectangle(image, (x1, y1-baseline-h), (x1+w, y1), (0, 255, 0), -1)
        cv2.putText(image, text, (x1, y1-baseline), fontFace, fontScale, (0, 0, 0), thickness)

    cv2.imshow("pycnn06.py", image)

    delay = int(1000/fps)
    key = cv2.waitKey(delay)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
    
