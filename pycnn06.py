from detectron2.config import get_cfg 
from detectron2.engine import DefaultPredictor
from detectron2.data import MetadataCatalog
from detectron2 import model_zoo
import cv2, os, torch, warnings

warnings.filterwarnings("ignore")

pretrained = 'COCO-Detection/faster_rcnn_R_50_FPN_1x.yaml'
pretrained_config = model_zoo.get_config_file(pretrained)
pretrained_weight = 'faster_rcnn_R_50_FPN_1x.pkl'

config = get_cfg()
config.merge_from_file(pretrained_config)
config.MODEL.WEIGHTS = pretrained_weight
config.MODEL.DEVICE = 'cpu'
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5 # Threshold

# model = YOLO('yolo11n.pt')

predictor = DefaultPredictor(config)

image_path = "source/person.jpg"
image = cv2.imread(image_path)

# results = model(image)

outputs = predictor(image)

print(outputs)

instances = outputs["instances"]
bboxes = instances.pred_boxes.tensor.cpu()
scores = instances.scores.cpu()
classes = instances.pred_classes.cpu()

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
cv2.waitKey(0)
cv2.destroyAllWindows()
    
