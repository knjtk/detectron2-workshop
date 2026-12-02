from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from glob import glob
import cv2
import os
import random
import torch
import json


path = 'COCODataset'
dataset_name = 'my_val_dataset'
val_imgs = os.path.join(path, 'val2017')
val_anns = os.path.join(path, 'annotations', 'instances_val2017.json')
register_coco_instances(dataset_name, {}, val_anns, val_imgs)

val_meta = MetadataCatalog.get(dataset_name)

with open(val_anns) as f:
    coco_json = json.load(f)
val_meta.thing_classes = [c['name'] for c in coco_json['categories']]

config = get_cfg()
config.merge_from_file('config.yaml')

config.MODEL.WEIGHTS = 'model_best.pth'     # เปลี่ยนที่ิอยู่โมเดลได้ที่นี่
config.MODEL.RETINANET.SCORE_THRESH_TEST = 0.5  # เปลี่ยนเกณฑ์ความมั่นใจ (confidence) ได้ที่นี่
config.MODEL.DEVICE = 'cpu'

config.DATASETS.TEST = (dataset_name, )

model = DefaultPredictor(config)

cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

while cap.isOpened():
    ret, image = cap.read()

    if not ret:
        break

    image = cv2.flip(image, 1)

    results = model(image)

    instances = results["instances"].to("cpu")

    boxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.tolist()
    classes = instances.pred_classes.tolist()

    for box, label, score in zip(boxes, classes, scores):
        x1, y1, x2, y2 = list(map(int, box))
        class_name = val_meta.thing_classes[label]

        fontFace = cv2.FONT_HERSHEY_COMPLEX
        fontScale = 1
        thickness = 1
        text = f'{class_name} {score*100:.2f}%'
        (w, h), baseline = cv2.getTextSize(text, fontFace, fontScale, thickness)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 5)
        cv2.rectangle(image, (x1, y1), (x1+w, y1+h+baseline), (255, 0, 0), -1)
        cv2.putText(image, text, (x1, y1+h), fontFace, fontScale, (255, 255, 255), thickness)

    cv2.imshow('', image)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
        
