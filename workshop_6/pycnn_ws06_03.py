from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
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
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # เปลี่ยนเกณฑ์ความมั่นใจ (confidence) ได้ที่นี่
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
    instances_cpu = results["instances"].to("cpu")

    visualizer = Visualizer(image, metadata=val_meta, scale=1.0)
    viz = visualizer.draw_instance_predictions(instances_cpu)
    
    cv2.imshow('', viz.get_image())
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
        
