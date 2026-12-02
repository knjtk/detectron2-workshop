from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer
from glob import glob
import cv2
import os
import matplotlib.pyplot as plt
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

val_images = sorted(glob(os.path.join(val_imgs, '*.jpg')))

sample_image = random.sample(val_images, k=4)
fig, axes = plt.subplots(ncols=2, nrows=2, figsize=(10, 10))

config = get_cfg()
config.merge_from_file('config.yaml')

config.MODEL.WEIGHTS = 'model_best.pth'     # เปลี่ยนที่ิอยู่โมเดลได้ที่นี่
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # เปลี่ยนเกณฑ์ความมั่นใจ (confidence) ได้ที่นี่
config.MODEL.DEVICE = 'cpu'

config.DATASETS.TEST = (dataset_name, )

model = DefaultPredictor(config)

for ax, image_path in zip(axes.flat, sample_image):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model(image)

    instances_cpu = results["instances"].to("cpu")

    visualizer = Visualizer(image, metadata=val_meta, scale=1.0)
    viz = visualizer.draw_instance_predictions(instances_cpu)

    ax.imshow(viz.get_image())
    ax.set_title(os.path.basename(image_path))
    ax.axis("off")
plt.tight_layout()
plt.show()
