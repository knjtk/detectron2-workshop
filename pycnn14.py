from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import cv2
import torch
import warnings
warnings.filterwarnings('ignore')

pretrained = 'COCO-Keypoints/keypoint_rcnn_R_50_FPN_1x.yaml'
pretrained_config = model_zoo.get_config_file(pretrained)
pretrained_weight = 'keypoint_rcnn_R_50_FPN_1x.pkl'

config = get_cfg()
config.merge_from_file(pretrained_config)
config.MODEL.WEIGHTS = pretrained_weight
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5     # เปลี่ยนเกณฑ์ความมั่นใจ (confidence) ได้ที่นี่
config.MODEL.DEVICE = 'cpu'

model = DefaultPredictor(config)

image = cv2.imread('source/person.jpg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

h, w = image.shape[:2]

image = cv2.resize(image, (w//2, h//2))

results = model(image)
metadata = MetadataCatalog.get('keypoints_coco_2017_train')

visualizer = Visualizer(
    image,
    metadata=metadata,
    scale=2.0,
)
out = visualizer.draw_instance_predictions(results["instances"].to("cpu"))

image = out.get_image()
image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
cv2.imshow('pycnn14.py', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
