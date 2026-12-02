from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.engine import DefaultPredictor
import cv2, os, torch, warnings
import numpy as np
warnings.filterwarnings('ignore')

pretrained = 'COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_1x.yaml'
pretrained_config = model_zoo.get_config_file(pretrained)
pretrained_weight = 'mask_rcnn_R_50_FPN_1x.pkl'

config = get_cfg()
config.merge_from_file(pretrained_config)
config.MODEL.WEIGHTS = pretrained_weight
config.MODEL.DEVICE = 'cpu'
config.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.9

predictor = DefaultPredictor(config)

video_path = 'source/person2.mp4'
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
cap_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
cap_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

print('fps:', fps)
print('video width:', cap_w)
print('video height:', cap_h)

while True:
    ret, image = cap.read()

    if not ret:
        break

    outputs = predictor(image)
    instances = outputs['instances'].to('cpu')

    bboxes = instances.pred_boxes.tensor.numpy()
    scores = instances.scores.numpy()
    classes = instances.pred_classes.numpy()
    masks = instances.pred_masks.numpy()
    class_names = MetadataCatalog.get(config.DATASETS.TRAIN[0]).thing_classes

    image_copy = image.copy()

    color = [tuple(np.random.randint(0, 256, 3).tolist()) for _ in range(len(bboxes))]

    for i, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(image_copy, contours, color[i])

    alpha = 0.4
    image_copy = cv2.addWeighted(image_copy, alpha, image, 1 - alpha, 0)

    for i, (bbox, score, cls_id) in enumerate(zip(bboxes, scores, classes)):
        x1, y1, x2, y2 = list(map(int, bbox))

        cv2.rectangle(image_copy, (x1, y1), (x2, y2), color[i], 2)

        text = f'{class_names[int(cls_id)]}: {score*100:.2f}%'
        fontFace = cv2.FONT_HERSHEY_COMPLEX
        fontScale = 1
        thickness = 1

        (w, h), baseline = cv2.getTextSize(text, fontFace, fontScale, thickness)
        cv2.rectangle(image_copy, (x1, y1-baseline-h), (x1+w, y1), color[i], -1)
        cv2.putText(image_copy, text, (x1, y1-baseline), fontFace, fontScale, (0, 0, 0), thickness)
        
    cv2.imshow('pycnn12.py', image_copy)

    delay = int(1000/fps)
    key = cv2.waitKey(delay)
    if key == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()
