import cv2
import os
from labelme2coco import get_coco_from_labelme_folder
from glob import glob

# เปลี่ยนชื่อวัตถุตามที่ใช้งาน
object_list = {name: 1 for name in ['ironman', 'remote', 'key']}

with open('object_name.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join([x for x in object_list.keys()]))

def save_image(name, image):
    path = os.path.join('my_dataset', name)
    os.makedirs(path, exist_ok=True)
    filename = f'{name}_{object_list[name]:02d}.jpg'
    cv2.imwrite(os.path.join(path, filename), image)
    print(f'[{name}] saved {os.path.join(path, filename)}')
    object_list[name] += 1
    if object_list[name] > 30:
        object_list[name] = 1
        
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
object_name = list(object_list.keys())

while cap.isOpened():
    ret, image = cap.read()
    if not ret:
        break
    image = cv2.flip(image, 1)
    cv2.imshow('', image)
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('a'):
        save_image(object_name[0], image)
    elif key == ord('s'):
        save_image(object_name[1], image)
    elif key == ord('d'):
        save_image(object_name[2], image)
cap.release()
cv2.destroyAllWindows()
