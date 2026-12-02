from glob import glob
from tqdm import tqdm
from labelme2coco import get_coco_from_labelme_folder, save_json
import datetime
import os
import random
import shutil
import json

date = datetime.datetime.now()

with open('object_name.txt', 'r', encoding='utf-8') as f:
    object_name = f.read().split('\n')

dataset_image_list = {
    name: glob(os.path.join('my_dataset', name, '*.jpg'))
    for name in object_name
}

folder_name = 'COCODataset'

def split_dataset(class_name, image_list):
    train = 0.8
    val = 1 - train
    train_n = round(train * len(image_list))
    val_n = len(image_list) - train_n
    random.shuffle(image_list)
    split_image_list = {
        'train': image_list[:train_n],
        'val': image_list[train_n:train_n+val_n]
    }
    for k, v in split_image_list.items():
        path = os.path.join(folder_name, f'{k}2017')
        os.makedirs(path, exist_ok=True)
        for image_path in tqdm(v, desc=f'[{k}] class_name'):
            filename = os.path.splitext(os.path.basename(image_path))[0]
            image_in = image_path
            image_out = os.path.join(path, f'{filename}.jpg')
            json_in = image_in.replace('jpg', 'json')
            json_out = image_out.replace('jpg', 'json')
            shutil.copy(image_in, image_out)
            shutil.copy(json_in, json_out)
    print(f'done with {class_name}')

def create_annotation(mode):
    os.makedirs(os.path.join(folder_name, 'annotations'), exist_ok=True)
    labelme_folder = os.path.join(folder_name, f'{mode}2017')
    export_dir = os.path.join(folder_name, 'annotations', f'instances_{mode}2017.json')
    coco = get_coco_from_labelme_folder(labelme_folder, category_id_start=1)
    save_json(coco.json, export_dir)

    with open(export_dir, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for x in data['images']:
        x['file_name'] = os.path.basename(x['file_name'])
    
    data['info'] = {
        'description': f'my_{mode}_dataset',
        'version': '1.0',
        'date_created': f'{date.year:04d}/{date.month:02d}/{date.day:02d}'
    }    

    with open(export_dir, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

def delete_labelme_json():
    labelme_dict = {mode: glob(os.path.join(folder_name, f'{mode}2017', '*.json'))
                    for mode in ['train', 'val']}

    for mode, labelme_list in labelme_dict.items():
        for labelme in tqdm(labelme_list, desc=f'[{mode}] remove labelme file :'):
            os.remove(labelme)

if __name__ == '__main__':
    for name, image_list in dataset_image_list.items():
        split_dataset(name, image_list)
    [create_annotation(mode) for mode in ['train', 'val']]
    delete_labelme_json()
    _ = input('')
        
