import os
import shutil
import random

base_path = "/home/tusharautade/Downloads/guns.yolov11/train"
valid_path = "/home/tusharautade/Downloads/guns.yolov11/valid"

os.makedirs(valid_path + "/images", exist_ok=True)
os.makedirs(valid_path + "/labels", exist_ok=True)

images = os.listdir(base_path + "/images")
random.shuffle(images)

split_ratio = 0.8
split_index = int(len(images) * split_ratio)

val_images = images[split_index:]

count = 0

for img in val_images:
    img_src = os.path.join(base_path, "images", img)
    img_dst = os.path.join(valid_path, "images", img)

    label_name = img.rsplit(".", 1)[0] + ".txt"
    
    # find matching label (important fix)
    labels = os.listdir(base_path + "/labels")
    match_label = None

    for l in labels:
        if l.startswith(img.rsplit(".", 1)[0]):
            match_label = l
            break

    if match_label:
        label_src = os.path.join(base_path, "labels", match_label)
        label_dst = os.path.join(valid_path, "labels", match_label)

        shutil.copy(img_src, img_dst)
        shutil.copy(label_src, label_dst)
        count += 1

print(f"✅ Validation set created with {count} images")
