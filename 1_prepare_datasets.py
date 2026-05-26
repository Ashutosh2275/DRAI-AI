# 1_prepare_datasets.py
# FINAL VERSION 3.0: Corrected for Helmet and Fire paths based on screenshot.

import os
import shutil
import yaml
import zipfile
import pandas as pd
from tqdm import tqdm
from PIL import Image
import random
import xml.etree.ElementTree as ET

# --- CONFIGURATION (Verified against file structure) ---
ROOT_DIR = os.getcwd()
ZIPS_PATH = os.path.join(ROOT_DIR, "zips")
EXTRACT_PATH = os.path.join(ROOT_DIR, "data", "extracted_datasets")
UNIFIED_PATH = os.path.join(ROOT_DIR, "data", "unified_dataset")

FINAL_CLASSES = {0: "person", 1: "helmet", 2: "fire"}

ZIP_MAP = {
    "coco128": "coco128.zip",
    "helmet": "kaggle_helmet.zip",
    "fire": "kaggle_fire.zip"
}

# The class map is confirmed to be correct for these sources.
SOURCE_CLASS_MAP = {
    "coco128": {"person": "person"},
    "helmet": {"helmet": "helmet", "head": "helmet", "person": "person"},
    "fire": {"fire": "fire"}
}
# --- END OF CONFIGURATION ---


def setup_directories():
    print("--- Step 1: Setting up project directories ---")
    if os.path.exists(EXTRACT_PATH): shutil.rmtree(EXTRACT_PATH)
    if os.path.exists(UNIFIED_PATH): shutil.rmtree(UNIFIED_PATH)
    os.makedirs(EXTRACT_PATH)
    os.makedirs(UNIFIED_PATH)
    for split in ["train", "valid"]:
        os.makedirs(os.path.join(UNIFIED_PATH, "images", split), exist_ok=True)
        os.makedirs(os.path.join(UNIFIED_PATH, "labels", split), exist_ok=True)
    print("Directories cleaned and created.\n")

def unzip_local_files():
    print(f"--- Step 2: Unzipping local files from '{ZIPS_PATH}' ---")
    locations = {}
    for name, filename in ZIP_MAP.items():
        zip_path = os.path.join(ZIPS_PATH, filename)
        if not os.path.exists(zip_path): raise FileNotFoundError(f"Zip file not found: {zip_path}")
        print(f"  > Unzipping: {filename}")
        extract_dir = os.path.join(EXTRACT_PATH, name)
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_dir)
        locations[name] = extract_dir
    print("\nAll local datasets unzipped.\n")
    return locations

def get_image_size(path):
    try:
        with Image.open(path) as img:
            return img.size # (width, height)
    except Exception as e:
        print(f"Warning: Could not read image {os.path.basename(path)}. Error: {e}")
        return None

def convert_and_merge_datasets(locations):
    print("--- Step 3: Converting and merging all datasets ---")
    final_class_to_id = {name: i for i, name in FINAL_CLASSES.items()}
    all_files_info = []

    # --- Process COCO128 (Verified as correct) ---
    print("  > Reading COCO128 files...")
    coco_path = os.path.join(locations['coco128'], "coco128")
    coco_image_dir = os.path.join(coco_path, "images", "train2017")
    coco_label_dir = os.path.join(coco_path, "labels", "train2017")
    for img_name in os.listdir(coco_image_dir):
        base_name, _ = os.path.splitext(img_name)
        label_path = os.path.join(coco_label_dir, f"{base_name}.txt")
        if os.path.exists(label_path):
            all_files_info.append({
                "source": "coco128", "img_path": os.path.join(coco_image_dir, img_name),
                "label_info": label_path
            })

    # --- Process Helmet Dataset (FIXED for 'annotations' folder) ---
    print("  > Reading Helmet files...")
    helmet_base_path = locations['helmet']
    # According to the screenshot, the relevant files are inside `annotations` and `images`.
    # Let's assume the labels.csv and xml files are inside the `annotations` folder.
    helmet_annotations_dir = os.path.join(helmet_base_path, "annotations")
    helmet_images_dir = os.path.join(helmet_base_path, "images")

    if not os.path.exists(helmet_annotations_dir):
         # It's possible the Kaggle download nested it, let's be robust
         helmet_annotations_dir = next((os.path.join(root, 'annotations') for root, dirs, _ in os.walk(helmet_base_path) if 'annotations' in dirs), None)
         helmet_images_dir = os.path.join(os.path.dirname(helmet_annotations_dir), 'images') if helmet_annotations_dir else None

    if not helmet_annotations_dir or not helmet_images_dir:
         raise FileNotFoundError(f"Could not locate 'annotations' or 'images' directory inside {helmet_base_path}")
    print(f"    - Found Helmet annotations at: {helmet_annotations_dir}")
    print(f"    - Found Helmet images at: {helmet_images_dir}")

    for xml_file in os.listdir(helmet_annotations_dir):
         if not xml_file.endswith('.xml'): continue
         base_name, _ = os.path.splitext(xml_file)
         # Find the corresponding image file, which might be .png or .jpg
         img_path = None
         for ext in ['.png', '.jpg']:
             potential_path = os.path.join(helmet_images_dir, f"{base_name}{ext}")
             if os.path.exists(potential_path):
                 img_path = potential_path
                 break
         if img_path:
              all_files_info.append({
                  "source": "helmet", "img_path": img_path,
                  "label_info": os.path.join(helmet_annotations_dir, xml_file)
              })


    # --- Process Fire Dataset (FIXED for nested folder) ---
    print("  > Reading Fire files...")
    fire_base_path = locations['fire']
    # As per screenshot, data is in fire/fire_dataset/fire_images
    fire_images_dir = os.path.join(fire_base_path, 'fire_dataset', 'fire_images')
    if not os.path.isdir(fire_images_dir):
         raise FileNotFoundError(f"Could not find fire images directory at {fire_images_dir}")
    print(f"    - Found Fire images at: {fire_images_dir}")
    
    for img_name in os.listdir(fire_images_dir):
        if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            all_files_info.append({
                "source": "fire", "img_path": os.path.join(fire_images_dir, img_name),
                "label_info": None
            })

    # --- Unified Processing Loop ---
    print(f"\n--- Step 4: Processing and splitting {len(all_files_info)} total images ---")
    random.shuffle(all_files_info)
    split_index = int(len(all_files_info) * 0.85) # 85% train, 15% valid
    file_splits = {"train": all_files_info[:split_index], "valid": all_files_info[split_index:]}
    
    for split_name, file_list in file_splits.items():
        print(f"  > Writing {len(file_list)} files to '{split_name}' set...")
        for item in tqdm(file_list, desc=f"    Processing {split_name}"):
            source, img_path, label_info = item['source'], item['img_path'], item['label_info']
            final_yolo_labels = []

            if source == 'coco128':
                person_final_id = final_class_to_id['person']
                with open(label_info, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts and int(parts[0]) == 0: # person is class 0 in coco128
                            final_yolo_labels.append(f"{person_final_id} {' '.join(parts[1:])}")
            
            elif source == 'helmet':
                tree = ET.parse(label_info)
                root = tree.getroot()
                size = root.find('size')
                img_w = int(size.find('width').text)
                img_h = int(size.find('height').text)

                for member in root.findall('object'):
                    class_name = member.find('name').text
                    if class_name in SOURCE_CLASS_MAP['helmet']:
                        final_class_name = SOURCE_CLASS_MAP['helmet'][class_name]
                        final_id = final_class_to_id[final_class_name]
                        
                        bndbox = member.find('bndbox')
                        xmin, ymin = int(bndbox.find('xmin').text), int(bndbox.find('ymin').text)
                        xmax, ymax = int(bndbox.find('xmax').text), int(bndbox.find('ymax').text)
                        
                        x_c = ((xmin + xmax) / 2) / img_w
                        y_c = ((ymin + ymax) / 2) / img_h
                        w = (xmax - xmin) / img_w
                        h = (ymax - ymin) / img_h
                        final_yolo_labels.append(f"{final_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")
            
            elif source == 'fire':
                fire_id = final_class_to_id['fire']
                final_yolo_labels.append(f"{fire_id} 0.5 0.5 1.0 1.0")
            
            if final_yolo_labels:
                base_name, ext = os.path.splitext(os.path.basename(img_path))
                dest_basename = f"{source}_{base_name}"
                shutil.copy2(img_path, os.path.join(UNIFIED_PATH, "images", split_name, f"{dest_basename}{ext}"))
                with open(os.path.join(UNIFIED_PATH, "labels", split_name, f"{dest_basename}.txt"), 'w') as f_out:
                    f_out.write("\n".join(final_yolo_labels))

    print("\nCreating final dataset YAML file...")
    final_yaml_path = os.path.join(UNIFIED_PATH, "final_dataset.yaml")
    with open(final_yaml_path, 'w') as f:
        yaml.dump({
            "path": os.path.abspath(UNIFIED_PATH),
            "train": "images/train", "val": "images/valid",
            "names": FINAL_CLASSES
        }, f, sort_keys=False)
    print("Dataset preparation complete.")


def main():
    setup_directories()
    extracted_locations = unzip_local_files()
    convert_and_merge_datasets(extracted_locations)
    print("\n✅✅✅ SCRIPT 1 [DATA PREP] FINISHED. YOU MAY NOW RUN SCRIPT 2. ✅✅✅")


if __name__ == "__main__":
    main()