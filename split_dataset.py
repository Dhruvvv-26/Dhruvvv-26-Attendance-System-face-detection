import os
import shutil
import random

# -------------------------------
# BASE DIRECTORY
# -------------------------------
BASE_DIR = r"C:\Users\dhruv\OneDrive\Desktop\Attendance System\yolov8_env\yolov8_custom_model\auto_label_project"

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
LABELS_DIR = os.path.join(DATASET_DIR, "labels")

# OUTPUT (YOLO FORMAT)
OUT_IMAGES_TRAIN = os.path.join(DATASET_DIR, "images", "train")
OUT_IMAGES_VAL   = os.path.join(DATASET_DIR, "images", "val")
OUT_LABELS_TRAIN = os.path.join(DATASET_DIR, "labels", "train")
OUT_LABELS_VAL   = os.path.join(DATASET_DIR, "labels", "val")

VAL_RATIO = 0.2
MIN_BOX_AREA = 0.0005   # filter tiny boxes

# -------------------------------
# CREATE FOLDERS
# -------------------------------
for p in [OUT_IMAGES_TRAIN, OUT_IMAGES_VAL, OUT_LABELS_TRAIN, OUT_LABELS_VAL]:
    os.makedirs(p, exist_ok=True)

# -------------------------------
# HELPER: ANALYZE LABEL QUALITY
# -------------------------------
def analyze_label(label_path):
    person_count = 0
    face_count = 0
    tiny_boxes = 0

    with open(label_path, "r") as f:
        lines = f.readlines()

    if not lines:
        return None  # bad sample

    for line in lines:
        cls, x, y, w, h = map(float, line.strip().split())
        area = w * h

        if cls == 0:
            person_count += 1
        elif cls == 1:
            face_count += 1

        if area < MIN_BOX_AREA:
            tiny_boxes += 1

    return {
        "person": person_count,
        "face": face_count,
        "tiny": tiny_boxes
    }

# -------------------------------
# COLLECT CLEAN vs HARD IMAGES
# -------------------------------
clean_samples = []
hard_samples = []

for img in os.listdir(IMAGES_DIR):
    if not img.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    label = img.rsplit(".", 1)[0] + ".txt"
    label_path = os.path.join(LABELS_DIR, label)
    img_path = os.path.join(IMAGES_DIR, img)

    if not os.path.exists(label_path):
        continue

    stats = analyze_label(label_path)
    if stats is None:
        continue

    # CLEAN SAMPLE (ideal for val)
    if (
        stats["person"] >= 1 and
        abs(stats["person"] - stats["face"]) <= 1 and
        stats["tiny"] == 0
    ):
        clean_samples.append(img)
    else:
        hard_samples.append(img)

print(f"✅ Clean samples: {len(clean_samples)}")
print(f"⚠ Hard samples:  {len(hard_samples)}")

# -------------------------------
# SMART SPLIT
# -------------------------------
random.shuffle(clean_samples)
val_count = int(len(clean_samples) * VAL_RATIO)

val_images = clean_samples[:val_count]
train_images = clean_samples[val_count:] + hard_samples

# -------------------------------
# COPY FILES
# -------------------------------
def copy_pair(img_name, img_dst, label_dst):
    shutil.copy(os.path.join(IMAGES_DIR, img_name), img_dst)
    shutil.copy(
        os.path.join(LABELS_DIR, img_name.rsplit(".", 1)[0] + ".txt"),
        label_dst
    )

for img in train_images:
    copy_pair(img, OUT_IMAGES_TRAIN, OUT_LABELS_TRAIN)

for img in val_images:
    copy_pair(img, OUT_IMAGES_VAL, OUT_LABELS_VAL)

print("\n🎉 SMART DATASET SPLIT COMPLETED")
print(f"➡ Train images: {len(train_images)}")
print(f"➡ Val images:   {len(val_images)}")
