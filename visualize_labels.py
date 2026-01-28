import os
import cv2

# ---------------------------------------------
# PATHS
# ---------------------------------------------
BASE_DIR = r"C:\Users\dhruv\OneDrive\Desktop\Attendance System\yolov8_env\yolov8_custom_model\auto_label_project"
IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "images")
LABEL_DIR = os.path.join(BASE_DIR, "dataset", "labels")
OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "visualized")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------
# COLORS (BGR)
# ---------------------------------------------
COLOR_PERSON = (0, 255, 0)   # Green
COLOR_FACE = (0, 0, 255)     # Red

# ---------------------------------------------
# PROCESS IMAGES
# ---------------------------------------------
for img_name in os.listdir(IMAGE_DIR):

    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(IMAGE_DIR, img_name)
    label_path = os.path.join(LABEL_DIR, img_name.rsplit(".", 1)[0] + ".txt")

    if not os.path.exists(label_path):
        print(f"⚠ No label file for {img_name}")
        continue

    img = cv2.imread(img_path)
    if img is None:
        continue

    h, w = img.shape[:2]

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        cls, xc, yc, bw, bh = map(float, line.split())

        # Convert YOLO → pixel coords
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        if int(cls) == 0:
            color = COLOR_PERSON
            label = "Person"
        else:
            color = COLOR_FACE
            label = "Face"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    save_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(save_path, img)

    print(f"✔ Visualized → {img_name}")

print("\n🎉 All images visualized and saved!")
print("📂 Check folder:", OUTPUT_DIR)
