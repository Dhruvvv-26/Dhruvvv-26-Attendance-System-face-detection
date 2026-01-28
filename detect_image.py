from ultralytics import YOLO
import os

# ---------------------------
# PATHS
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov11n_person_face_final.pt")

IMAGE_DIR = os.path.join(BASE_DIR, "Dataset_prep", "test_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "inference", "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# LOAD MODEL
# ---------------------------
model = YOLO(MODEL_PATH)

# ---------------------------
# RUN INFERENCE     
# ---------------------------
model.predict(
    source=IMAGE_DIR,
    conf=0.4,
    save=True,
    project=OUTPUT_DIR,
    name="image_results",
    exist_ok=True
)

print("✅ Image inference completed.")
