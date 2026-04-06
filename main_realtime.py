from face_realtime import FaceRealtime
import os

from datasetloader import DatasetLoader

print("Memuat label dari dataset...")
loader = DatasetLoader("DATASET_FACES")
# Simulasikan pembuatan label_map persis seperti saat model dilatih di cnn_face.py
train_path = os.path.join(loader.base_path, "TRAINING")
loader._load_folder(train_path, update_label_map=True, is_train=False)

label_map = loader.label_map
print("Label map yang akan digunakan:", label_map)

app = FaceRealtime(
    model_path="face_model.keras",
    label_map=label_map,
    detect_interval=5
)

app.run()