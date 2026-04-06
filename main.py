from src.load_datase import load_dataset
from src.detect_face import detect_faces
from src.preprocess import preprocess_image
from src.train_model import train_model
from src.predict import predict_face
import os

def main():
    print("Memulai proses face recognition...")

    # Pastikan folder model ada
    os.makedirs('model', exist_ok=True)

    # 1. Load dataset
    print("Loading dataset...")
    images, labels, label_dict = load_dataset('dataset/')
    print(f"Dataset loaded: {len(images)} images, {len(label_dict)} persons")

    # 2. Detect faces and preprocess
    print("Detecting faces and preprocessing...")
    processed_images = []
    processed_labels = []
    for i, img in enumerate(images):
        face = detect_faces(img)
        if face is not None:
            proc = preprocess_image(face)
            processed_images.append(proc)
            processed_labels.append(labels[i])
        else:
            print(f"Face not detected in image {i}")

    print(f"Processed {len(processed_images)} faces")

    # 3. Train model
    print("Training model...")
    model, le = train_model(processed_images, processed_labels, 'model/model.keras')
    print("Model trained and saved to model/model.keras and le.pkl")

    # 4. Example prediction (opsional, jika ada gambar test)
    # print("Testing prediction...")
    # test_image_path = 'dataset/freya/1.png'
    # print(f"Testing image: {test_image_path}")
    # result = predict_face('model/model.keras', test_image_path, le)
    # print(f"Predicted person: {result}")

    print("Proses training selesai! Untuk melakukan prediksi realtime, buka terminal baru dan jalankan:")
    print("python realtime_camera.py")

if __name__ == "__main__":
    main()