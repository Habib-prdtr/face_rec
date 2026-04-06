import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from mtcnn import MTCNN
import os

def main():
    model_path = 'model/model.keras'
    le_path = 'model/le.pkl'

    if not os.path.exists(model_path) or not os.path.exists(le_path):
        print("Model atau LabelEncoder tidak ditemukan. Silakan jalankan `python main.py` terlebih dahulu untuk men-train model ulang.")
        # Fallback if using old .h5
        if os.path.exists('model/model.h5') and os.path.exists(le_path):
            model_path = 'model/model.h5'
        else:
            return

    print("Memuat model dan komponen deteksi...")
    try:
        model = load_model(model_path)
    except Exception as e:
        print(f"Gagal memuat model: {e}")
        return

    with open(le_path, 'rb') as f:
        le = pickle.load(f)

    detector = MTCNN()

    print("Membuka kamera... Tekan 'q' untuk keluar.")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Kamera tidak dapat diakses!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect faces
        try:
            faces = detector.detect_faces(frame)
        except Exception:
            faces = []

        for face_info in faces:
            x, y, w, h = face_info['box']
            x = max(0, x)
            y = max(0, y)

            # Extract face
            face_crop = frame[y:y+h, x:x+w]
            if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                continue

            # Preprocess
            face_resized = cv2.resize(face_crop, (160, 160)) / 255.0
            face_expanded = np.expand_dims(face_resized, axis=0)

            # Predict
            pred = model.predict(face_expanded, verbose=0)
            label_idx = np.argmax(pred)
            person = le.inverse_transform([label_idx])[0]
            confidence = pred[0][label_idx]

            # Thresholding untuk Unknown faces
            threshold = 0.80
            if confidence >= threshold:
                display_name = person
                color = (0, 255, 0) # Hijau
            else:
                display_name = "Unknown"
                color = (0, 0, 255) # Merah

            # Draw
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{display_name} ({confidence:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        cv2.imshow("Face Recognition Real-Time", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
