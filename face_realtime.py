import cv2
import numpy as np
from collections import deque, Counter
from mtcnn import MTCNN
import tensorflow as tf

from preprocessing import FacePreprocessing


class FaceRealtime:
    def __init__(
        self,
        model_path,
        label_map,
        img_size=(112,112),
        vote_size=5,
        detect_interval=5,
        confidence_threshold=0.75
    ):
        self.model = tf.keras.models.load_model(model_path)
        self.detector = MTCNN()
        self.preprocess = FacePreprocessing(img_size)

        self.label_map = label_map
        self.inverse_label_map = {v: k for k, v in label_map.items()}

        self.vote_size = vote_size
        self.pred_queues = {} # dict of deques untuk multi-face
        self.confidence_threshold = confidence_threshold

        # 🔥 optimasi
        self.detect_interval = detect_interval
        self.frame_count = 0
        self.last_faces = []

    # PREDICT
    def predict_face(self, face_img):
        img = self.preprocess.process_for_model(face_img)
        pred = self.model.predict(img, verbose=0)
        pred_scores = pred[0]
        best_label = int(np.argmax(pred_scores))
        best_confidence = float(np.max(pred_scores))

        # DEBUGGING ALASAN UNKNOWN
        label_name = self.inverse_label_map.get(best_label, "Tidak ada di map")
        print(f"[DEBUG] Prediksi: {label_name} (Class {best_label}) | Confidence: {best_confidence:.2f}")

        # Langsung kembalikan label prediksi tertinggi berapapun confidence-nya
        return best_label, best_confidence

    # VOTING
    def voting(self, label, face_idx=0):
        if face_idx not in self.pred_queues:
            self.pred_queues[face_idx] = deque(maxlen=self.vote_size)
            
        self.pred_queues[face_idx].append(label)

        if len(self.pred_queues[face_idx]) == self.vote_size:
            return Counter(self.pred_queues[face_idx]).most_common(1)[0][0]
        return label

    def resize_with_aspect_ratio(self, frame, max_width=640):
        h, w = frame.shape[:2]

        if w <= max_width:
            return frame

        scale = max_width / w
        new_w = int(w * scale)
        new_h = int(h * scale)

        return cv2.resize(frame, (new_w, new_h))

    # MAIN LOOP
    def run(self):
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Kamera tidak bisa dibuka")
            return

        print("Tekan 'q' untuk keluar")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = self.resize_with_aspect_ratio(frame,max_width=700)

            self.frame_count += 1

            if self.frame_count % self.detect_interval == 0:
                faces = self.detector.detect_faces(frame)
                self.last_faces = faces
            else:
                faces = self.last_faces

            # Urutkan wajah dari kiri ke kanan agar face_idx konsisten
            faces = sorted(faces, key=lambda f: f['box'][0])

            for face_idx, face in enumerate(faces):
                x, y, w, h = face['box']

                # Menambahkan margin 20% seperti waktu extract_faces untuk training (FaceDetector margin_ratio=0.2)
                img_h, img_w = frame.shape[:2]
                margin_x = int(w * 0.2)
                margin_y = int(h * 0.2)

                x1 = max(0, x - margin_x)
                y1 = max(0, y - margin_y)
                x2 = min(img_w, x + w + margin_x)
                y2 = min(img_h, y + h + margin_y)

                face_img = frame[y1:y2, x1:x2]
                if face_img.size == 0:
                    continue

                # predict
                label, confidence = self.predict_face(face_img)

                # voting
                final_label = self.voting(label, face_idx=face_idx)

                if final_label == "unknown face":
                    name = "unknown face"
                else:
                    name = self.inverse_label_map.get(final_label, "unknown face")

                # bounding box
                cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

                # label
                cv2.putText(
                    frame,
                    f"{name} ({confidence:.2f})",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0,255,0),
                    2
                )

            # =====================================================
            # DISPLAY
            # =====================================================
            cv2.imshow("Face Realtime (Fast MTCNN)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
    