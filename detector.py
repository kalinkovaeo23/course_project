# detector.py
import cv2
import numpy as np
import joblib
from skimage.feature import hog
import os
from collections import deque


class Config:
    HOG_ORIENT = 9
    HOG_PPC = (8, 8)
    HOG_CPB = (2, 2)


class VideoDetector:
    def __init__(self):
        self.car_model = joblib.load("D:/PythonProject/course_project/models/car_svm_final.pkl")
        self.person_model = joblib.load("D:/PythonProject/course_project/models/person_svm_final.pkl")
        print("Модели загружены")

    def extract_hog(self, image, window_size):
        """Та же функция, что и при обучении"""
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        features = []
        for ch in range(3):
            feat = hog(yuv[:, :, ch],
                       orientations=Config.HOG_ORIENT,
                       pixels_per_cell=Config.HOG_PPC,
                       cells_per_block=Config.HOG_CPB,
                       block_norm='L2-Hys',
                       transform_sqrt=True,
                       feature_vector=True)
            features.append(feat)
        return np.concatenate(features)

    def find_objects(self, img, ystart, ystop, scale, model, window_size):
        rectangles = []
        img_tosearch = img[ystart:ystop]

        if scale != 1:
            imshape = img_tosearch.shape
            img_tosearch = cv2.resize(img_tosearch,
                                      (int(imshape[1] / scale), int(imshape[0] / scale)))

        if img_tosearch.shape[0] < window_size[1] or img_tosearch.shape[1] < window_size[0]:
            return []

        # Sliding window с sub-sampling
        step = 2
        for y in range(0, img_tosearch.shape[0] - window_size[1], step * Config.HOG_PPC[1]):
            for x in range(0, img_tosearch.shape[1] - window_size[0], step * Config.HOG_PPC[0]):
                window = img_tosearch[y:y + window_size[1], x:x + window_size[0]]

                if window.shape[:2] != window_size:
                    continue

                features = self.extract_hog(window, window_size)
                prediction = model.predict([features])[0]

                if prediction == 1:
                    x1 = int(x * scale)
                    y1 = int(y * scale) + ystart
                    x2 = int((x + window_size[0]) * scale)
                    y2 = int((y + window_size[1]) * scale)
                    rectangles.append(((x1, y1), (x2, y2)))

        return rectangles

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        draw_img = frame.copy()

        # === Люди (нижняя часть) ===
        person_rects = []
        person_zones = [(int(h * 0.5), h, 1.0), (int(h * 0.55), h, 1.3)]
        for ystart, ystop, scale in person_zones:
            rects = self.find_objects(frame, ystart, ystop, scale,
                                      self.person_model, (64, 128))
            person_rects.extend(rects)

        # === Машины ===
        car_rects = []
        car_zones = [(int(h * 0.3), int(h * 0.75), 0.8),
                     (int(h * 0.35), int(h * 0.8), 1.0),
                     (int(h * 0.4), int(h * 0.85), 1.4)]
        for ystart, ystop, scale in car_zones:
            rects = self.find_objects(frame, ystart, ystop, scale,
                                      self.car_model, (64, 64))
            car_rects.extend(rects)

        # Простой NMS
        def simple_nms(rects, threshold=0.4):
            if not rects: return []
            boxes = np.array([[r[0][0], r[0][1], r[1][0], r[1][1]] for r in rects])
            # Здесь можно улучшить с cv2.dnn.NMSBoxes
            return rects  # временно возвращаем все

        car_rects = simple_nms(car_rects)
        person_rects = simple_nms(person_rects)

        # Отрисовка
        for (x1, y1), (x2, y2) in car_rects:
            cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(draw_img, "CAR", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        for (x1, y1), (x2, y2) in person_rects:
            cv2.rectangle(draw_img, (x1, y1), (x2, y2), (255, 0, 0), 3)
            cv2.putText(draw_img, "PERSON", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        return draw_img, len(car_rects), len(person_rects)


if __name__ == "__main__":
    detector = VideoDetector()

    cap = cv2.VideoCapture("D:/PythonProject/course_project/data/videos/test_video_bad.mp4")
    output_dir = "D:/PythonProject/course_project/output/detected"
    os.makedirs(output_dir, exist_ok=True)

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 5 != 0:  # каждый 5-й кадр
            continue

        result, cars, people = detector.process_frame(frame)

        cv2.putText(result, f"Cars: {cars}  People: {people}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Detection", result)
        cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:05d}.jpg"), result)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Готово!")