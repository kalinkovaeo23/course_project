# svm_training.py
import cv2
import numpy as np
import joblib
import os
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import glob


class Config:
    WINDOW_SIZE = (64, 64)
    HOG_ORIENT = 11
    HOG_PPC = (16, 16)
    HOG_CPB = (2, 2)
    MODELS_DIR = "D:/PythonProject/course_project/models"
    DATA_DIR = "D:/PythonProject/course_project/data"


class ImprovedCarDetector:
    def __init__(self):
        self.scaler = None
        self.model = None

    def extract_features(self, image):
        """HOG + Color Histogram (YUV) — СТРОГО 64x64 перед всеми вычислениями"""
        if image is None:
            return None

        # КРИТИЧНО: всегда ресайзим ДО всех вычислений
        image = cv2.resize(image, Config.WINDOW_SIZE)
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)

        # HOG по всем 3 каналам
        hog_features = []
        for ch in range(3):
            feat = hog(
                yuv[:, :, ch],
                orientations=Config.HOG_ORIENT,
                pixels_per_cell=Config.HOG_PPC,
                cells_per_block=Config.HOG_CPB,
                block_norm='L2-Hys',
                transform_sqrt=True,
                feature_vector=True
            )
            hog_features.append(feat)
        hog_features = np.concatenate(hog_features)

        # Color Histogram по всем 3 каналам YUV, 32 бина
        hist_features = []
        for ch in range(3):
            hist = cv2.calcHist([yuv], [ch], None, [32], [0, 256]).flatten()
            hist_features.append(hist)
        hist_features = np.concatenate(hist_features)

        combined = np.concatenate((hog_features, hist_features))
        return combined

    def load_data(self):
        print("Загрузка данных...")
        pos_dir = os.path.join(Config.DATA_DIR, "vehicles/vehicles/vehicles")
        neg_dir = os.path.join(Config.DATA_DIR, "non-vehicles/non-vehicles/non-vehicles")
        penn_dir = os.path.join(Config.DATA_DIR, "PennFudanPed/PennFudanPed/PNGImages")

        X, y = [], []

        # --- Позитивные примеры + горизонтальный флип ---
        pos_files = glob.glob(os.path.join(pos_dir, "**", "*.*"), recursive=True)
        print(f"Найдено позитивных файлов: {len(pos_files)}")

        for f in pos_files:
            img = cv2.imread(f)
            if img is None:
                continue
            feat = self.extract_features(img)
            if feat is not None:
                X.append(feat)
                y.append(1)
            feat_flip = self.extract_features(cv2.flip(img, 1))
            if feat_flip is not None:
                X.append(feat_flip)
                y.append(1)

        n_pos = sum(1 for label in y if label == 1)
        print(f"Позитивных примеров с аугментацией: {n_pos}")

        # --- Позитивные примеры: KITTI (уже нарезанные 64x64) ---
        kitti_dir = os.path.join(Config.DATA_DIR, "kitti_cars")
        kitti_files = glob.glob(os.path.join(kitti_dir, "*.png"))
        print(f"Найдено KITTI патчей: {len(kitti_files)}")

        for f in kitti_files:
            img = cv2.imread(f)
            if img is None:
                continue
            feat = self.extract_features(img)
            if feat is not None:
                X.append(feat)
                y.append(1)

        n_pos = sum(1 for label in y if label == 1)
        print(f"Всего позитивных примеров: {n_pos}")

        # --- Негативные примеры: стандартные non-vehicles ---
        neg_files = glob.glob(os.path.join(neg_dir, "**", "*.*"), recursive=True)
        print(f"Найдено негативных файлов: {len(neg_files)}")

        np.random.seed(42)
        neg_files = list(np.random.permutation(neg_files))

        neg_count = 0
        for f in neg_files:
            if neg_count >= n_pos:
                break
            img = cv2.imread(f)
            if img is None:
                continue
            feat = self.extract_features(img)
            if feat is not None:
                X.append(feat)
                y.append(0)
                neg_count += 1
            if neg_count < n_pos:
                feat_flip = self.extract_features(cv2.flip(img, 1))
                if feat_flip is not None:
                    X.append(feat_flip)
                    y.append(0)
                    neg_count += 1

        print(f"Стандартных негативов: {neg_count}")

        # --- PennFudan пешеходы как негативные примеры ---
        # Нарезаем случайные патчи 64x64 из каждой картинки
        penn_files = glob.glob(os.path.join(penn_dir, "*.png"))
        print(f"Найдено PennFudan картинок: {len(penn_files)}")

        penn_count = 0
        patches_per_image = 6  # сколько патчей брать с каждой картинки

        for f in penn_files:
            img = cv2.imread(f)
            if img is None:
                continue
            h, w = img.shape[:2]
            if h < 64 or w < 64:
                continue

            for _ in range(patches_per_image):
                # случайный патч 64x64
                x = np.random.randint(0, w - 64)
                y_coord = np.random.randint(0, h - 64)
                patch = img[y_coord:y_coord + 64, x:x + 64]
                feat = self.extract_features(patch)
                if feat is not None:
                    X.append(feat)
                    y.append(0)
                    penn_count += 1
            # горизонтальный флип тоже
            img_flip = cv2.flip(img, 1)
            for _ in range(patches_per_image):
                x = np.random.randint(0, w - 64)
                y_coord = np.random.randint(0, h - 64)
                patch = img_flip[y_coord:y_coord + 64, x:x + 64]
                feat = self.extract_features(patch)
                if feat is not None:
                    X.append(feat)
                    y.append(0)
                    penn_count += 1

        print(f"PennFudan патчей добавлено: {penn_count}")
        print(f"Итого негативов: {sum(1 for label in y if label == 0)}")

        return np.array(X), np.array(y)

    def train(self):
        X, y = self.load_data()
        print(f"Всего примеров: {X.shape[0]}, признаков: {X.shape[1]}")
        print(f"Баланс классов — CAR: {(y == 1).sum()}, NON-CAR: {(y == 0).sum()}")

        # Нормализация
        self.scaler = StandardScaler()
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)

        # Разбивка с стратификацией
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        import pickle
        with open('X_train.pkl', 'wb') as f:
            pickle.dump((X_train, X_test, y_train, y_test), f)
        print("Выборка сохранена в X_train.pkl")

        self.model = LinearSVC(
            C=0.01,
            max_iter=50000,
            dual=False,
            class_weight='balanced',
            random_state=42
        )
        self.model.fit(X_train, y_train)

        print("\n=== РЕЗУЛЬТАТЫ ===")
        print(f"Train accuracy: {self.model.score(X_train, y_train):.4f}")
        print(f"Test accuracy:  {self.model.score(X_test, y_test):.4f}")
        print("\nClassification Report:")
        print(classification_report(
            y_test,
            self.model.predict(X_test),
            target_names=['Non-Car', 'Car']
        ))

        os.makedirs(Config.MODELS_DIR, exist_ok=True)
        model_path = os.path.join(Config.MODELS_DIR, "car_svm_v9kernel.pkl")
        scaler_path = os.path.join(Config.MODELS_DIR, "scaler_v9kernel.pkl")
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"\nМодель сохранена: {model_path}")
        print(f"Scaler сохранён: {scaler_path}")

        feature_info = {"feature_length": X.shape[1]}
        joblib.dump(feature_info, os.path.join(Config.MODELS_DIR, "feature_info.pkl"))
        print(f"Размер вектора признаков: {X.shape[1]}")


if __name__ == "__main__":
    print("=== ОБУЧЕНИЕ ДЕТЕКТОРА МАШИН ===")
    detector = ImprovedCarDetector()
    detector.train()