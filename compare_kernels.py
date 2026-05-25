import pickle
import numpy as np
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

# Загрузка данных
with open('X_train.pkl', 'rb') as f:
    X_train, X_test, y_train, y_test = pickle.load(f)

print(f"Размер обучающей выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")

# ------------------------------------------------------------
# 1. Линейное ядро (LinearSVC)
# ------------------------------------------------------------
print("\n=== Linear SVM (LinearSVC) ===")
start = time.time()
linear = LinearSVC(C=0.01, max_iter=50000, dual='auto', random_state=42)
linear.fit(X_train, y_train)
linear_time = time.time() - start
y_pred = linear.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1: {f1_score(y_test, y_pred):.4f}")
print(f"Time: {linear_time:.1f} s")

# ------------------------------------------------------------
# Для нелинейных ядер используем SVC (может быть долго)
# Возьмём подвыборку для ускорения (если хотите полную – закомментируйте строки с subset)
# ------------------------------------------------------------
use_subset = True  # если False – обучение на всей выборке (может занять часы)
if use_subset:
    subset_size = 20000
    X_train_sub = X_train[:subset_size]
    y_train_sub = y_train[:subset_size]
    X_test_sub = X_test[:5000]
    y_test_sub = y_test[:5000]
    print(f"\nИспользуется подвыборка: train={subset_size}, test=5000")
else:
    X_train_sub, y_train_sub = X_train, y_train
    X_test_sub, y_test_sub = X_test, y_test

# ------------------------------------------------------------
# 2. RBF ядро
# ------------------------------------------------------------
print("\n=== RBF SVM ===")
rbf = SVC(kernel='rbf', C=1, gamma='scale', max_iter=50000, random_state=42)
start = time.time()
rbf.fit(X_train_sub, y_train_sub)
rbf_time = time.time() - start
y_pred = rbf.predict(X_test_sub)
print(f"Accuracy: {accuracy_score(y_test_sub, y_pred):.4f}")
print(f"Precision: {precision_score(y_test_sub, y_pred):.4f}")
print(f"Recall: {recall_score(y_test_sub, y_pred):.4f}")
print(f"F1: {f1_score(y_test_sub, y_pred):.4f}")
print(f"Time: {rbf_time:.1f} s")
print(f"Support vectors: {len(rbf.support_vectors_)}")

# ------------------------------------------------------------
# 3. Полиномиальное ядро degree=2
# ------------------------------------------------------------
print("\n=== Polynomial SVM (degree=2) ===")
poly = SVC(kernel='poly', degree=2, C=0.1, gamma='scale', coef0=1, max_iter=50000, random_state=42)
start = time.time()
poly.fit(X_train_sub, y_train_sub)
poly_time = time.time() - start
y_pred = poly.predict(X_test_sub)
print(f"Accuracy: {accuracy_score(y_test_sub, y_pred):.4f}")
print(f"Precision: {precision_score(y_test_sub, y_pred):.4f}")
print(f"Recall: {recall_score(y_test_sub, y_pred):.4f}")
print(f"F1: {f1_score(y_test_sub, y_pred):.4f}")
print(f"Time: {poly_time:.1f} s")
print(f"Support vectors: {len(poly.support_vectors_)}")

# ------------------------------------------------------------
# 4. Сигмоидное ядро
# ------------------------------------------------------------
print("\n=== Sigmoid SVM ===")
sig = SVC(kernel='sigmoid', C=0.1, gamma=0.001, coef0=1, max_iter=50000, random_state=42)
start = time.time()
sig.fit(X_train_sub, y_train_sub)
sig_time = time.time() - start
y_pred = sig.predict(X_test_sub)
print(f"Accuracy: {accuracy_score(y_test_sub, y_pred):.4f}")
print(f"Precision: {precision_score(y_test_sub, y_pred):.4f}")
print(f"Recall: {recall_score(y_test_sub, y_pred):.4f}")
print(f"F1: {f1_score(y_test_sub, y_pred):.4f}")
print(f"Time: {sig_time:.1f} s")
print(f"Support vectors: {len(sig.support_vectors_)}")