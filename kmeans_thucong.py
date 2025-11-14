import numpy as np
import random

class MyKMeans:
    def __init__(self, n_clusters, max_iter=100, tol=1e-4, random_state=None):
        self.k = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X):
        if self.random_state:
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape

        # B1: Khởi tạo tâm cụm ngẫu nhiên
        random_idx = np.random.choice(n_samples, self.k, replace=False)       #chọn ngẫu nhiên self.k chỉ số khác nhau trong khoảng 0 .. n_samples-1.
        self.centroids = X[random_idx]
        
        for iteration in range(self.max_iter):
            # B2: Gán cụm cho từng điểm
            distances = self._compute_distances(X)
            self.labels = np.argmin(distances, axis=1)

            # B3: Cập nhật tâm cụm mới
            new_centroids = np.zeros_like(self.centroids)
            for i in range(self.k):
                points_in_cluster = X[self.labels == i]
                if points_in_cluster.shape[0] > 0:
                    new_centroids[i] = np.mean(points_in_cluster, axis=0)
                else:
                    # Nếu cụm rỗng, khởi tạo lại ngẫu nhiên
                    new_centroids[i] = X[random.randint(0, n_samples - 1)]

            # B4: Kiểm tra hội tụ
            diff = np.linalg.norm(self.centroids - new_centroids)
            if diff < self.tol:
                print(f"Hội tụ sau {iteration+1} vòng lặp.")
                break
            self.centroids = new_centroids

        #tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm gần nhất — chỉ số đo độ “chặt” của cụm (giá trị nhỏ hơn tốt hơn).
        self.inertia_ = np.sum(np.min(self._compute_distances(X), axis=1) ** 2)
        return self

    def _compute_distances(self, X):
        """Tính khoảng cách Euclidean giữa từng điểm và các tâm cụm"""
        distances = np.zeros((X.shape[0], self.k))
        for i in range(self.k):
            distances[:, i] = np.linalg.norm(X - self.centroids[i], axis=1)
        return distances

    def predict(self, X):
        """Gán nhãn cụm cho dữ liệu mới"""
        distances = self._compute_distances(X)
        return np.argmin(distances, axis=1)

    def inertia(self, X):
        """Tính tổng bình phương khoảng cách của các điểm đến tâm cụm"""
        distances = self._compute_distances(X)
        return np.sum(np.min(distances, axis=1) ** 2)


#=================MAIN==================
from tien_xu_ly import *

so_cum_k = 17

# Huấn luyện mô hình K-Means
kmeans = MyKMeans(n_clusters=so_cum_k, max_iter=100, random_state=42)
kmeans.fit(tfidf_matrix)

# In thông tin tóm tắt

# Gắn nhãn cụm vào DataFrame
df["cluster"] = kmeans.labels

# Hiển thị 10 tiêu đề đầu tiên của mỗi cụm
with pd.option_context('display.max_colwidth', None):
    for i in range(so_cum_k):
        print(f"\nCỤM {i}:")
        titles = df[df["cluster"] == i]["title"].head(10).tolist()
        for title in titles:
            print("-", title)


print("\n--- TÓM TẮT MÔ HÌNH K-MEANS ---")
print(f"Số cụm: {so_cum_k}")
print(f"Tổng bình phương sai số trong cụm (Inertia): {kmeans.inertia_:.4f}")

# In ra tọa độ tâm cụm
print("\n--- TỌA ĐỘ TÂM CỤM ---")
for i, centroid in enumerate(kmeans.centroids):
    print(f"Cụm {i}:")
    print(centroid)
    print("-" * 80)


# # Dự đoán cụm cho văn bản mới

# new_documents = [
#     "Ứng dụng trí tuệ nhân tạo trong y tế",
#     "Phát triển hệ thống mạng không dây tốc độ cao",
#     "dịch bằng ôtômát hữu hạn kết hợp với phương pháp phân tích bảng"
# ]

# # print("\n--- DỰ ĐOÁN DỮ LIỆU MỚI ------------------------")
# # for doc in new_documents:
# #     predicted_cluster = kmeans.predict_new_text(doc, vectorizer)

# new_tfidf = vectorizer.transform(new_documents)

# # Dự đoán cụm cho dữ liệu mới
# predicted_clusters = kmeans.predict(new_tfidf)

# # In kết quả
# print("\n--- DỰ ĐOÁN DỮ LIỆU MỚI ------------------------")
# for doc, cluster_id in zip(new_documents, predicted_clusters):
#     print(f"Văn bản: {doc}")
#     print(f"→ Dự đoán thuộc cụm: {cluster_id}")
