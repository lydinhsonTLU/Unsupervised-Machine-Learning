from sklearn.cluster import KMeans, MiniBatchKMeans
from scipy.sparse import csr_matrix
import numpy as np
from tien_xu_ly import * 

# --- 1. Huấn luyện mô hình phân cụm ---
n_clusters = 9
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
kmeans.fit(tfidf_matrix)

# --- 2. Gán nhãn cụm cho dữ liệu ban đầu ---
import pandas as pd

df["cluster"] = kmeans.labels_

# In tiêu đề đầy đủ của 1o bài báo đầu tiên trong mỗi cụm
with pd.option_context('display.max_colwidth', None):
    for i in range(n_clusters):
        print(f"\nCỤM {i}:")
        titles = df[df["cluster"] == i]["title"].head(10).tolist()
        for title in titles:
            print("-", title)

# --- 4. Dự đoán dữ liệu mới ---
# Giả sử có danh sách văn bản mới cần phân cụm:
new_documents = [
    "Ứng dụng trí tuệ nhân tạo trong y tế",
    "Phát triển hệ thống mạng không dây tốc độ cao"
]

# Biến đổi văn bản mới sang TF-IDF (giống pipeline ban đầu)

new_tfidf = vectorizer.transform(new_documents)

# Dự đoán cụm cho dữ liệu mới
predicted_clusters = kmeans.predict(new_tfidf)

# In kết quả
print("\n--- DỰ ĐOÁN DỮ LIỆU MỚI ------------------------")
for doc, cluster_id in zip(new_documents, predicted_clusters):
    print(f"Văn bản: {doc}")
    print(f"→ Dự đoán thuộc cụm: {cluster_id}")


#================xu thế
# import pandas as pd
# import matplotlib.pyplot as plt

# # Thống kê số lượng bài báo theo năm và cụm
# trend = df.groupby(["Year", "cluster"]).size().reset_index(name="count")

# # Vẽ biểu đồ xu hướng cho từng cụm
# plt.figure(figsize=(10, 6))
# for c in sorted(df["cluster"].unique()):
#     cluster_data = trend[trend["cluster"] == c]
#     plt.plot(cluster_data["Year"], cluster_data["count"], marker="o", label=f"Cụm {c}")

# plt.title("Xu hướng số lượng bài báo theo năm và cụm")
# plt.xlabel("Năm xuất bản")
# plt.ylabel("Số lượng bài báo")
# plt.legend()
# plt.grid(True)
# plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Thống kê số lượng bài báo theo năm và cụm
trend = df.groupby(["Year", "cluster"]).size().reset_index(name="count")

# Lấy danh sách năm và cụm
years = sorted(trend["Year"].unique())
clusters = sorted(df["cluster"].unique())

# Tạo vị trí cột cho từng năm
x = np.arange(len(years))
width = 0.8 / len(clusters)  # độ rộng cột cho mỗi cụm

plt.figure(figsize=(12, 6))

# Vẽ từng cụm bằng cột riêng biệt
for i, c in enumerate(clusters):
    cluster_data = trend[trend["cluster"] == c]
    counts = [cluster_data[cluster_data["Year"] == y]["count"].sum() if y in cluster_data["Year"].values else 0 for y in years]
    plt.bar(x + i*width, counts, width=width, label=f"Cụm {c}")

# Cấu hình biểu đồ
plt.title("Xu hướng số lượng bài báo theo năm và cụm")
plt.xlabel("Năm xuất bản")
plt.ylabel("Số lượng bài báo")
plt.xticks(x + width*(len(clusters)/2), years)  # canh giữa nhãn năm
plt.legend(title="Cụm")
plt.grid(axis="y", linestyle="--", alpha=0.7)

plt.tight_layout()
plt.show()


#============= các từ đặc trưng
# Lấy các từ quan trọng nhất trong mỗi cụm
terms = vectorizer.get_feature_names_out()
order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]  # chỉ số các từ có trọng số cao

num_keywords = 20  # số từ khóa tiêu biểu mỗi cụm
for i in range(n_clusters):
    print(f"\nCỤM {i} (chủ đề gợi ý):")
    topic_keywords = [terms[ind] for ind in order_centroids[i, :num_keywords]]
    print(", ".join(topic_keywords))

