import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
#from kmeans_thucong import MyKMeans

from tien_xu_ly import *

wcss = []
K_range = range(2, 30)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(tfidf_matrix)
    wcss.append(kmeans.inertia_)  # inertia_ = tổng khoảng cách trong cụm

plt.plot(K_range, wcss, 'bo-')
plt.xlabel('Số cụm K')
plt.ylabel('WCSS (Tổng khoảng cách trong cụm)')
plt.title('Phương pháp Elbow để chọn K')
plt.show()


from kneed import KneeLocator


kl = KneeLocator(K_range, wcss, curve="convex", direction="decreasing")
print("✅ Số cụm tối ưu (k) =", kl.elbow)



# from sklearn.metrics import silhouette_score
# import matplotlib.pyplot as plt
# from sklearn.cluster import KMeans
# from tien_xu_ly import tfidf_matrix


# sil_scores = []
# K_range = range(2, 30)

# for k in K_range:
#     kmeans = KMeans(n_clusters=k, random_state=42)
#     labels = kmeans.fit_predict(tfidf_matrix)
#     score = silhouette_score(tfidf_matrix, labels)
#     sil_scores.append(score)

# plt.plot(K_range, sil_scores, 'ro-')
# plt.xlabel('Số cụm K')
# plt.ylabel('Silhouette Score')
# plt.title('Chỉ số Silhouette để chọn K tối ưu')
# plt.show()

# best_k = K_range[sil_scores.index(max(sil_scores))]
# print("K tối ưu:", best_k)

# from kneed import KneeLocator

# # Tìm điểm gấp khúc tự động
# kl = KneeLocator(K_range, sil_scores, curve="convex", direction="decreasing")
# print("✅ Số cụm tối ưu (k) =", kl.elbow)




# from sklearn.metrics import silhouette_score
# from sklearn.cluster import KMeans

# sil_scores = []
# K_range = range(2, 15)
# for k in K_range:
#     kmeans = KMeans(n_clusters=k, random_state=42)
#     labels = kmeans.fit_predict(tfidf_matrix)
#     sil_scores.append(silhouette_score(tfidf_matrix, labels))

# best_k = K_range[sil_scores.index(max(sil_scores))]
# print("K tối ưu theo Silhouette:", best_k)

