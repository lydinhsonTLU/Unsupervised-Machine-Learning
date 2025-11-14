
import time
import numpy as np
import warnings

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.sparse import issparse

# Import các biến từ pipeline tiền xử lý của bạn
# tien_xu_ly.py phải định nghĩa tfidf_matrix, vectorizer (tùy), df (tùy)
try:
    from tien_xu_ly import tfidf_matrix, vectorizer, df  # df, vectorizer có thể không cần thiết
except Exception as e:
    raise ImportError("Không thể import từ `tien_xu_ly.py`. "
                      "Hãy chắc chắn file tồn tại và định nghĩa tfidf_matrix, vectorizer, df (nếu có). "
                      f"Chi tiết: {e}")

# Import MyKMeans từ file kmeans_thucong.py
try:
    from kmeans_thucong import MyKMeans
except Exception as e:
    # Nếu kmeans_thucong.py không là module, cố gắng import bằng cách đọc từ file cùng thư mục
    raise ImportError("Không thể import MyKMeans từ `kmeans_thucong.py`. "
                      "Hãy chắc chắn file tồn tại và MyKMeans class được xuất sẵn. "
                      f"Chi tiết: {e}")

# Cấu hình đánh giá
N_CLUSTERS = 11
RANDOM_STATE = 42

# Để tránh cảnh báo khi dữ liệu nhỏ hoặc silhouette không thể tính cho k=1
warnings.filterwarnings("ignore", category=UserWarning)

def ensure_dense_if_needed(X):
    """
    Silhouette từ sklearn có thể chấp nhận ma trận sparse cho metric='euclidean' trong các phiên gần đây,
    nhưng MyKMeans hiện tại thực hiện toán học numpy (không hỗ trợ sparse). Chúng ta chuyển về dense
    nếu cần cho MyKMeans, nhưng giữ nguyên (sparse) cho scikit-learn khi có thể để tiết kiệm bộ nhớ.
    """
    if issparse(X):
        return X.toarray()
    return np.asarray(X)

def evaluate_sklearn_kmeans(X, n_clusters=N_CLUSTERS):
    """
    Huấn luyện KMeans từ scikit-learn và tính silhouette score.
    Trả về dict kết quả.
    """
    print("Huấn luyện sklearn KMeans...")
    start = time.time()
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    km.fit(X)
    elapsed = time.time() - start
    labels = km.labels_
    # silhouette_score chấp nhận sparse X nếu metric='euclidean' (phiên bản recent)
    try:
        score = silhouette_score(X, labels, metric='euclidean')
    except Exception:
        # Nếu lỗi (phiên bản sklearn cũ hoặc X sparse không được hỗ trợ), chuyển sang dense
        X_dense = ensure_dense_if_needed(X)
        score = silhouette_score(X_dense, labels, metric='euclidean')
    return {
        "model": "sklearn.KMeans",
        "n_clusters": n_clusters,
        "silhouette_score": float(score),
        "inertia": float(km.inertia_),
        "fit_time_s": elapsed
    }

def evaluate_my_kmeans(X, n_clusters=N_CLUSTERS):
    """
    Huấn luyện MyKMeans và tính silhouette score.
    MyKMeans yêu cầu X là ndarray (dense).
    """
    print("Huấn luyện MyKMeans (thủ công)...")
    X_dense = ensure_dense_if_needed(X)  # chuyển về dense nếu sparse
    start = time.time()
    mykm = MyKMeans(n_clusters=n_clusters, max_iter=200, random_state=RANDOM_STATE, tol=1e-4)
    mykm.fit(X_dense)
    elapsed = time.time() - start
    labels = mykm.labels
    # silhouette_score trên dense
    score = silhouette_score(X_dense, labels, metric='euclidean')
    inertia = float(mykm.inertia(X_dense))
    return {
        "model": "MyKMeans",
        "n_clusters": n_clusters,
        "silhouette_score": float(score),
        "inertia": inertia,
        "fit_time_s": elapsed
    }

def maybe_sample_for_silhouette(X, max_samples=5000, random_state=RANDOM_STATE):
    """
    Nếu dữ liệu quá lớn để tính silhouette cho toàn bộ, ta có thể lấy mẫu ngẫu nhiên.
    sklearn.metrics.silhouette_score có tham số sample_size trong một vài hàm nhưng để đơn giản
    chúng ta sẽ tự sample nếu cần.
    """
    n_samples = X.shape[0]
    if n_samples <= max_samples:
        return X
    print(f"Dữ liệu có {n_samples} mẫu — sẽ lấy mẫu {max_samples} mẫu ngẫu nhiên để tính silhouette.")
    rng = np.random.RandomState(random_state)
    idx = rng.choice(n_samples, size=max_samples, replace=False)
    if issparse(X):
        return X[idx]
    else:
        return X[idx, :]

def main():
    X = tfidf_matrix  # có thể là sparse hoặc dense
    # Nếu dữ liệu quá lớn, sample riêng cho silhouette (chúng ta dùng same sample cho cả 2 mô hình để công bằng)
    X_for_score = maybe_sample_for_silhouette(X, max_samples=3000)

    results = []

    # 1) Đánh giá sklearn KMeans trên X (dùng X chính để fit)
    try:
        res_sk = evaluate_sklearn_kmeans(X, n_clusters=N_CLUSTERS)
        # Tính silhouette trên cùng tập sample để đảm bảo công bằng (dùng labels dự đoán cho sample)
        # Lấy lại labels cho X_for_score
        km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
        km.fit(X)
        labels_sample = km.predict(X_for_score)
        try:
            score_sample = silhouette_score(X_for_score, labels_sample, metric='euclidean')
        except Exception:
            score_sample = silhouette_score(ensure_dense_if_needed(X_for_score), labels_sample, metric='euclidean')
        res_sk["silhouette_score_on_sample"] = float(score_sample)
        results.append(res_sk)
    except Exception as e:
        print("Lỗi khi đánh giá sklearn KMeans:", e)

    # 2) Đánh giá MyKMeans (lưu ý: bắt buộc dense)
    try:
        # Huấn luyện MyKMeans trên dense toàn bộ X (cẩn thận về bộ nhớ!)
        res_my = evaluate_my_kmeans(X, n_clusters=N_CLUSTERS)
        # Tính silhouette trên sample để đồng nhất
        X_for_score_dense = ensure_dense_if_needed(X_for_score)
        labels_sample_my = res_my_obj = None
        # Để có labels trên sample, cần sử dụng centroids của mykmeans để predict sample
        # Tái tạo MyKMeans fitted instance để lấy labels cho sample:
        mykm = MyKMeans(n_clusters=N_CLUSTERS, max_iter=200, random_state=RANDOM_STATE, tol=1e-4)
        mykm.fit(ensure_dense_if_needed(X))
        labels_sample_my = mykm.predict(ensure_dense_if_needed(X_for_score))
        score_sample_my = silhouette_score(X_for_score_dense, labels_sample_my, metric='euclidean')
        res_my["silhouette_score_on_sample"] = float(score_sample_my)
        results.append(res_my)
    except MemoryError:
        print("Bộ nhớ không đủ để huấn luyện MyKMeans trên toàn bộ dữ liệu (cần chuyển X sang sparse hoặc sample nhỏ hơn).")
    except Exception as e:
        print("Lỗi khi đánh giá MyKMeans:", e)

    # In kết quả
    print("\n--- KẾT QUẢ ĐÁNH GIÁ Silhouette ---")
    for r in results:
        print(f"Model: {r.get('model')}")
        print(f"  n_clusters: {r.get('n_clusters')}")
        print(f"  silhouette_score (fit full): {r.get('silhouette_score'):.6f}")
        if 'silhouette_score_on_sample' in r:
            print(f"  silhouette_score (on sample): {r.get('silhouette_score_on_sample'):.6f}")
        print(f"  inertia: {r.get('inertia'):.6f}")
        print(f"  fit time (s): {r.get('fit_time_s'):.2f}")
        print("")

if __name__ == "__main__":
    main()