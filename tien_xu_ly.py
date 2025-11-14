import json
import pandas as pd
import re
from underthesea import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords


# # Đọc file JSON
# file_path = "random_7500_records.jsonl"
# with open(file_path, "r", encoding="utf-8") as f:
#     data = json.load(f)


file_path = "random_1000_records.jsonl"
data = []
with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        data.append(json.loads(line.strip()))



# Chuyển sang DataFrame
df = pd.DataFrame(data)

stopwords_set = set(stopwords.words("english"))

# Ghép các trường cần thiết (Title + Abstract + Keywords)
def combine_text(row):
    title = row.get("title", "")
    abstract = row.get("abstract", "")
    keywords = " ".join(row.get("keywords", [])) if isinstance(row.get("keywords"), list) else ""
    return f"{title} {abstract} {keywords}"

df["text"] = df.apply(combine_text, axis=1)   #tạo thêm cột text trong dataframe

# Đọc file stopwords
def load_stopwords(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        stopwords = set(line.strip() for line in f if line.strip())
    return stopwords

stopwords_set = stopwords_set.union(load_stopwords("stop_words_english.txt"))


# Tiền xử lý nâng cao và lọc stopwords
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)  # giữ lại chữ cái, số và khoảng trắng
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)  # tách từ tiếng Anh
    tokens = [t for t in tokens if t not in stopwords_set and len(t) > 1 and not t.isdigit()]
    return " ".join(tokens)


df["clean_text"] = df["text"].apply(preprocess_text)                #tạo thêm cột clean_text trong dataframe sau khi tiền xử lý

# TF-IDF vectorization với tham số tối ưu
vectorizer = TfidfVectorizer(
    #max_features=10000,
    norm='l2',  # chuẩn hóa vector đầu ra
    smooth_idf=True,  # sử dụng IDF smoothed tránh chia cho 0
)
tfidf_matrix_sparse = vectorizer.fit_transform(df["clean_text"])                       #trả về ma trận thưa

tfidf_matrix = tfidf_matrix_sparse.toarray()


print("✅ Tiền xử lý và vector hóa TF-IDF hoàn tất.")
print(tfidf_matrix.shape)


# print(tfidf_matrix)
# print(df["clean_text"])

# Liệt kê tên cột
# print(df.columns.tolist())

# # Thông tin chi tiết (kiểu dữ liệu, số hàng không-null)
# print(df.info())

# # Xem 5 dòng đầu để biết nội dung từng cột
# print(df.head())
