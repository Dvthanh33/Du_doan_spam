#  1. Import thư viện
import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

#  2. Đọc dữ liệu
data = pd.read_csv('spam.csv', encoding='latin-1')
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Chuyển nhãn thành số: spam=1, ham=0
data['label_num'] = data['label'].map({'ham':0, 'spam':1})

#  3. Tiền xử lý văn bản
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))  # bỏ dấu câu
    return text

data['clean_message'] = data['message'].apply(clean_text)

# 4. Chia dữ liệu
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_message'], data['label_num'], test_size=0.2, random_state=42
)

#  5. Biến đổi TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 6. Huấn luyện mô hình
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

#  7. Dự đoán
y_pred = model.predict(X_test_tfidf)

#  8. Đánh giá
print("Độ chính xác:", accuracy_score(y_test, y_pred))
print("\nBáo cáo phân loại:\n", classification_report(y_test, y_pred))
print("\nMa trận nhầm lẫn:\n", confusion_matrix(y_test, y_pred))
import joblib

# Lưu
joblib.dump(model, 'spam_model.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')

#  Sau này chỉ cần tải lại
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')
