import joblib
import string

#1.Tải mô hình đã lưu
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

#2.Hàm tiền xử lý
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

#3.Email thực tế cần dự đoán
new_email = ["Congratulations! You have won a voucher from our store. Please send me your delivery information by replying to this email."]

#Tiền xử lý
new_email_clean = [clean_text(email) for email in new_email]

#4.Biến đổi bằng vectorizer
new_email_tfidf = vectorizer.transform(new_email_clean)

#5.Dự đoán
prediction = model.predict(new_email_tfidf)
print("Kết quả:", "🚨 SPAM" if prediction[0] == 1 else "✅ HAM")
