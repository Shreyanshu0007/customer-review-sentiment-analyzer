import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords')
nltk.download('wordnet')
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/logistic_regression_sentiment.pkl")
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(words)

st.title("AI-Powered Customer Review Sentiment Analyzer")
st.write("Type a product review below, and get Positive, Neutral, or Negative sentiment from the Logistic Regression model.")
review = st.text_area("Enter your review here")

if st.button("Predict Sentiment"):
    cleaned_review = clean_text(review)
    review_tfidf = tfidf.transform([cleaned_review])
    prediction = model.predict(review_tfidf)
    if prediction[0] == 'Positive':
     st.success(f"Predicted Sentiment: {prediction[0]}")
    elif prediction[0] == 'Negative':
     st.error(f"Predicted Sentiment: {prediction[0]}")
    else:
     st.warning(f"Predicted Sentiment: {prediction[0]}")
