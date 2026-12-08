import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
from google import genai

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

def get_llm_explanation(review_text, sentiment):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = f"Explain in one simple line why this customer review is {sentiment}. Review: {review_text}"
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text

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
    try:
        explanation = get_llm_explanation(review, prediction[0])
        st.info(explanation)
    except Exception:
        st.info("LLM explanation is not available right now.")