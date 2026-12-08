# AI-Powered Customer Review Sentiment Analyzer

## Problem
A shop wants to know if its customers are happy or unhappy from their reviews, so it can fix problems fast, instead of reading thousands of reviews by hand.

## Dataset
Datafiniti Consumer Reviews of Amazon Products, from Kaggle. Over 34,000 reviews for Amazon products like Kindle and Fire TV Stick. After cleaning, about 27,870 reviews were used. Columns used: name, reviews.rating, reviews.text. Sentiment was made from rating: 4-5 Positive, 3 Neutral, 1-2 Negative.

## Live App
https://customer-review-sentiment-analyzer-shreyanshu.streamlit.app/

## What I Did
1. Load and explore the data with Pandas
2. Clean the data, keep only name, rating, and review text, remove missing rows
3. Make Sentiment label from rating with np.where
4. EDA, review length by Sentiment, bar chart of Sentiment counts
5. Text cleaning with NLTK, lower case, remove punctuation, remove stop words, lemmatization
6. TF-IDF, max_features 5000, train test split 80-20
7. Multinomial Naive Bayes model
8. Logistic Regression model
9. Logistic Regression with class_weight balanced, to fix class imbalance
10. Save models with joblib
11. Streamlit app to predict sentiment from a typed review
12. Added a Gemini LLM explanation (gemini-3.5-flash-lite) using the Gemini API — after the model predicts the sentiment, the LLM explains in one simple line why the review is Positive, Negative, or Neutral. The prediction still comes from the Logistic Regression model, the LLM only explains it.

## Results
Test data: 5,574 reviews, 5,191 Positive, 258 Neutral, 125 Negative. About 93% Positive, so the data is not balanced.

Logistic Regression, first model:
Accuracy 93.54%, Precision 91.50%, Recall 93.54%, F1 91.17%
Negative recall 0.14, Neutral recall 0.07, Positive recall 1.00

Logistic Regression, balanced model, with class_weight balanced:
Accuracy 80.48%, Precision 91.92%, Recall 80.48%, F1 85.11%

Accuracy went down, but the model now tries to find Negative and Neutral reviews too.

Note: models/logistic_regression_sentiment.pkl is the balanced model, saved after the first model, and the Streamlit app uses this balanced model.

## Business Insights
Most customers are happy, about 93% Positive. The first model guessed Positive almost every time, so it missed most Negative reviews. The balanced model is better for a real shop, because finding unhappy customers is the main job. In the Streamlit app, a happy review gives Positive in a green box, and an unhappy review gives Negative in a red box, after the balanced fix.

## How to Run the App
pip install -r requirements.txt
streamlit run app.py

Note: the Gemini explanation needs a Gemini API key, saved in Streamlit Secrets as GEMINI_API_KEY. The app still shows the sentiment prediction without it.

## Tools Used
Python, Pandas, NumPy, NLTK, Scikit-learn, TF-IDF, Multinomial Naive Bayes, Logistic Regression, Streamlit, Git, GitHub, joblib, Gemini API