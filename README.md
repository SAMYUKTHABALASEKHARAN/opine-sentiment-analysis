# opiné. — The Sentiment Studio ✧

**An AI-powered product review sentiment analysis application built using Python and Machine Learning.**

opiné is a machine learning application that analyzes Amazon customer reviews and classifies them as Positive or Negative. It also provides an interactive space to explore customer feedback, compare product ratings, and analyze multiple reviews at once.

## ✨ Features

- **Review Analyzer:** Enter a customer review and predict its sentiment.
- **Explore Reviews:** Browse and filter customer reviews by keywords, brand, and sentiment.
- **Product Insights:** Explore product ratings and Positive, Neutral, and Negative customer feedback.
- **Bulk Review Analysis:** Upload a CSV file to classify multiple reviews simultaneously.
- **Interactive Interface:** A Pinterest-inspired lavender-themed Streamlit application.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Linear Support Vector Machine (Linear SVM)
- Streamlit
- Joblib
- Matplotlib
- Google Colab

## 🧠 Machine Learning Approach

The project uses Natural Language Processing (NLP) techniques to process customer review text.

1. Loaded and cleaned the Amazon product review dataset.
2. Removed missing review records and neutral reviews for binary model training.
3. Converted review text into numerical features using TF-IDF.
4. Trained and evaluated Logistic Regression and Linear SVM models.
5. Selected Linear SVM as the
