
import streamlit as st
import pandas as pd
import joblib
import re

# Load trained model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# Prediction function
def predict_sentiment(text):
    cleaned = clean_text(text)
    transformed = vectorizer.transform([cleaned])
    prediction = model.predict(transformed)[0]

    labels = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }

    return labels[int(prediction)]

# Website heading
st.title("📊 Social Media Sentiment Analysis")

st.write(
    "Analyze English social media posts "
    "using Artificial Intelligence and Machine Learning."
)

st.divider()

# Single text analysis
st.header("Analyze a Social Media Post")

user_text = st.text_area(
    "Enter your post:",
    placeholder="I really love this product!"
)

if st.button("Analyze Sentiment"):

    if user_text.strip():
        result = predict_sentiment(user_text)

        if result == "Positive":
            st.success("😊 Positive Sentiment")

        elif result == "Negative":
            st.error("😞 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

    else:
        st.warning("Please enter some text.")

st.divider()

# CSV analysis
st.header("Analyze Multiple Posts")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    if "text" in df.columns:
        df["Sentiment"] = df["text"].apply(
            predict_sentiment
        )

        st.subheader("Analysis Results")
        st.dataframe(df)

        st.subheader("Sentiment Distribution")
        st.bar_chart(df["Sentiment"].value_counts())

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Report",
            csv,
            "sentiment_report.csv",
            "text/csv"
        )

    else:
        st.error("Your CSV must contain a column named text.")

st.divider()

st.caption("Built with Python, NLP, TF-IDF and Machine Learning.")
