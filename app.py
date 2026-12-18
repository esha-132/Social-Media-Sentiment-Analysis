
import streamlit as st
import pandas as pd
import joblib
import re
from PIL import Image
import pytesseract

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


# Multiple File and Screenshot Analysis

st.header("Analyze Multiple Posts")

uploaded_files = st.file_uploader(
    "Upload CSV, Excel or Screenshots",
    type=["csv", "xlsx", "png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:

    all_posts = []

    for uploaded_file in uploaded_files:

        file_name = uploaded_file.name.lower()

        try:

            # CSV File
            if file_name.endswith(".csv"):

                df = pd.read_csv(uploaded_file)
                df.columns = df.columns.str.strip().str.lower()

                if "text" in df.columns:

                    for _, row in df.iterrows():

                        post_text = row["text"]

                        if pd.notna(post_text) and str(post_text).strip():

                            platform = row.get("platform", "CSV")

                            all_posts.append({
                                "text": str(post_text),
                                "platform": platform,
                                "source": uploaded_file.name
                            })

                else:
                    st.warning(
                        f"{uploaded_file.name} must contain a 'text' column."
                    )

            # Excel File
            elif file_name.endswith(".xlsx"):

                df = pd.read_excel(uploaded_file)
                df.columns = df.columns.str.strip().str.lower()

                if "text" in df.columns:

                    for _, row in df.iterrows():

                        post_text = row["text"]

                        if pd.notna(post_text) and str(post_text).strip():

                            platform = row.get("platform", "Excel")

                            all_posts.append({
                                "text": str(post_text),
                                "platform": platform,
                                "source": uploaded_file.name
                            })

                else:
                    st.warning(
                        f"{uploaded_file.name} must contain a 'text' column."
                    )

            # Screenshot OCR
            else:

                image = Image.open(uploaded_file)

                extracted_text = pytesseract.image_to_string(
                    image,
                    config="--psm 6"
                )

                if extracted_text.strip():

                    all_posts.append({
                        "text": extracted_text.strip(),
                        "platform": "Screenshot",
                        "source": uploaded_file.name
                    })

                else:
                    st.warning(
                        f"No readable text found in {uploaded_file.name}."
                    )

        except Exception as e:

            st.error(
                f"Could not process {uploaded_file.name}: {e}"
            )

    # Sentiment Analysis
    if all_posts:

        result_df = pd.DataFrame(all_posts)

        result_df["Sentiment"] = result_df["text"].apply(
            predict_sentiment
        )

        st.subheader("Analysis Results")

        st.dataframe(result_df, use_container_width=True)

        # Sentiment Distribution
        st.subheader("Sentiment Distribution")

        sentiment_counts = result_df["Sentiment"].value_counts()

        st.bar_chart(sentiment_counts)

        # Download Report
        csv_report = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Report",
            csv_report,
            "social_media_sentiment_report.csv",
            "text/csv"
        )

    else:

        st.warning("No valid posts found in the uploaded files.")

st.divider()

st.caption(
    "Built with Python, NLP, TF-IDF, OCR and Machine Learning."
)

