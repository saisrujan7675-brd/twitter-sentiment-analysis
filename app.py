import streamlit as st
import joblib

# Load saved model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="Twitter Sentiment Analysis")

st.title("🐦 Twitter Sentiment Analysis")

text = st.text_area("Enter a tweet or sentence")

if st.button("Analyze Sentiment"):

    text_vectorized = vectorizer.transform([text])

    prediction = model.predict(text_vectorized)[0]

    st.subheader("Prediction")

    if prediction == "Positive":
        st.success(f"😊 {prediction}")

    elif prediction == "Negative":
        st.error(f"😞 {prediction}")

    else:
        st.info(f"😐 {prediction}")