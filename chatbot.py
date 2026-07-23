import streamlit as st
import joblib

# Load model
model = joblib.load("chatbot_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="AI Chatbot")

st.title("🤖 AI Educational Chatbot")

question = st.text_input("Ask your question")

if st.button("Ask"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:
        question_vector = vectorizer.transform([question])

        answer = model.predict(question_vector)

        st.success(answer[0])