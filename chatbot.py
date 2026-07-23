import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("chatbot_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Page Configuration
st.set_page_config(
    page_title="AI Educational Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Title
st.title("🤖 AI Educational Chatbot")
st.write("Ask me anything about Artificial Intelligence and Machine Learning!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# User input
user_input = st.chat_input("Type your question here...")

if user_input:

    # Show user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    # Predict response
    user_vector = vectorizer.transform([user_input])
    response = model.predict(user_vector)[0]

    # Show bot response
    with st.chat_message("assistant"):
        st.write(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

# Sidebar
with st.sidebar:
    st.title("📌 About")

    st.write("""
This chatbot is developed using:

- Python
- Streamlit
- TF-IDF
- Logistic Regression
- Scikit-learn
    """)

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []
        st.rerun()