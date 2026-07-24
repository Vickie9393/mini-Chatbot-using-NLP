import streamlit as st
import numpy as np
import joblib
import time
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the pre-trained data directly
vectorizer = joblib.load("vectorizer.pkl")
X_vector = joblib.load("question_vectors.pkl")
df = joblib.load("chatbot_data.pkl")
y = df['Answer']

st.title("Mini Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Let's start chatting! 👇"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What is up?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
       
        user_vector = vectorizer.transform([prompt])
        similarities = cosine_similarity(user_vector, X_vector)
        closest_match_idx = np.argmax(similarities)
   
        if similarities[0][closest_match_idx] < 0.2:
            assistant_response = "I'm sorry, I don't understand that question."
        else:
            assistant_response = y.iloc[closest_match_idx]
        

        
        for chunk in assistant_response.split():
            full_response += chunk + " "
            time.sleep(0.05)
            # Add a blinking cursor to simulate typing
            message_placeholder.markdown(full_response + "▌")
        message_placeholder.markdown(full_response)
        
    st.session_state.messages.append({"role": "assistant", "content": full_response})