import streamlit as st
import time
from langchain_groq import ChatGroq
from model import get_response, score_query  

st.set_page_config(page_title="Heart Health Chatbot", page_icon="❤️", layout="wide")

st.markdown("""
    <style>
        /* Background */
        .stApp {
            background-color: #f5f7fa;
        }
        
        /* Title */
        .title {
            text-align: center;
            font-size: 32px;
            color: #ff4b4b;
            font-weight: bold;
        }
        
        /* Chat message bubbles */
        .user-msg, .ai-msg {
            padding: 12px 15px;
            border-radius: 15px;
            margin: 5px 0;
            width: fit-content;
            max-width: 80%;
        }
        .user-msg {
            background-color: #4CAF50;
            color: white;
            align-self: flex-end;
        }
        .ai-msg {
            background-color: #ffffff;
            color: #333;
            border: 1px solid #ddd;
            align-self: flex-start;
        }

        /* Chat Container */
        .chat-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            max-width: 700px;
            margin: auto;
        }

        /* Chat Input Centering */
        .stChatInput {
            justify-content: center;
            display: flex;
        }
        
    </style>
""", unsafe_allow_html=True)

API_KEY = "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"
MODEL_NAME = "Gemma2-9b-It"
model = ChatGroq(model=MODEL_NAME, api_key=API_KEY)

st.markdown('<h1 class="title">💬 Heart Health Chatbot</h1>', unsafe_allow_html=True)
st.markdown("<div style='text-align:center; font-size:18px;'>Ask about your heart health based on different domains!</div>", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown("<div class='chat-container'>", unsafe_allow_html=True)
for message in st.session_state.messages:
    role_class = "user-msg" if message["role"] == "user" else "ai-msg"
    st.markdown(f"<div class='{role_class}'>{message['content']}</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

query = st.chat_input("Type your question...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    
    st.markdown(f"<div class='user-msg'>{query}</div>", unsafe_allow_html=True)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("⏳ *Thinking...*")
        time.sleep(1.5)

        domain_scores = score_query(query)
        best_domain = max(domain_scores, key=domain_scores.get)
        response = get_response(query, model)

        best_domain_msg = f"**🏆 Best Domain:** `{best_domain}` (Score: {domain_scores[best_domain]:.2f})\n\n"
        final_response =  response

        message_placeholder.markdown(f"<div class='ai-msg'>{final_response}</div>", unsafe_allow_html=True)

        st.session_state.messages.append({"role": "assistant", "content": final_response})
