"""
Streamlit entry point: `streamlit run ui/streamlit_app.py`.

One page: the Presales chat (ui/chat_page.py).
"""

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Cloud Presales Assistant", layout="wide")
st.navigation([st.Page("chat_page.py", title="Chat Presales", default=True)], position="hidden").run()
