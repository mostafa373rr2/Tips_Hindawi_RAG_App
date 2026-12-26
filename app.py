import os
import streamlit as st

import db
from rag_core import RAG

st.set_page_config(page_title="THU Assistant", page_icon="🎓", layout="wide")
db.init_db()


@st.cache_resource(show_spinner="Loading models...")
def get_rag():
    return RAG()


st.session_state.rag = get_rag()

pages = [st.Page("user_page.py", title="User Chat", icon="💬", default=True)]
if os.path.exists("admin_page.py"):
    pages.append(st.Page("admin_page.py", title="Admin Dashboard", icon="📊"))

st.navigation(pages).run()
