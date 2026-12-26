# THU Assistant

RAG chatbot over the Tips Hindawi University PDF: FAISS retrieval, cross-encoder
re-ranking, Groq LLM, Streamlit UI with chat history, feedback and admin dashboard.

## Run

1. Install Python 3.10+ and get an API key from https://console.groq.com
2. Clone this repository and open its folder
3. `python -m venv .venv`
4. Activate: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Mac/Linux)
5. `pip install -r requirements.txt`
6. Set the key:
   - PowerShell: `$env:GROQ_API_KEY="your_key"`
   - Mac/Linux: `export GROQ_API_KEY="your_key"`
7. `streamlit run app.py`

The app opens at http://localhost:8501. The first run downloads the models.
The admin dashboard has no login, so do not deploy it publicly.
