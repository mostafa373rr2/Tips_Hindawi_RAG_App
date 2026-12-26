# THU Assistant: RAG Chatbot for Tips Hindawi University

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about Tips Hindawi University (THU) using one PDF as its only source. It has a Streamlit interface with a chat page and an admin dashboard.

## Goal and scope

This is a task project for building and **evaluating** a RAG pipeline, not a production system. The focus is on seeing the results and comparing them, for example retrieval order before and after re-ranking.

For the same reason, the user page and the admin dashboard live in **one app**: it is faster to build and run, and you can ask a question and immediately inspect how it was answered.

Out of scope: uploading other PDFs, document summarization, login/registration and multiple users.

## Features

### User page

- Chat interface with streaming answers.
- Follow-up questions that understand the previous context.
- Source citations: page number, chunk ID and chunk text.
- Suggested questions.
- Chat history: new chat, continue, delete, and export to Markdown (questions and answers).
- Helpful / Not Helpful feedback with an optional comment.
- Automatic saving of every question and answer.

### Admin dashboard

| Tab | What it shows |
|---|---|
| Overview | Total questions, feedback counts, helpful rate, "Not mentioned" rate |
| Retrieval & Re-ranking | Retrieval and re-ranking time, scores, order before and after, offline Hit@3 / MRR@3 test |
| Latency & Tokens | Generation time, time to first token, follow-up rewrite time, token usage |
| API & Errors | Last request status, success rate, API test button, error logs |
| Response Review | Every question and answer with its sources, rating and comment |

A sidebar button downloads the database.

## RAG pipeline

```
Indexing:   PDF -> text extraction and cleaning -> word chunks -> embeddings -> FAISS

Answering:  question -> rewrite (follow-ups only) -> FAISS top 8
            -> cross-encoder top 3 -> prompt -> LLM -> streamed answer
```

| Step | Choice |
|---|---|
| PDF loader | `PDFPlumberLoader` |
| Framework | LangChain |
| Chunking | Word-based, 80 words per chunk, 20 words overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalized) |
| Vector store | FAISS |
| Re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | `openai/gpt-oss-120b` through the Groq API, temperature 0 |

1. **Load and clean.** Text is extracted page by page. Bullets, page numbers, extra spaces and the end marker are removed. The page of every word is kept for citations.
2. **Chunking.** The whole document is split by **word count** (not by characters, topics or semantic similarity). An 80-word window moves 60 words at a time, so neighbouring chunks share 20 words and context is not lost at the borders. The document (4 pages, 542 words) gives 9 chunks.
3. **Embeddings and indexing.** Each chunk becomes a vector stored in FAISS.
4. **Retrieval.** FAISS returns the 8 chunks closest to the question. This step is fast.
5. **Re-ranking.** The cross-encoder reads the question and each candidate together, scores them, and keeps the best 3. This is slower but more precise.
6. **Generation.** The LLM answers from those 3 chunks only. If they do not contain the answer, it replies `Not mentioned in the document.`
7. **Follow-ups.** For later questions, the last 4 turns are used to rewrite the question into a standalone one before retrieval. For example, "What about scholarships?" becomes a complete question. History is used to understand the question, not as a source of facts.

## Evaluation

Measured in the RAG notebook, before the Streamlit app was built, on 12 questions (8 answerable, 4 not in the document).

| Retrieval metric | FAISS only | With re-ranker |
|---|---|---|
| Hit@3 | 1.000 | 1.000 |
| MRR@3 | 0.792 | 1.000 |

Final answer accuracy and faithfulness were both 100% (12/12). Both methods found the evidence, and re-ranking moved it to first place in every answerable case.

**Limitations.** The test set is small and covers one document. The prompts were refined on the same questions, the judge was the same LLM as the generator, and accuracy used keyword matching, so the scores may be optimistic. Follow-up rewriting is not part of this evaluation.

## Project structure

```
app.py             App entry point and navigation
rag_core.py        Chunking, retrieval, re-ranking, rewriting, generation
db.py              SQLite storage (conversations, messages, performance logs)
user_page.py       Chat page
admin_page.py      Admin dashboard
requirements.txt   Dependencies
data/              The university PDF
```

`chat.db` is created automatically. Deleting a chat removes its messages and feedback but keeps the performance logs.

## Run locally

Requirements: Python 3.10+ and your own [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/mostafa373rr2/Tips_Hindawi_RAG_App.git
cd Tips_Hindawi_RAG_App
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\activate`
- Mac/Linux: `source .venv/bin/activate`

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set your key:

- Windows PowerShell: `$env:GROQ_API_KEY="your_key"`
- Mac/Linux: `export GROQ_API_KEY="your_key"`

Start the app:

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`. The first run downloads the models.

## Run on Kaggle

Create a new notebook, turn **Internet** on in the settings, and add your own `GROQ_API_KEY` under **Add-ons > Secrets**.

Cell 1:

```python
%cd /kaggle/working
!git clone https://github.com/mostafa373rr2/Tips_Hindawi_RAG_App.git
%cd Tips_Hindawi_RAG_App
!pip install -q -U -r requirements.txt
```

Cell 2:

```python
import os, re, subprocess, time
from kaggle_secrets import UserSecretsClient

os.environ["GROQ_API_KEY"] = UserSecretsClient().get_secret("GROQ_API_KEY")

!wget -q -O /kaggle/working/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x /kaggle/working/cloudflared

subprocess.run("pkill -f 'streamlit run'; pkill cloudflared", shell=True)
subprocess.Popen("streamlit run app.py --server.port 8501 --server.headless true > streamlit.log 2>&1", shell=True)
subprocess.Popen("/kaggle/working/cloudflared tunnel --url http://localhost:8501 > tunnel.log 2>&1", shell=True)

for _ in range(30):
    time.sleep(2)
    url = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", open("tunnel.log").read())
    if url:
        print("Open:", url.group())
        break
else:
    print(open("tunnel.log").read())
```

Open the printed link. It works only while the notebook session is running. Download the database first if you want to keep the chats.

> **Note:** the Kaggle link is public and the admin dashboard has no login, so share it carefully.
