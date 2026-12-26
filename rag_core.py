import os
import re
import time

from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.vectorstores import FAISS
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

CHUNK_SIZE = 80      # words
OVERLAP = 20         # words
FETCH_K = 8          # candidates from FAISS
TOP_N = 3            # kept after re-ranking
HISTORY_TURNS = 4    # previous turns used to understand follow-ups
LLM_MODEL = "openai/gpt-oss-120b"

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about Tips Hindawi University using ONLY the context.\n"
     "If the context does not state the answer, reply 'Not mentioned in the document.' "
     "Add a fact only if it directly relates to what was asked; otherwise add nothing.\n"
     "Do not guess or use outside knowledge. Be concise."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the last question as a standalone question, using the chat history "
     "only to resolve references such as 'it', 'they' or 'what about'. "
     "If it is already standalone, return it unchanged. "
     "Do not answer it. Return only the question."),
    ("human", "Chat history:\n{history}\n\nLast question: {question}"),
])


def load_chunks(pdf_path):
    """Word-based chunks over the whole document, remembering each word's page."""
    words, word_pages = [], []
    pages = PDFPlumberLoader(pdf_path).load()

    for page_number, page in enumerate(pages, 1):
        text = page.page_content.replace("•", " ")
        text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s+", " ", text).replace("End of document", "")
        page_words = text.split()
        words.extend(page_words)
        word_pages.extend([page_number] * len(page_words))

    chunks = []
    step = CHUNK_SIZE - OVERLAP
    for start in range(0, len(words), step):
        end = start + CHUNK_SIZE
        chunks.append(Document(
            page_content=" ".join(words[start:end]),
            metadata={
                "chunk_id": len(chunks),
                "start_word": start,
                "pages": sorted(set(word_pages[start:end])),
            },
        ))
        if end >= len(words):
            break

    return chunks, len(words)


def format_docs(docs):
    return "\n\n".join(f"[Chunk {d.metadata['chunk_id']}] {d.page_content}" for d in docs)


def token_usage(message):
    usage = getattr(message, "usage_metadata", None) or {}
    return usage.get("input_tokens", 0), usage.get("output_tokens", 0)


class RAG:
    def __init__(self, pdf_path=None):
        self.chunks, self.word_count = load_chunks(
            pdf_path or os.environ.get("PDF_PATH", "data/Tips Hindawi University Info.pdf")
        )
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = FAISS.from_documents(self.chunks, embeddings)
        self.cross_encoder = HuggingFaceCrossEncoder(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.llm = ChatGroq(model=LLM_MODEL, temperature=0, max_retries=3)

    def rewrite(self, question, history):
        """history: list of (question, answer), oldest first."""
        if not history:
            return question, 0.0, (0, 0)

        text = "\n".join(f"User: {q}\nAssistant: {a}" for q, a in history[-HISTORY_TURNS:])
        start = time.perf_counter()
        reply = (REWRITE_PROMPT | self.llm).invoke({"history": text, "question": question})
        seconds = time.perf_counter() - start
        return reply.content.strip() or question, seconds, token_usage(reply)

    def prepare(self, question, history=None):
        """Rewrite, retrieve and re-rank. Generation happens in stream()."""
        standalone, rewrite_s, (rw_in, rw_out) = self.rewrite(question, history or [])

        start = time.perf_counter()
        candidates = self.vectorstore.similarity_search_with_score(standalone, k=FETCH_K)
        retrieval_s = time.perf_counter() - start

        start = time.perf_counter()
        scores = self.cross_encoder.score(
            [(standalone, d.page_content) for d, _ in candidates]
        )
        rerank_s = time.perf_counter() - start

        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:TOP_N]
        docs = [doc for (doc, _), _ in ranked]

        return {
            "question": question,
            "standalone_question": standalone,
            "docs": docs,
            "sources": [
                {
                    "chunk_id": doc.metadata["chunk_id"],
                    "pages": doc.metadata["pages"],
                    "text": doc.page_content,
                    "faiss_distance": float(distance),
                    "rerank_score": float(score),
                }
                for (doc, distance), score in ranked
            ],
            "faiss_order": [d.metadata["chunk_id"] for d, _ in candidates],
            "rerank_order": [d.metadata["chunk_id"] for d in docs],
            "rewrite_s": rewrite_s,
            "retrieval_s": retrieval_s,
            "rerank_s": rerank_s,
            "input_tokens": rw_in,
            "output_tokens": rw_out,
        }

    def stream(self, result):
        """Yield the answer piece by piece and add the generation metrics to result."""
        messages = ANSWER_PROMPT.format_messages(
            context=format_docs(result["docs"]),
            question=result["standalone_question"],
        )
        start = time.perf_counter()
        full, first_token_s = None, None

        for chunk in self.llm.stream(messages):
            full = chunk if full is None else full + chunk
            if chunk.content:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - start
                yield chunk.content

        result["generation_s"] = time.perf_counter() - start
        result["first_token_s"] = first_token_s
        result["answer"] = full.content if full else ""
        tokens_in, tokens_out = token_usage(full)
        result["input_tokens"] += tokens_in
        result["output_tokens"] += tokens_out
