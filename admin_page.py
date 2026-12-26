import json
import os
import time

import pandas as pd
import streamlit as st

import db

# (question, evidence phrase in the PDF)
EVAL_SET = [
    ("Where is Tips Hindawi University located?", "heart of the Middle East"),
    ("When was the university founded?", "Founded in 1963"),
    ("How large is the main campus?", "300 acres"),
    ("What is the minimum GPA for graduate admission?", "3.0/4.0"),
    ("What is the annual undergraduate tuition?", "$5,000 - $8,000"),
    ("Who is the President of the university?", "Dr. Nabil Al-Khatib"),
    ("What is the annual research budget?", "$12 million"),
    ("What scholarships are offered?", "Merit Scholarships"),
]


def esc(text):
    return (text or "").replace("$", "\\$").replace(". ", ". ")


def fmt(value, unit="", digits=2):
    return "-" if pd.isna(value) else f"{value:,.{digits}f}{unit}"


def evaluate(rag):
    """Hit@3 and MRR@3 before and after re-ranking (no LLM calls)."""
    rows = []
    for question, evidence in EVAL_SET:
        result = rag.prepare(question)
        orders = {"FAISS": result["faiss_order"][:3], "Re-ranked": result["rerank_order"]}
        row = {"question": question}
        for name, order in orders.items():
            rank = next((i for i, cid in enumerate(order, 1)
                         if evidence in rag.chunks[cid].page_content), 0)
            row[f"{name} rank"] = rank
        rows.append(row)
    return pd.DataFrame(rows)


db.add_comment_column()
rag = st.session_state.rag
messages = db.all_messages()
logs = pd.DataFrame(db.all_logs())

st.title("📊 Admin Dashboard")

if os.path.exists(db.DB_PATH):
    with open(db.DB_PATH, "rb") as f:
        st.sidebar.download_button("⬇️ Download database", f.read(),
                                   file_name="chat.db", on_click="ignore")

ok = pd.DataFrame()
if not logs.empty:
    numbers = ["rewrite_s", "retrieval_s", "rerank_s", "generation_s",
               "first_token_s", "input_tokens", "output_tokens"]
    logs[numbers] = logs[numbers].apply(pd.to_numeric, errors="coerce")
    ok = logs[logs.status == "ok"].sort_values("id").copy()
    ok["scores"] = ok.scores.apply(json.loads)
    ok["faiss_order"] = ok.faiss_order.apply(json.loads)
    ok["rerank_order"] = ok.rerank_order.apply(json.loads)

overview, retrieval, latency, api, review = st.tabs(
    ["Overview", "Retrieval & Re-ranking", "Latency & Tokens",
     "API & Errors", "Response Review"])

with overview:
    helpful = sum(m["feedback"] == 1 for m in messages)
    not_helpful = sum(m["feedback"] == 0 for m in messages)
    rated = helpful + not_helpful

    a, b, c, d = st.columns(4)
    a.metric("Total questions", len(logs))
    b.metric("Helpful", helpful)
    c.metric("Not helpful", not_helpful)
    d.metric("Helpful rate", f"{helpful / rated:.0%}" if rated else "-")

    if not ok.empty:
        st.metric("Answered 'Not mentioned'", f"{ok.not_mentioned.mean():.0%}")

    st.bar_chart(pd.DataFrame(
        {"Answers": [helpful, not_helpful, len(messages) - rated]},
        index=["Helpful", "Not helpful", "Unrated"]))

with retrieval:
    if ok.empty:
        st.info("No data yet.")
    else:
        ok["best_distance"] = ok.scores.apply(
            lambda s: min((x["faiss_distance"] for x in s), default=None))
        ok["best_rerank"] = ok.scores.apply(
            lambda s: max((x["rerank_score"] for x in s), default=None))
        changed = ok.apply(
            lambda r: r.faiss_order[:1] != r.rerank_order[:1], axis=1)

        a, b, c = st.columns(3)
        a.metric("Avg retrieval", fmt(ok.retrieval_s.mean() * 1000, " ms", 0))
        b.metric("Avg re-ranking", fmt(ok.rerank_s.mean() * 1000, " ms", 0))
        c.metric("Top chunk changed by re-ranker", f"{changed.mean():.0%}")

        st.caption("Best re-ranker score per question (higher is better)")
        st.line_chart(ok.set_index("id")["best_rerank"])
        st.dataframe(
            ok[["id", "created_at", "faiss_order", "rerank_order",
                "best_distance", "best_rerank"]].sort_values("id", ascending=False),
            width="stretch", hide_index=True)

    st.subheader("Offline evaluation")
    if st.button("Run 8-question retrieval test"):
        results = evaluate(rag)
        for name in ("FAISS", "Re-ranked"):
            ranks = results[f"{name} rank"]
            a, b = st.columns(2)
            a.metric(f"{name} Hit@3", f"{(ranks > 0).mean():.3f}")
            b.metric(f"{name} MRR@3",
                     f"{ranks.apply(lambda r: 1 / r if r else 0).mean():.3f}")
        st.dataframe(results, width="stretch", hide_index=True)

with latency:
    if ok.empty:
        st.info("No data yet.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Avg generation", fmt(ok.generation_s.mean(), " s"))
        b.metric("P95 generation", fmt(ok.generation_s.quantile(0.95), " s"))
        c.metric("Avg first token", fmt(ok.first_token_s.mean(), " s"))
        d.metric("Avg follow-up rewrite",
                 fmt(ok.rewrite_s[ok.rewrite_s > 0].mean(), " s"))
        st.line_chart(ok.set_index("id")[
            ["rewrite_s", "retrieval_s", "rerank_s", "generation_s"]])

        a, b, c = st.columns(3)
        a.metric("Input tokens", fmt(ok.input_tokens.sum(), digits=0))
        b.metric("Output tokens", fmt(ok.output_tokens.sum(), digits=0))
        c.metric("Avg tokens / question",
                 fmt((ok.input_tokens + ok.output_tokens).mean(), digits=0))
        st.bar_chart(ok.set_index("id")[["input_tokens", "output_tokens"]])

with api:
    if logs.empty:
        st.info("No requests yet.")
    else:
        last = logs.iloc[0]          # newest first
        a, b, c = st.columns(3)
        a.metric("Last request", "✅ OK" if last.status == "ok" else "❌ Failed")
        b.metric("Success rate", f"{(logs.status == 'ok').mean():.0%}")
        c.metric("Errors", int((logs.status == "error").sum()))

    if st.button("Test API now"):
        try:
            start = time.perf_counter()
            rag.llm.invoke("Reply with OK")
            st.success(f"API is working ({time.perf_counter() - start:.2f} s)")
        except Exception as error:
            st.error(f"API call failed: {error}")

    st.subheader("Error logs")
    errors = logs[logs.status == "error"] if not logs.empty else logs
    if errors.empty:
        st.write("No errors logged.")
    else:
        st.dataframe(errors[["created_at", "error"]], width="stretch", hide_index=True)

with review:
    choice = st.selectbox("Filter", ["All", "Helpful", "Not helpful", "Unrated"])
    search = st.text_input("Search questions")
    wanted = {"Helpful": 1, "Not helpful": 0, "Unrated": None}
    shown = [m for m in messages
             if (choice == "All" or m["feedback"] == wanted[choice])
             and search.lower() in m["question"].lower()]
    st.caption(f"{len(shown)} responses")

    icons = {1: "👍", 0: "👎", None: "➖"}
    for m in shown:
        with st.expander(f"{icons[m['feedback']]} {esc(m['question'])}"):
            st.caption(f"{m['title']} · {m['created_at']}")
            if m["standalone_question"] != m["question"]:
                st.markdown(f"**Rewritten as:** {esc(m['standalone_question'])}")
            st.markdown("**Answer**")
            st.text(m["answer"])
            if m["comment"]:
                st.info(esc(m["comment"]))
            for s in json.loads(m["sources"]):
                pages = ", ".join(map(str, s["pages"]))
                st.caption(f"Chunk {s['chunk_id']} · Page {pages} · "
                           f"score {s['rerank_score']:.2f}")
