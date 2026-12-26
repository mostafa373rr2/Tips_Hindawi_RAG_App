import streamlit as st
import db
import re


SUGGESTED_QUESTIONS = [
    "When was the university founded?",
    "What is the annual undergraduate tuition?",
    "What scholarships are offered?",
    "How large is the main campus?",
]

db.add_comment_column()


def esc(text):
    text = text.replace("$", "\\$")   # stop Streamlit reading prices as LaTeX
    return re.sub(r"(?m)^(\s*\d+)([.)])", r"\1\\\2", text)   # "1963." is not a list
FEEDBACK = {"👍 Helpful": 1, "👎 Not Helpful": 0}

def open_chat(conversation_id):
    st.session_state.current_id = conversation_id


def ask_suggested(question):
    st.session_state.pending = question


def save_feedback(message_id):
    value = FEEDBACK.get(st.session_state[f"fb_{message_id}"])
    db.set_feedback(message_id, value)
    if value is None:                 # rating removed
        db.set_comment(message_id, None)


@st.dialog("Delete chat?")
def confirm_delete(chat):
    st.write(esc(chat["title"]))
    if st.button("Delete", type="primary"):
        db.delete_conversation(chat["id"])
        if st.session_state.current_id == chat["id"]:
            st.session_state.current_id = None
        st.rerun()


def show_sources(sources):
    with st.expander("Sources"):
        for s in sources:
            pages = ", ".join(map(str, s["pages"]))
            st.markdown(f"**Chunk {s['chunk_id']} · Page {pages}**")
            st.caption(esc(s["text"]))


def show_feedback(m):
    saved = next((k for k, v in FEEDBACK.items() if v == m["feedback"]), None)
    st.segmented_control(
        "Feedback", list(FEEDBACK), default=saved, key=f"fb_{m['id']}",
        on_change=save_feedback, args=(m["id"],), label_visibility="collapsed",
    )
    if m["feedback"] is None:
        return
    with st.form(key=f"form_{m['id']}", border=False):
        comment = st.text_area(
            "Comment", value=m["comment"] or "", key=f"comment_{m['id']}",
            placeholder="Add a comment (optional)", label_visibility="collapsed",
        )
        if st.form_submit_button("Save comment"):
            db.set_comment(m["id"], comment)
            st.toast("Comment saved")


st.session_state.setdefault("current_id", None)
conversations = db.list_conversations()
current = next((c for c in conversations
                if c["id"] == st.session_state.current_id), None)

with st.sidebar:
    st.button("➕ New Chat", on_click=open_chat, args=(None,), width="stretch")
    st.subheader("Chat History")
    for c in conversations:
        name, export, trash = st.columns([5, 1.3, 1.3], gap="small")
        name.button(
            esc(c["title"]), key=f"chat_{c['id']}", width="stretch",
            type="primary" if current and c["id"] == current["id"] else "secondary",
            on_click=open_chat, args=(c["id"],),
        )
        export.download_button(
            "", db.export_markdown(c["id"]), icon=":material/download:",
            file_name=f"chat_{c['id']}.md", mime="text/markdown",
            key=f"export_{c['id']}", help="Export", on_click="ignore",
        )
        if trash.button("", icon=":material/delete:", key=f"delete_{c['id']}",
                        help="Delete"):
            confirm_delete(c)

st.title("🎓 Tips Hindawi University Assistant")

messages = db.get_messages(current["id"]) if current else []

for m in messages:
    with st.chat_message("user"):
        st.markdown(esc(m["question"]))
    with st.chat_message("assistant"):
        st.markdown(esc(m["answer"]))
        show_sources(m["sources"])
        show_feedback(m)

typed = st.chat_input("Ask about the university...")
question = typed or st.session_state.pop("pending", None)

if not question:
    st.markdown("**Suggested questions**")
    for i, text in enumerate(SUGGESTED_QUESTIONS):
        st.button(esc(text), key=f"suggest_{i}", on_click=ask_suggested, args=(text,))
else:
    rag = st.session_state.rag
    with st.chat_message("user"):
        st.markdown(esc(question))

    result = None
    try:
        with st.chat_message("assistant"):
            with st.spinner("Searching the document..."):
                history = [(m["question"], m["answer"]) for m in messages]
                result = rag.prepare(question, history)
            box, answer = st.empty(), ""
            for piece in rag.stream(result):
                answer += piece
                box.markdown(esc(answer))

        conversation_id = current["id"] if current else db.create_conversation()
        db.save_turn(conversation_id, result)
        st.session_state.current_id = conversation_id
    except Exception as error:
        db.log_error(error, result)
        st.error(f"Something went wrong: {error}")
    else:
        st.rerun()
