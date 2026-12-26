import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = os.environ.get("DB_PATH", "chat.db")
DEFAULT_TITLE = "New chat"


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:          # commit or rollback
            yield conn
    finally:
        conn.close()


def now():
    return datetime.now().isoformat(timespec="seconds")


def init_db():
    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL
                REFERENCES conversations(id) ON DELETE CASCADE,
            question TEXT NOT NULL,
            standalone_question TEXT,
            answer TEXT NOT NULL,
            sources TEXT NOT NULL,
            feedback INTEGER,               -- 1 helpful, 0 not helpful
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS performance_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,           -- ok / error
            error TEXT,
            rewrite_s REAL,
            retrieval_s REAL,
            rerank_s REAL,
            generation_s REAL,
            first_token_s REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            faiss_order TEXT,
            rerank_order TEXT,
            scores TEXT,
            not_mentioned INTEGER
        );
        """)


# ---------- conversations ----------
def create_conversation(title=DEFAULT_TITLE):
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title, now(), now()),
        )
        return cur.lastrowid


def list_conversations():
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def rename_conversation(conversation_id, title):
    title = title.strip()
    if title:
        with connect() as conn:
            conn.execute("UPDATE conversations SET title = ? WHERE id = ?",
                         (title, conversation_id))


def delete_conversation(conversation_id):
    with connect() as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


# ---------- messages ----------
def get_messages(conversation_id):
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return [{**dict(r), "sources": json.loads(r["sources"])} for r in rows]


def get_history(conversation_id):
    return [(m["question"], m["answer"]) for m in get_messages(conversation_id)]


def _insert_log(conn, message_id, status, result, error=None):
    scores = [
        {k: s[k] for k in ("chunk_id", "faiss_distance", "rerank_score")}
        for s in result.get("sources", [])
    ]
    answer = result.get("answer", "")
    not_mentioned = answer.lower().lstrip(" *'\"").startswith("not mentioned")
    values = {
        "message_id": message_id,
        "created_at": now(),
        "status": status,
        "error": error,
        **{k: result.get(k) for k in (
            "rewrite_s", "retrieval_s", "rerank_s", "generation_s",
            "first_token_s", "input_tokens", "output_tokens")},
        "faiss_order": json.dumps(result.get("faiss_order", [])),
        "rerank_order": json.dumps(result.get("rerank_order", [])),
        "scores": json.dumps(scores),
        "not_mentioned": int(not_mentioned),
    }
    columns = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    conn.execute(f"INSERT INTO performance_logs ({columns}) VALUES ({marks})",
                 list(values.values()))


def save_turn(conversation_id, result):
    """Save the question, answer and metrics together. Returns the message id."""
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO messages (conversation_id, question, standalone_question,
                                     answer, sources, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (conversation_id, result["question"], result["standalone_question"],
             result["answer"], json.dumps(result["sources"]), now()),
        )
        message_id = cur.lastrowid
        conn.execute(
            """UPDATE conversations SET updated_at = ?,
                   title = CASE WHEN title = ? THEN ? ELSE title END
               WHERE id = ?""",
            (now(), DEFAULT_TITLE, result["question"][:40], conversation_id),
        )
        _insert_log(conn, message_id, "ok", result)
    return message_id


def log_error(error, result=None):
    with connect() as conn:
        _insert_log(conn, None, "error", result or {}, str(error))


def set_feedback(message_id, value):
    with connect() as conn:
        conn.execute("UPDATE messages SET feedback = ? WHERE id = ?", (value, message_id))


def export_markdown(conversation_id):
    return "\n".join(
        f"## Q: {m['question']}\n\n{m['answer']}\n"
        for m in get_messages(conversation_id)
    )


# ---------- admin ----------
def all_messages():
    with connect() as conn:
        rows = conn.execute(
            """SELECT m.*, c.title FROM messages m
               JOIN conversations c ON c.id = m.conversation_id
               ORDER BY m.id DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def all_logs():
    with connect() as conn:
        rows = conn.execute("SELECT * FROM performance_logs ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


# ---------- feedback comments ----------
def add_comment_column():
    with connect() as conn:
        columns = [r["name"] for r in conn.execute("PRAGMA table_info(messages)")]
        if "comment" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN comment TEXT")


def set_comment(message_id, comment):
    with connect() as conn:
        conn.execute("UPDATE messages SET comment = ? WHERE id = ?",
                     ((comment or "").strip() or None, message_id))
