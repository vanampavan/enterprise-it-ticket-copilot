import json, os, sqlite3
from pathlib import Path
DB_PATH = Path(os.getenv("DATABASE_PATH", "data/tickets.db"))
def connect():
    DB_PATH.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB_PATH); conn.row_factory=sqlite3.Row; return conn
def init_db():
    with connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, title TEXT NOT NULL, description TEXT NOT NULL, category TEXT, category_confidence REAL, priority TEXT, priority_confidence REAL, action TEXT, latency_ms REAL, similarity REAL, citations_json TEXT, reply TEXT)""")
def save_ticket(title, description, result):
    with connect() as conn:
        conn.execute("""INSERT INTO tickets(title,description,category,category_confidence,priority,priority_confidence,action,latency_ms,similarity,citations_json,reply) VALUES(?,?,?,?,?,?,?,?,?,?,?)""", (title,description,result.get("category"),result.get("category_confidence"),result.get("priority"),result.get("priority_confidence"),result.get("action"),result.get("latency_ms"),result.get("similarity"),json.dumps(result.get("sop_chunks",[])),result.get("reply")))
def get_analytics():
    with connect() as conn:
        total=conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        actions=[dict(r) for r in conn.execute("SELECT action,COUNT(*) AS count FROM tickets GROUP BY action")]
        categories=[dict(r) for r in conn.execute("SELECT category,COUNT(*) AS count FROM tickets GROUP BY category")]
        priorities=[dict(r) for r in conn.execute("SELECT priority,COUNT(*) AS count FROM tickets GROUP BY priority")]
        recent=[dict(r) for r in conn.execute("SELECT id,created_at,title,category,priority,action,latency_ms FROM tickets ORDER BY id DESC LIMIT 10")]
    return {"total_tickets":total,"actions":actions,"categories":categories,"priorities":priorities,"recent":recent}
