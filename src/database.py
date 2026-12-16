"""SQLite persistence and analytics queries."""
import json, os, sqlite3
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT / "data" / "tickets.db")))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, description TEXT NOT NULL,
            category TEXT NOT NULL, category_confidence REAL NOT NULL, priority TEXT NOT NULL,
            priority_confidence REAL NOT NULL, action TEXT NOT NULL, response TEXT, provider TEXT,
            sop_citations TEXT NOT NULL, max_sop_similarity REAL, latency_ms REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')))""")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tickets_created_at ON tickets(created_at)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tickets_action ON tickets(action)")

def insert_ticket(data: dict[str, Any]) -> int:
    with connect() as conn:
        cur = conn.execute("""INSERT INTO tickets
        (title,description,category,category_confidence,priority,priority_confidence,action,response,
         provider,sop_citations,max_sop_similarity,latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (data["title"],data["description"],data["category"],data["category_confidence"],
         data["priority"],data["priority_confidence"],data["action"],data.get("response"),
         data.get("provider"),json.dumps(data.get("sop_citations",[])),
         data.get("max_sop_similarity"),data["latency_ms"]))
        return int(cur.lastrowid)

def list_tickets(limit=50):
    with connect() as conn:
        rows=conn.execute("SELECT * FROM tickets ORDER BY id DESC LIMIT ?",(limit,)).fetchall()
    out=[]
    for row in rows:
        item=dict(row); item["sop_citations"]=json.loads(item["sop_citations"] or "[]"); out.append(item)
    return out

def analytics():
    with connect() as conn:
        total=conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        escalated=conn.execute("SELECT COUNT(*) FROM tickets WHERE action='ESCALATE_TO_HUMAN'").fetchone()[0]
        avg=conn.execute("SELECT COALESCE(AVG(latency_ms),0) FROM tickets").fetchone()[0]
        categories=[dict(r) for r in conn.execute("SELECT category AS label,COUNT(*) AS value FROM tickets GROUP BY category ORDER BY value DESC")]
        priorities=[dict(r) for r in conn.execute("SELECT priority AS label,COUNT(*) AS value FROM tickets GROUP BY priority ORDER BY value DESC")]
        recent=[dict(r) for r in conn.execute("SELECT id,title,category,priority,action,latency_ms,created_at FROM tickets ORDER BY id DESC LIMIT 8")]
    return {"total_tickets":total,"escalated_tickets":escalated,"auto_drafted_tickets":total-escalated,
            "escalation_rate":round(escalated/total*100,1) if total else 0,
            "avg_latency_ms":round(float(avg),1),"categories":categories,"priorities":priorities,"recent":recent}
