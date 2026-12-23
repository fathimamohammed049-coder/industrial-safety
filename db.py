import sqlite3
from datetime import datetime

DB_FILE = "events.db"


def init_db():
    """Create the events table if it doesn't exist yet."""
    con = sqlite3.connect(DB_FILE)
    con.execute(
        """CREATE TABLE IF NOT EXISTS events (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               time TEXT,
               level TEXT,
               reason TEXT
           )"""
    )
    con.commit()
    con.close()


def log_event(level, reason):
    """Save one incident."""
    con = sqlite3.connect(DB_FILE)
    con.execute(
        "INSERT INTO events (time, level, reason) VALUES (?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), level, reason),
    )
    con.commit()
    con.close()


def get_events(limit=20):
    """Return the latest incidents, newest first."""
    con = sqlite3.connect(DB_FILE)
    rows = con.execute(
        "SELECT time, level, reason FROM events ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    con.close()
    return rows