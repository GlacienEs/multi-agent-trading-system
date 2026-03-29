import sqlite3
import hashlib
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "trading_saas.db")


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS credits (
                user_id INTEGER PRIMARY KEY,
                balance INTEGER DEFAULT 3,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                ticker TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                signal TEXT NOT NULL,
                final_decision TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        conn.commit()


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def register(email: str, password: str) -> dict:
    try:
        with _get_conn() as conn:
            cursor = conn.execute(
                "INSERT INTO users (email, password_hash) VALUES (?, ?)",
                (email.lower().strip(), _hash_password(password))
            )
            user_id = cursor.lastrowid
            conn.execute("INSERT INTO credits (user_id, balance) VALUES (?, 3)", (user_id,))
            conn.commit()
        return {"success": True, "user_id": user_id, "email": email}
    except sqlite3.IntegrityError:
        return {"success": False, "error": "Email already registered."}


def login(email: str, password: str) -> dict:
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, email FROM users WHERE email = ? AND password_hash = ?",
            (email.lower().strip(), _hash_password(password))
        ).fetchone()
    if row:
        return {"success": True, "user_id": row["id"], "email": row["email"]}
    return {"success": False, "error": "Invalid email or password."}


def get_balance(user_id: int) -> int:
    with _get_conn() as conn:
        row = conn.execute("SELECT balance FROM credits WHERE user_id = ?", (user_id,)).fetchone()
    return row["balance"] if row else 0


def deduct_credit(user_id: int) -> bool:
    with _get_conn() as conn:
        row = conn.execute("SELECT balance FROM credits WHERE user_id = ?", (user_id,)).fetchone()
        if not row or row["balance"] <= 0:
            return False
        conn.execute("UPDATE credits SET balance = balance - 1 WHERE user_id = ?", (user_id,))
        conn.commit()
    return True


def add_credits(user_id: int, amount: int) -> None:
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO credits (user_id, balance) VALUES (?, ?) ON CONFLICT(user_id) DO UPDATE SET balance = balance + ?",
            (user_id, amount, amount)
        )
        conn.commit()


def save_analysis(user_id: int, ticker: str, trade_date: str, signal: str, final_decision: str) -> int:
    with _get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO analyses (user_id, ticker, trade_date, signal, final_decision) VALUES (?, ?, ?, ?, ?)",
            (user_id, ticker, trade_date, signal, final_decision)
        )
        conn.commit()
        return cursor.lastrowid


def get_user_analyses(user_id: int) -> list:
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT ticker, trade_date, signal, created_at FROM analyses WHERE user_id = ? ORDER BY created_at DESC LIMIT 20",
            (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


init_db()
