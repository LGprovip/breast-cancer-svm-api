"""SQLite database for Breast Cancer SVM FastAPI."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "database.db"


def get_connection(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


@contextmanager
def db_connection(db_path: Path = DATABASE_PATH):
    connection = get_connection(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        row["name"]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }


def init_database(db_path: Path = DATABASE_PATH) -> None:
    """Create tables, indexes, and apply safe column migrations."""
    with db_connection(db_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")

        # USERS
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        user_columns = _columns(connection, "users")
        if "role" not in user_columns:
            connection.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
            """)
        if "is_active" not in user_columns:
            connection.execute("""
                ALTER TABLE users
                ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1
            """)

        # PREDICTIONS
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                input_data TEXT NOT NULL,
                predicted_class INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                probability_malignant REAL NOT NULL,
                probability_benign REAL NOT NULL,
                model_version TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_user_date
            ON predictions(user_id, created_at DESC)
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_class
            ON predictions(predicted_class)
        """)

        # MODEL LOGS
        connection.execute("""
            CREATE TABLE IF NOT EXISTS model_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                accuracy REAL,
                precision_score REAL,
                recall_score REAL,
                f1_score REAL,
                roc_auc REAL,
                notes TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(model_name, model_version)
            )
        """)


# =====================================================
# USER FUNCTIONS
# =====================================================

def create_user(
    username: str,
    email: str,
    password_hash: str,
    role: str = "user",
) -> Optional[int]:
    if role not in {"admin", "user"}:
        raise ValueError("role must be 'admin' or 'user'")

    clean_username = username.strip()
    clean_email = email.strip().lower()

    try:
        with db_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (username, email, password_hash, role)
                VALUES (?, ?, ?, ?)
                """,
                (clean_username, clean_email, password_hash, role),
            )
            return cursor.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_user_auth_by_username(username: str) -> Optional[dict[str, Any]]:
    """Dùng nội bộ cho xác thực đăng nhập."""
    with db_connection() as connection:
        row = connection.execute(
            """
            SELECT id, username, email, password_hash, role, is_active, created_at
            FROM users
            WHERE username = ?
            """,
            (username.strip(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_username(username: str) -> Optional[dict[str, Any]]:
    with db_connection() as connection:
        row = connection.execute(
            """
            SELECT id, username, email, role, is_active, created_at
            FROM users
            WHERE username = ?
            """,
            (username.strip(),),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict[str, Any]]:
    with db_connection() as connection:
        row = connection.execute(
            """
            SELECT id, username, email, role, is_active, created_at
            FROM users
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


# =====================================================
# PREDICTION FUNCTIONS
# =====================================================

def save_prediction(
    user_id: int,
    input_data: dict[str, Any],
    predicted_class: int,
    predicted_label: str,
    probability_malignant: float,
    probability_benign: float,
    model_version: str,
) -> int:
    with db_connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO predictions (
                user_id,
                input_data,
                predicted_class,
                predicted_label,
                probability_malignant,
                probability_benign,
                model_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                json.dumps(input_data, ensure_ascii=False),
                int(predicted_class),
                predicted_label,
                float(probability_malignant),
                float(probability_benign),
                str(model_version),
            ),
        )
        return int(cursor.lastrowid)


def get_prediction(user_id: int, prediction_id: int) -> Optional[dict[str, Any]]:
    with db_connection() as connection:
        row = connection.execute(
            """
            SELECT
                id,
                user_id,
                input_data,
                predicted_class,
                predicted_label,
                probability_malignant,
                probability_benign,
                model_version,
                created_at
            FROM predictions
            WHERE id = ? AND user_id = ?
            """,
            (prediction_id, user_id),
        ).fetchone()

    if row is None:
        return None

    result = dict(row)
    try:
        result["input_data"] = json.loads(result["input_data"])
    except (TypeError, json.JSONDecodeError):
        result["input_data"] = {}
    return result


def list_predictions(
    user_id: int,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    with db_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                user_id,
                predicted_class,
                predicted_label,
                probability_malignant,
                probability_benign,
                model_version,
                created_at
            FROM predictions
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            (user_id, limit, offset),
        ).fetchall()

        total = connection.execute(
            """
            SELECT COUNT(*)
            FROM predictions
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()[0]

    return {
        "items": [dict(row) for row in rows],
        "total": int(total),
        "limit": limit,
        "offset": offset,
    }


def delete_prediction(user_id: int, prediction_id: int) -> bool:
    with db_connection() as connection:
        cursor = connection.execute(
            """
            DELETE FROM predictions
            WHERE id = ? AND user_id = ?
            """,
            (prediction_id, user_id),
        )
        return cursor.rowcount > 0


# =====================================================
# STATISTICS FUNCTIONS
# =====================================================

def get_prediction_stats(user_id: Optional[int] = None) -> dict[str, Any]:
    where_clause = "WHERE user_id = ?" if user_id is not None else ""
    params: tuple[Any, ...] = (user_id,) if user_id is not None else ()

    with db_connection() as connection:
        row = connection.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN predicted_class = 0 THEN 1 ELSE 0 END), 0) AS malignant,
                COALESCE(SUM(CASE WHEN predicted_class = 1 THEN 1 ELSE 0 END), 0) AS benign,
                COALESCE(AVG(probability_malignant), 0.0) AS avg_probability_malignant
            FROM predictions
            {where_clause}
            """,
            params,
        ).fetchone()

        recent = connection.execute(
            f"""
            SELECT
                DATE(created_at) AS day,
                COUNT(*) AS count
            FROM predictions
            {where_clause}
            GROUP BY DATE(created_at)
            ORDER BY day DESC
            LIMIT 30
            """,
            params,
        ).fetchall()

    data = dict(row) if row else {
        "total": 0,
        "malignant": 0,
        "benign": 0,
        "avg_probability_malignant": 0.0,
    }
    data["total"] = int(data["total"] or 0)
    data["malignant"] = int(data["malignant"] or 0)
    data["benign"] = int(data["benign"] or 0)
    data["avg_probability_malignant"] = float(data["avg_probability_malignant"] or 0.0)
    data["daily"] = [dict(item) for item in reversed(recent)]
    return data


# =====================================================
# ADMIN: USER MANAGEMENT
# =====================================================

def list_users(limit: int = 100, offset: int = 0) -> dict[str, Any]:
    with db_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                u.id,
                u.username,
                u.email,
                u.role,
                u.is_active,
                u.created_at,
                COUNT(p.id) AS prediction_count
            FROM users u
            LEFT JOIN predictions p ON p.user_id = u.id
            GROUP BY u.id
            ORDER BY u.created_at DESC, u.id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()

        total = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    return {
        "items": [dict(row) for row in rows],
        "total": int(total),
        "limit": limit,
        "offset": offset,
    }


def update_user(
    user_id: int,
    *,
    role: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> bool:
    if role is not None and role not in {"admin", "user"}:
        raise ValueError("role must be 'admin' or 'user'")

    fields: list[str] = []
    values: list[Any] = []

    if role is not None:
        fields.append("role = ?")
        values.append(role)

    if is_active is not None:
        fields.append("is_active = ?")
        values.append(1 if is_active else 0)

    if not fields:
        return False

    values.append(user_id)

    with db_connection() as connection:
        cursor = connection.execute(
            f"UPDATE users SET {', '.join(fields)} WHERE id = ?",
            values,
        )
        return cursor.rowcount > 0


def delete_user(user_id: int) -> bool:
    with db_connection() as connection:
        cursor = connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cursor.rowcount > 0


# =====================================================
# MODEL LOG FUNCTIONS
# =====================================================

def save_model_log(
    model_name: str,
    model_version: str,
    *,
    accuracy: Optional[float] = None,
    precision_score: Optional[float] = None,
    recall_score: Optional[float] = None,
    f1_score: Optional[float] = None,
    roc_auc: Optional[float] = None,
    notes: Optional[str] = None,
) -> None:
    with db_connection() as connection:
        connection.execute(
            """
            INSERT INTO model_logs (
                model_name,
                model_version,
                accuracy,
                precision_score,
                recall_score,
                f1_score,
                roc_auc,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_name, model_version)
            DO UPDATE SET
                accuracy = excluded.accuracy,
                precision_score = excluded.precision_score,
                recall_score = excluded.recall_score,
                f1_score = excluded.f1_score,
                roc_auc = excluded.roc_auc,
                notes = excluded.notes
            """,
            (
                model_name,
                model_version,
                accuracy,
                precision_score,
                recall_score,
                f1_score,
                roc_auc,
                notes,
            ),
        )


def list_model_logs() -> list[dict[str, Any]]:
    with db_connection() as connection:
        rows = connection.execute("""
            SELECT *
            FROM model_logs
            ORDER BY created_at DESC, id DESC
        """).fetchall()
        return [dict(row) for row in rows]


# =====================================================
# PROMOTE USER TO ADMIN
# =====================================================

def promote_user_to_admin(username: str) -> bool:
    with db_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE users
            SET role = 'admin'
            WHERE username = ?
            """,
            (username.strip(),),
        )
        return cursor.rowcount > 0
