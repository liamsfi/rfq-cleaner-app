import sqlite3
from pathlib import Path
import json
from typing import List, Optional


def init_db(db_path: str) -> sqlite3.Connection:
    """Create / open the SQLite DB and ensure tables exist."""
    db_file = Path(db_path)
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Manufacturers table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS manufacturers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            aliases TEXT
        )
        """
    )

    # Parts table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            part_number TEXT UNIQUE,
            description_en TEXT,
            manufacturer_id INTEGER,
            FOREIGN KEY (manufacturer_id) REFERENCES manufacturers(id)
        )
        """
    )

    # Alternate parts mapping
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS alternate_parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            primary_part TEXT,
            alternate_part TEXT,
            UNIQUE(primary_part, alternate_part)
        )
        """
    )

    conn.commit()
    return conn


def add_or_get_manufacturer(
    conn: sqlite3.Connection,
    name: Optional[str],
    aliases: Optional[List[str]] = None,
) -> Optional[int]:
    """Insert or update a manufacturer; return its id."""
    if not name:
        return None

    name = name.strip().upper()
    aliases = aliases or []

    cur = conn.cursor()

    cur.execute("SELECT id, aliases FROM manufacturers WHERE name = ?", (name,))
    row = cur.fetchone()

    if row:
        # Merge aliases
        existing_aliases = json.loads(row["aliases"]) if row["aliases"] else []
        merged = sorted(set(existing_aliases) | set(a.upper() for a in aliases if a))
        cur.execute(
            "UPDATE manufacturers SET aliases = ? WHERE id = ?",
            (json.dumps(merged), row["id"]),
        )
        conn.commit()
        return row["id"]
    else:
        alias_list = [a.upper() for a in aliases if a]
        cur.execute(
            "INSERT INTO manufacturers (name, aliases) VALUES (?, ?)",
            (name, json.dumps(alias_list)),
        )
        conn.commit()
        return cur.lastrowid


def upsert_part(
    conn: sqlite3.Connection,
    part_number: str,
    description_en: str,
    manufacturer_name: Optional[str],
    manufacturer_aliases: Optional[List[str]] = None,
) -> None:
    """Insert or update a part record."""
    if not part_number:
        return

    part_number = part_number.strip().upper()
    manufacturer_id = add_or_get_manufacturer(conn, manufacturer_name, manufacturer_aliases)

    cur = conn.cursor()
    cur.execute("SELECT id FROM parts WHERE part_number = ?", (part_number,))
    row = cur.fetchone()

    if row:
        cur.execute(
            "UPDATE parts SET description_en = ?, manufacturer_id = ? WHERE id = ?",
            (description_en, manufacturer_id, row["id"]),
        )
    else:
        cur.execute(
            "INSERT INTO parts (part_number, description_en, manufacturer_id) VALUES (?, ?, ?)",
            (part_number, description_en, manufacturer_id),
        )

    conn.commit()


def add_alternate_part(conn: sqlite3.Connection, primary_part: str, alternate_part: str) -> None:
    """Add a mapping between primary and alternate part numbers."""
    if not primary_part or not alternate_part:
        return

    primary_part = primary_part.strip().upper()
    alternate_part = alternate_part.strip().upper()

    cur = conn.cursor()
    cur.execute(
        """
        INSERT OR IGNORE INTO alternate_parts (primary_part, alternate_part)
        VALUES (?, ?)
        """,
        (primary_part, alternate_part),
    )
    conn.commit()
