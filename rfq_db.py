# rfq_db.py
import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Optional

DB_DEFAULT_PATH = Path(__file__).parent / "parts.db"


def init_db(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Initialize (or open) the SQLite database and ensure tables exist.
    Returns an open sqlite3.Connection.
    """
    if db_path is None:
        db_path = str(DB_DEFAULT_PATH)

    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Manufacturers
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS manufacturers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            aliases TEXT DEFAULT '[]'
        )
        """
    )

    # Parts (master table)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            part_number TEXT NOT NULL UNIQUE,
            description_en TEXT,
            manufacturer_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (manufacturer_id) REFERENCES manufacturers(id)
        )
        """
    )

    # Part alternates (cross-reference)
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS part_alternates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            primary_part_id INTEGER NOT NULL,
            alt_part_id INTEGER NOT NULL,
            UNIQUE (primary_part_id, alt_part_id),
            FOREIGN KEY (primary_part_id) REFERENCES parts(id),
            FOREIGN KEY (alt_part_id) REFERENCES parts(id)
        )
        """
    )

    # RFQ header table
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rfqs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quote_no TEXT,
            source_filename TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # RFQ line table with pricing fields
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS rfq_lines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rfq_id INTEGER NOT NULL,
            seq TEXT,
            customer_code TEXT,
            part_number TEXT,
            alt_parts TEXT,
            description_en TEXT,
            mfr_clean TEXT,
            uom TEXT,
            qty TEXT,
            rdd TEXT,
            notes_en TEXT,
            supplier_name TEXT,
            unit_price REAL,
            currency TEXT,
            price_valid_to TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (rfq_id) REFERENCES rfqs(id)
        )
        """
    )

    conn.commit()
    return conn


# ------------------------------------------------------------
# Manufacturer helpers
# ------------------------------------------------------------

def add_or_get_manufacturer(
    conn: sqlite3.Connection,
    manufacturer_name: str,
    aliases: Optional[List[str]] = None,
) -> int:
    """
    Ensure a manufacturer row exists, update aliases if needed, and
    return its id.
    """
    if not manufacturer_name:
        raise ValueError("manufacturer_name must be non-empty")

    aliases = aliases or []
    cur = conn.cursor()

    # Try to find by canonical name
    cur.execute("SELECT id, aliases FROM manufacturers WHERE name = ?", (manufacturer_name,))
    row = cur.fetchone()

    if row:
        existing_aliases = json.loads(row["aliases"] or "[]")
        new_aliases = set(a for a in existing_aliases if a) | set(a for a in aliases if a)
        cur.execute(
            "UPDATE manufacturers SET aliases = ? WHERE id = ?",
            (json.dumps(sorted(new_aliases)), row["id"]),
        )
        conn.commit()
        return row["id"]

    # Otherwise insert a new one
    cur.execute(
        "INSERT INTO manufacturers (name, aliases) VALUES (?, ?)",
        (manufacturer_name, json.dumps(sorted(set(a for a in aliases if a)))),
    )
    conn.commit()
    return cur.lastrowid


# ------------------------------------------------------------
# Parts + alternates
# ------------------------------------------------------------

def upsert_part(
    conn: sqlite3.Connection,
    part_number: str,
    description_en: Optional[str] = None,
    manufacturer_name: Optional[str] = None,
    manufacturer_aliases: Optional[List[str]] = None,
) -> int:
    """
    Insert or update a part in the 'parts' table.
    Returns the part id.
    """
    if not part_number:
        raise ValueError("part_number must be non-empty")

    cur = conn.cursor()
    manufacturer_id = None

    if manufacturer_name:
        manufacturer_id = add_or_get_manufacturer(
            conn,
            manufacturer_name=manufacturer_name,
            aliases=manufacturer_aliases or [],
        )

    # Check if part already exists
    cur.execute("SELECT id, description_en, manufacturer_id FROM parts WHERE part_number = ?", (part_number,))
    row = cur.fetchone()

    if row:
        # Update description / manufacturer only if we have something non-empty
        new_desc = description_en or row["description_en"]
        new_mfr_id = manufacturer_id or row["manufacturer_id"]
        cur.execute(
            """
            UPDATE parts
               SET description_en = ?,
                   manufacturer_id = ?,
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = ?
            """,
            (new_desc, new_mfr_id, row["id"]),
        )
        conn.commit()
        return row["id"]

    # Insert new part
    cur.execute(
        """
        INSERT INTO parts (part_number, description_en, manufacturer_id)
        VALUES (?, ?, ?)
        """,
        (part_number, description_en, manufacturer_id),
    )
    conn.commit()
    return cur.lastrowid


def add_alternate_part(conn: sqlite3.Connection, primary_part_number: str, alt_part_number: str) -> None:
    """
    Link an alternate part to a primary part. Creates both parts in 'parts'
    if needed, then adds a record to 'part_alternates' (no-op if already present).
    """
    if not primary_part_number or not alt_part_number:
        return

    primary_id = upsert_part(conn, primary_part_number)
    alt_id = upsert_part(conn, alt_part_number)

    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT OR IGNORE INTO part_alternates (primary_part_id, alt_part_id)
            VALUES (?, ?)
            """,
            (primary_id, alt_id),
        )
        conn.commit()
    except sqlite3.Error:
        conn.rollback()


# ------------------------------------------------------------
# RFQ storage
# ------------------------------------------------------------

def store_rfq_run(
    conn: sqlite3.Connection,
    source_filename: str,
    lines: List[Dict],
) -> int:
    """
    Store an RFQ 'run' (one uploaded file) in 'rfqs' and its lines in 'rfq_lines'.
    lines is a list of dicts that match what the webapp generates:
        QUOTE_NO, SEQ, CUSTOMER_CODE, PART_NUMBER, ALT_PARTS, DESCRIPTION_EN,
        MFR_CLEAN, UOM, QTY, RDD, NOTES_EN,
        SUPPLIER_NAME, UNIT_PRICE, CURRENCY, PRICE_VALID_TO
    Returns the rfq_id for the newly inserted RFQ.
    """
    if not lines:
        raise ValueError("lines must be a non-empty list")

    cur = conn.cursor()

    # Use the first line's quote_no as the RFQ header quote number
    first_quote = str(lines[0].get("QUOTE_NO", "") or "").strip()

    cur.execute(
        """
        INSERT INTO rfqs (quote_no, source_filename)
        VALUES (?, ?)
        """,
        (first_quote, source_filename),
    )
    rfq_id = cur.lastrowid

    # Insert line items
    for line in lines:
        cur.execute(
            """
            INSERT INTO rfq_lines (
                rfq_id,
                seq,
                customer_code,
                part_number,
                alt_parts,
                description_en,
                mfr_clean,
                uom,
                qty,
                rdd,
                notes_en,
                supplier_name,
                unit_price,
                currency,
                price_valid_to
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rfq_id,
                str(line.get("SEQ", "") or ""),
                str(line.get("CUSTOMER_CODE", "") or ""),
                str(line.get("PART_NUMBER", "") or ""),
                str(line.get("ALT_PARTS", "") or ""),
                str(line.get("DESCRIPTION_EN", "") or ""),
                str(line.get("MFR_CLEAN", "") or ""),
                str(line.get("UOM", "") or ""),
                str(line.get("QTY", "") or ""),
                str(line.get("RDD", "") or ""),
                str(line.get("NOTES_EN", "") or ""),
                str(line.get("SUPPLIER_NAME", "") or ""),
                line.get("UNIT_PRICE", None),
                str(line.get("CURRENCY", "") or ""),
                str(line.get("PRICE_VALID_TO", "") or ""),
            ),
        )

    conn.commit()
    return rfq_id
