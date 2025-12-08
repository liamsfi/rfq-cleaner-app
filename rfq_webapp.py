# rfq_webapp.py
import os
import json
import re
from io import BytesIO
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from docx import Document

from rfq_db import init_db, upsert_part, add_alternate_part, store_rfq_run

# ------------------------------------------------------------
# OpenAI client – supports local .env or Streamlit Cloud secrets
# ------------------------------------------------------------
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
if API_KEY:
    client = OpenAI(api_key=API_KEY)
else:
    client = None  # we'll block processing if this is missing

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "parts.db"

# ------------------------------------------------------------
# GPT prompt + helpers
# ------------------------------------------------------------

SYSTEM_PROMPT = """
You normalize RFQ line data for aerospace/defense components.

Input fields:
- QUOTE_NO
- SEQ
- CUSTOMER_CODE
- COL4_DESC: usually Korean description, may contain part numbers in parentheses.
- COL5_EXTRA: often contains part numbers, manufacturer names, or extra notes.
- MFR_RAW: raw manufacturer text.
- UOM: unit of measure.
- QTY: quantity.
- RDD_RAW: requested delivery date or text (may be Korean like '2026.03월' or '긴급').
- NOTES_RAW: free text.

Your tasks:

1) PART NUMBERS
- Find all part-number-like tokens across COL4_DESC and COL5_EXTRA.
- Part numbers are tokens with A–Z, 0–9, '-', '/' and NO SPACES.
- Ignore pure size values like 'Ø9.7' or '9.7MM'.
- The FIRST part number you find is the PRIMARY part number.
- Any additional part numbers are ALTERNATE part numbers.
- IMPORTANT:
  - If you see two part-like tokens separated ONLY BY SPACES (e.g. "MS3124E 16-26SW"),
    treat them as a SINGLE COMBINED part number: "MS3124E 16-26SW".
    Do NOT split them into primary + alternate in that case.
  - Only create true alternate_part_numbers when there is clear punctuation or wording
    separating different parts (e.g. comma, semicolon, "OR", "ALT", etc.):
    like "M23053/5-206-C,RNF-100-1/4-X" → primary "M23053/5-206-C", alternate "RNF-100-1/4-X".

2) DESCRIPTION_EN
- Translate COL4_DESC and any useful English content into natural ENGLISH.
- REMOVE part numbers and manufacturer names from the description; it should describe WHAT the item is.
- The final description must be ENGLISH ONLY and ALL UPPERCASE (no Korean characters).

3) MANUFACTURER
- Use MFR_RAW and any signals in COL5_EXTRA.
- Output:
  - manufacturer_name: clean manufacturer name in UPPERCASE, e.g. "TE CONNECTIVITY", "AMPHENOL", "PARADIGM TMC.", "CINCH".
  - manufacturer_aliases: list of alternate or raw forms (also UPPERCASE).
- If you are not reasonably sure, set manufacturer_name to null and manufacturer_aliases to [].

4) RDD (requested delivery date)
- Based on RDD_RAW:
  - If it's like '2026.03월' → convert to a neutral format like '2026-03'.
  - If it is text like '긴급' or 'ASAP' → convert to ENGLISH like 'URGENT' or 'ASAP'.
- The final RDD must contain NO KOREAN CHARACTERS and be UPPERCASE.
- If RDD_RAW clearly looks like a manufacturer name or unrelated text, leave RDD empty.

5) NOTES_EN
- Translate NOTES_RAW into English, ALL UPPERCASE.
- It must not contain Korean characters.

6) OUTPUT
Return ONLY JSON in this form:

{
  "primary_part_number": "STRING",
  "alternate_part_numbers": ["STRING", ...],
  "description_en": "STRING, ENGLISH, ALL CAPS, NO PART NUMBERS, NO KOREAN",
  "manufacturer_name": "STRING OR NULL",
  "manufacturer_aliases": ["STRING", ...],
  "rdd": "STRING, ENGLISH/NUMERIC ONLY, ALL CAPS, NO KOREAN",
  "notes_en": "STRING, ENGLISH ONLY, ALL CAPS, NO KOREAN"
}
"""


def call_gpt_for_row(row: dict) -> dict:
    """Send a single RFQ line to GPT and return structured JSON."""
    if client is None:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    user_prompt = json.dumps(row, ensure_ascii=False, indent=2)

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"RFQ LINE:\n{user_prompt}"},
        ],
    )

    return json.loads(resp.choices[0].message.content)


def strip_korean(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"[\u3131-\u318F\uAC00-\uD7A3]", "", text).strip()


def normalize_rdd(rdd: str) -> str:
    """Normalize requested delivery to YYYY-MM or URGENT/ASAP/etc."""
    if not rdd:
        return ""
    s = strip_korean(rdd).upper()

    if not s:
        return ""

    if "URGEN" in s:
        s = s.replace("URGEN", "URGENT")

    if "ASAP" in s:
        return "ASAP"
    if "URGENT REQUEST" in s:
        return "URGENT REQUEST"
    if "URGENT" in s:
        return "URGENT"

    m = re.search(r"(\d{4})[.\-\/](\d{1,2})", s)
    if m:
        year = m.group(1)
        month = m.group(2).zfill(2)
        return f"{year}-{month}"

    if re.fullmatch(r"\d{4}", s):
        return ""

    if re.fullmatch(r"[A-Z\s\.\-&]+", s):
        return ""

    if re.search(r"[A-Z]", s) and re.search(r"\d", s):
        return ""

    return s


def split_alt_parts(alts: List[str]) -> List[str]:
    cleaned = []
    for a in alts or []:
        token = str(a).strip().upper()
        if token and token not in cleaned:
            cleaned.append(token)
    return cleaned


def looks_like_header(first_row: pd.Series) -> bool:
    """
    Very conservative header detection:
    only treat as header if column 2 is a long all-letter word (like CUSTOMER_CODE).
    """
    if len(first_row) < 3:
        return False

    from pandas import isna

    val = first_row.iloc[2]
    if isna(val):
        return False

    s = str(val).strip()
    if s.lower() in ("nan", "none", ""):
        return False

    return s.isalpha() and len(s) >= 5


def process_dataframe(df: pd.DataFrame, source_filename: str) -> pd.DataFrame:
    """
    Take raw RFQ dataframe, update DB, return cleaned dataframe.
    Supports 8, 9 or 10 columns input.
    """
    from pandas import isna

    # Drop header row if it looks like one
    if len(df) > 0 and looks_like_header(df.iloc[0]):
        df = df.iloc[1:].reset_index(drop=True)

    n_cols = df.shape[1]
    if n_cols not in (8, 9, 10):
        raise ValueError(f"Input has {n_cols} columns; expected 8, 9, or 10.")

    # Map columns explicitly by layout
    if n_cols == 8:
        df = df.iloc[:, :8].copy()
        df.columns = [
            "QUOTE_NO",
            "SEQ",
            "CUSTOMER_CODE",
            "COL4_DESC",
            "MFR_RAW",
            "UOM",
            "QTY",
            "RDD_RAW",
        ]
        df["COL5_EXTRA"] = ""
        df["NOTES_RAW"] = ""
    elif n_cols == 9:
        df = df.iloc[:, :9].copy()
        df.columns = [
            "QUOTE_NO",
            "SEQ",
            "CUSTOMER_CODE",
            "COL4_DESC",
            "COL5_EXTRA",
            "MFR_RAW",
            "UOM",
            "QTY",
            "RDD_RAW",
        ]
        df["NOTES_RAW"] = ""
    else:  # 10
        df = df.iloc[:, :10].copy()
        df.columns = [
            "QUOTE_NO",
            "SEQ",
            "CUSTOMER_CODE",
            "COL4_DESC",
            "COL5_EXTRA",
            "MFR_RAW",
            "UOM",
            "QTY",
            "RDD_RAW",
            "NOTES_RAW",
        ]

    conn = init_db(str(DB_PATH))

    clean_rows = []
    total = len(df)
    progress = st.progress(0)
    status = st.empty()

    for idx, row in df.iterrows():
        quote_no = "" if isna(row["QUOTE_NO"]) else str(row["QUOTE_NO"]).strip()
        seq = "" if isna(row["SEQ"]) else str(row["SEQ"]).strip()

        customer_code = "" if isna(row["CUSTOMER_CODE"]) else str(row["CUSTOMER_CODE"]).strip()

        row_dict = {
            "QUOTE_NO": quote_no,
            "SEQ": seq,
            "CUSTOMER_CODE": customer_code,
            "COL4_DESC": "" if isna(row["COL4_DESC"]) else str(row["COL4_DESC"]),
            "COL5_EXTRA": "" if isna(row["COL5_EXTRA"]) else str(row["COL5_EXTRA"]),
            "MFR_RAW": "" if isna(row["MFR_RAW"]) else str(row["MFR_RAW"]),
            "UOM": "" if isna(row["UOM"]) else str(row["UOM"]),
            "QTY": "" if isna(row["QTY"]) else str(row["QTY"]),
            "RDD_RAW": "" if isna(row["RDD_RAW"]) else str(row["RDD_RAW"]),
            "NOTES_RAW": "" if isna(row["NOTES_RAW"]) else str(row["NOTES_RAW"]),
        }

        if (
            not row_dict["CUSTOMER_CODE"]
            and not row_dict["COL4_DESC"]
            and not row_dict["COL5_EXTRA"]
        ):
            continue

        status.text(f"Processing QUOTE {quote_no}, SEQ {seq} ({idx+1}/{total})")
        progress.progress(int((idx + 1) / total * 100))

        parsed = call_gpt_for_row(row_dict)

        primary_pn = str(parsed.get("primary_part_number", "")).strip().upper()
        alt_raw = split_alt_parts(parsed.get("alternate_part_numbers", []))
        alt_pns = [p for p in alt_raw if p and p != primary_pn]

        desc_en = strip_korean(parsed.get("description_en", "") or "").upper()

        mfr_name_raw = parsed.get("manufacturer_name", "") or ""
        mfr_name = strip_korean(mfr_name_raw).upper() or None

        mfr_aliases_raw = parsed.get("manufacturer_aliases") or []
        mfr_aliases = [strip_korean(a).upper() for a in mfr_aliases_raw if strip_korean(a)]

        rdd_clean = normalize_rdd(parsed.get("rdd", "") or "")
        notes_en = strip_korean(parsed.get("notes_en", "") or "").upper()

        if primary_pn and primary_pn.lower() != "nan":
            upsert_part(
                conn,
                part_number=primary_pn,
                description_en=desc_en,
                manufacturer_name=mfr_name,
                manufacturer_aliases=mfr_aliases,
            )
            for alt in alt_pns:
                add_alternate_part(conn, primary_pn, alt)

        clean_rows.append(
            {
                "QUOTE_NO": quote_no,
                "SEQ": seq,
                "CUSTOMER_CODE": customer_code,
                "PART_NUMBER": primary_pn,
                "ALT_PARTS": ", ".join(alt_pns),
                "DESCRIPTION_EN": desc_en,
                "MFR_CLEAN": mfr_name or "",
                "UOM": row_dict["UOM"],
                "QTY": row_dict["QTY"],
                "RDD": rdd_clean,
                "NOTES_EN": notes_en,
                # pricing fields – empty for now, ready for use:
                "SUPPLIER_NAME": "",
                "UNIT_PRICE": None,
                "CURRENCY": "",
                "PRICE_VALID_TO": "",
            }
        )

    if clean_rows:
        store_rfq_run(conn, source_filename, clean_rows)

    conn.close()

    if not clean_rows:
        raise ValueError("No valid rows found in input.")

    df_clean = pd.DataFrame(clean_rows)
    return df_clean


# ------------------------------------------------------------
# RFQ DOCX document generator
# ------------------------------------------------------------

def create_rfq_docx_document(
    cleaned_df: pd.DataFrame,
    supplier_name: str,
    requester_name: str,
    rfq_reference: str,
    additional_notes: str = "",
) -> BytesIO:
    """Build a professional RFQ Word document (.docx)."""
    doc = Document()

    quote_no = (
        cleaned_df["QUOTE_NO"].dropna().astype(str).str.strip().replace("nan", "").iloc[0]
        if "QUOTE_NO" in cleaned_df.columns and len(cleaned_df) > 0
        else ""
    )

    supplier_name = supplier_name or "SUPPLIER"
    requester_name = requester_name or "REQUESTER"
    rfq_reference = rfq_reference or (f"RFQ {quote_no}" if quote_no else "REQUEST FOR QUOTATION")

    title = doc.add_heading("REQUEST FOR QUOTATION (RFQ)", level=1)
    title.alignment = 0

    p = doc.add_paragraph()
    p.add_run("RFQ Reference: ").bold = True
    p.add_run(rfq_reference)

    if quote_no:
        p = doc.add_paragraph()
        p.add_run("Customer Quote No: ").bold = True
        p.add_run(quote_no)

    p = doc.add_paragraph()
    p.add_run("Requester: ").bold = True
    p.add_run(requester_name)

    p = doc.add_paragraph()
    p.add_run("Intended Supplier: ").bold = True
    p.add_run(supplier_name)

    if additional_notes:
        doc.add_paragraph()
        p = doc.add_paragraph()
        p.add_run("RFQ Notes:").bold = True
        doc.add_paragraph(additional_notes)

    doc.add_paragraph()
    doc.add_paragraph(
        "Please provide your best pricing and lead time for the following items:"
    )

    cols = [
        "SEQ",
        "CUSTOMER_CODE",
        "PART_NUMBER",
        "ALT_PARTS",
        "DESCRIPTION_EN",
        "MFR_CLEAN",
        "UOM",
        "QTY",
        "RDD",
        "NOTES_EN",
    ]

    table = doc.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for idx, col in enumerate(cols):
        hdr_cells[idx].text = col.replace("_", " ")

    for _, row in cleaned_df.iterrows():
        row_cells = table.add_row().cells
        for idx, col in enumerate(cols):
            value = row.get(col, "")
            if value is None:
                value = ""
            row_cells[idx].text = str(value)

    doc.add_paragraph()
    doc.add_paragraph(
        "When responding, please reference the RFQ reference above and include any "
        "minimum order quantities, packaging requirements, and applicable terms."
    )

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


# ------------------------------------------------------------
# RFQ history + pricing helpers
# ------------------------------------------------------------

def load_rfq_list() -> pd.DataFrame:
    conn = init_db(str(DB_PATH))
    df = pd.read_sql_query(
        """
        SELECT id, quote_no, source_filename, created_at
        FROM rfqs
        ORDER BY created_at DESC
        """,
        conn,
    )
    conn.close()
    return df


def load_rfq_lines_with_pricing(rfq_id: int) -> pd.DataFrame:
    conn = init_db(str(DB_PATH))
    df = pd.read_sql_query(
        """
        SELECT
            id,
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
        FROM rfq_lines
        WHERE rfq_id = ?
        ORDER BY seq
        """,
        conn,
        params=(rfq_id,),
    )
    conn.close()
    return df


def save_rfq_pricing(edited_df: pd.DataFrame) -> None:
    """Persist pricing fields back into rfq_lines."""
    conn = init_db(str(DB_PATH))
    cur = conn.cursor()

    for _, row in edited_df.iterrows():
        line_id = int(row["id"])
        supplier_name = (row.get("supplier_name") or "").strip()
        currency = (row.get("currency") or "").strip()
        price_valid_to = (row.get("price_valid_to") or "").strip()

        unit_price_val = row.get("unit_price")
        if pd.isna(unit_price_val):
            unit_price = None
        else:
            try:
                unit_price = float(unit_price_val)
            except Exception:
                unit_price = None

        cur.execute(
            """
            UPDATE rfq_lines
               SET supplier_name = ?,
                   unit_price = ?,
                   currency = ?,
                   price_valid_to = ?
             WHERE id = ?
            """,
            (supplier_name, unit_price, currency, price_valid_to, line_id),
        )

    conn.commit()
    conn.close()


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------

st.set_page_config(page_title="RFQ Cleaning Web App", page_icon="⚙️", layout="wide")

st.title("⚙️ RFQ Cleaning & Pricing Web App")

st.write(
    "Upload a raw RFQ Excel file. "
    "The app will clean descriptions, manufacturers, RDD, remove Korean, "
    "update a local parts database, store the RFQ in the DB, "
    "generate a professional RFQ document, and let you manage pricing for all stored RFQs."
)

if API_KEY:
    st.success("OPENAI_API_KEY is configured.")
else:
    st.error("OPENAI_API_KEY is not set. Configure it in `.env` (local) or Streamlit secrets (cloud).")

uploaded_file = st.file_uploader("Upload RFQ Excel (.xlsx)", type=["xlsx"])

cleaned_df = None

if uploaded_file is not None:
    st.write(f"**File:** {uploaded_file.name}")

    if st.button("Process RFQ"):
        if not API_KEY:
            st.error("Cannot process: OPENAI_API_KEY is missing.")
        else:
            try:
                raw_df = pd.read_excel(uploaded_file, header=None)
            except Exception as e:
                st.error(f"Could not read Excel: {e}")
            else:
                with st.spinner("Processing RFQ with GPT..."):
                    try:
                        cleaned_df = process_dataframe(raw_df, uploaded_file.name)
                    except Exception as e:
                        st.error(f"Error while processing RFQ: {e}")
                    else:
                        st.success("RFQ processed and stored successfully.")
                        st.session_state["cleaned_df"] = cleaned_df
else:
    st.info("Upload an Excel file to begin.")

# If we have a cleaned DF in session, show downloads
if "cleaned_df" in st.session_state:
    cleaned_df = st.session_state["cleaned_df"]

if cleaned_df is not None:
    st.subheader("Preview of cleaned data")
    st.dataframe(cleaned_df.head(50))

    # Cleaned RFQ export (Excel table)
    buffer_clean = BytesIO()
    cleaned_df.to_excel(buffer_clean, index=False)
    buffer_clean.seek(0)
    base_name = Path(uploaded_file.name).stem if uploaded_file is not None else "rfq"
    out_name_clean = f"{base_name}_clean.xlsx"

    st.download_button(
        label="⬇️ Download cleaned RFQ table (Excel)",
        data=buffer_clean,
        file_name=out_name_clean,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.markdown("### Professional RFQ document")

    supplier_name = st.text_input("Supplier name (for the RFQ doc)", "")
    requester_name = st.text_input("Your company / requester (for the RFQ doc)", "")
    rfq_ref = st.text_input("RFQ reference / subject", "")
    rfq_notes = st.text_area("High-level RFQ notes (optional)", "")

    rfq_doc_buffer = create_rfq_docx_document(
        cleaned_df,
        supplier_name=supplier_name,
        requester_name=requester_name,
        rfq_reference=rfq_ref,
        additional_notes=rfq_notes,
    )

    out_name_doc = f"{base_name}_RFQ_document.docx"
    st.download_button(
        label="⬇️ Download RFQ document (.docx)",
        data=rfq_doc_buffer,
        file_name=out_name_doc,
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

# ------------------------------------------------------------
# RFQ HISTORY & PRICING SECTION
# ------------------------------------------------------------

st.markdown("---")
st.header("📚 RFQ History & 💰 Pricing")

rfq_list_df = load_rfq_list()

if rfq_list_df.empty:
    st.info("No RFQs stored yet. Process an RFQ above and it will appear here.")
else:
    def _label(row):
        q = row["quote_no"] or "(no quote)"
        fname = row["source_filename"] or "(no file)"
        created = row["created_at"]
        return f"{q}  |  {fname}  |  {created}"

    rfq_list_df["label"] = rfq_list_df.apply(_label, axis=1)

    selected_label = st.selectbox(
        "Select an RFQ to view / edit pricing:",
        options=rfq_list_df["label"].tolist(),
    )

    selected_row = rfq_list_df[rfq_list_df["label"] == selected_label].iloc[0]
    selected_rfq_id = int(selected_row["id"])

    st.write(f"**Selected RFQ ID:** {selected_rfq_id}")
    st.write(f"**Quote No:** {selected_row['quote_no']}")
    st.write(f"**Source file:** {selected_row['source_filename']}")
    st.write(f"**Created at:** {selected_row['created_at']}")

    lines_df = load_rfq_lines_with_pricing(selected_rfq_id)

    if lines_df.empty:
        st.warning("No lines found for this RFQ.")
    else:
        st.subheader("RFQ Lines with Pricing")

        editable_df = st.data_editor(
            lines_df,
            num_rows="fixed",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("id", disabled=True),
                "seq": st.column_config.TextColumn("SEQ", disabled=True),
                "customer_code": st.column_config.TextColumn("CUSTOMER CODE", disabled=True),
                "part_number": st.column_config.TextColumn("PART NUMBER", disabled=True),
                "alt_parts": st.column_config.TextColumn("ALT PARTS", disabled=True),
                "description_en": st.column_config.TextColumn("DESCRIPTION", disabled=True),
                "mfr_clean": st.column_config.TextColumn("MFR", disabled=True),
                "uom": st.column_config.TextColumn("UOM", disabled=True),
                "qty": st.column_config.NumberColumn("QTY", disabled=True),
                "rdd": st.column_config.TextColumn("RDD", disabled=True),
                "notes_en": st.column_config.TextColumn("NOTES", disabled=True),
                "supplier_name": st.column_config.TextColumn("SUPPLIER NAME"),
                "unit_price": st.column_config.NumberColumn("UNIT PRICE"),
                "currency": st.column_config.TextColumn("CURRENCY"),
                "price_valid_to": st.column_config.TextColumn("PRICE VALID TO"),
            },
        )

        if st.button("💾 Save pricing changes for this RFQ"):
            try:
                save_rfq_pricing(editable_df)
                st.success("Pricing saved to database.")
            except Exception as e:
                st.error(f"Failed to save pricing: {e}")
