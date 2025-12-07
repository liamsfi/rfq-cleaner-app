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

from rfq_db import init_db, upsert_part, add_alternate_part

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


def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Core logic: take raw RFQ dataframe, update DB, return cleaned dataframe.

    We support these layouts:

    8 columns (short form):
        0: QUOTE_NO
        1: SEQ
        2: CUSTOMER_CODE
        3: COL4_DESC (PN / desc)
        4: MFR_RAW
        5: UOM
        6: QTY
        7: RDD_RAW

    9 columns (normal form, no NOTES):
        0: QUOTE_NO
        1: SEQ
        2: CUSTOMER_CODE
        3: COL4_DESC
        4: COL5_EXTRA
        5: MFR_RAW
        6: UOM
        7: QTY
        8: RDD_RAW

    10 columns (full form with NOTES):
        0: QUOTE_NO
        1: SEQ
        2: CUSTOMER_CODE
        3: COL4_DESC
        4: COL5_EXTRA
        5: MFR_RAW
        6: UOM
        7: QTY
        8: RDD_RAW
        9: NOTES_RAW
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
    else:  # 10 columns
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

        if isna(row["CUSTOMER_CODE"]):
            customer_code = ""
        else:
            customer_code = str(row["CUSTOMER_CODE"]).strip()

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

        if not row_dict["CUSTOMER_CODE"] and not row_dict["COL4_DESC"] and not row_dict["COL5_EXTRA"]:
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
            }
        )

    conn.close()

    if not clean_rows:
        raise ValueError("No valid rows found in input.")

    df_clean = pd.DataFrame(clean_rows)
    return df_clean


# ------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------

st.set_page_config(page_title="RFQ Cleaner", page_icon="⚙️", layout="wide")

st.title("⚙️ RFQ Cleaning Web App")

st.write(
    "Upload a raw RFQ Excel file. "
    "The app will clean descriptions, manufacturers, RDD, remove Korean, "
    "update a local parts database, and let you download a cleaned Excel."
)

if API_KEY:
    st.success("OPENAI_API_KEY is configured.")
else:
    st.error("OPENAI_API_KEY is not set. Configure it in `.env` (local) or Streamlit secrets (cloud).")

uploaded_file = st.file_uploader("Upload RFQ Excel (.xlsx)", type=["xlsx"])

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
                        cleaned_df = process_dataframe(raw_df)
                    except Exception as e:
                        st.error(f"Error while processing RFQ: {e}")
                    else:
                        st.success("RFQ processed successfully.")

                        st.subheader("Preview of cleaned data")
                        st.dataframe(cleaned_df.head(50))

                        buffer = BytesIO()
                        cleaned_df.to_excel(buffer, index=False)
                        buffer.seek(0)

                        base_name = Path(uploaded_file.name).stem
                        out_name = f"{base_name}_clean.xlsx"

                        st.download_button(
                            label="⬇️ Download cleaned RFQ",
                            data=buffer,
                            file_name=out_name,
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        )
else:
    st.info("Upload an Excel file to begin.")
