"""
pipeline/clean_output.py
==========================
The same cleaning rules as your Colab "CSV Cleaning Script", minus the
Colab-specific upload/download bits, so it can run headlessly as part of
run_pipeline.py step 5.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

log = logging.getLogger(__name__)

NUMERIC_COLS = ["score", "ratings_count", "installs", "days_since_released", "months_since_launch"]
BOOLEAN_COLS = ["free", "offers_iap"]
STRING_COLS = [
    "bundle_id", "app_name", "description", "summary", "genreid",
    "content_rating", "developerid", "developer", "launch_date",
    "country_code", "os_type",
]

# Play Store reports installs as strings like "0+", "10,000+", "1,000,000+" —
# strip the grouping commas and trailing "+" before coercing to numeric.
_INSTALLS_STRIP = re.compile(r"[,+\s]")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lowercase/strip columns, coerce numeric & boolean types, collapse
    whitespace in text columns, and drop rows with no usable bundle_id.
    Any columns from the enrichment step (flags, bins, etc.) that aren't in
    the lists above are passed through untouched.
    """
    df = df.copy()
    df.columns = df.columns.str.lower().str.strip()

    if "installs" in df.columns:
        df["installs"] = df["installs"].astype(str).str.replace(_INSTALLS_STRIP, "", regex=True)

    for col in NUMERIC_COLS:
        if col in df.columns:
            before = df[col].notna().sum()
            df[col] = pd.to_numeric(df[col], errors="coerce")
            after = df[col].notna().sum()
            if before - after:
                log.info("  %-22s: %d values were non-numeric -> NULL", col, before - after)

    for col in BOOLEAN_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().isin(["true", "1", "yes", "t"])

    for col in STRING_COLS:
        if col in df.columns:
            df[col] = (
                df[col].astype(str).str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )

    if "bundle_id" in df.columns:
        before_rows = len(df)
        df = df[df["bundle_id"].notna() & ~df["bundle_id"].isin(["", "nan", "None"])]
        dropped = before_rows - len(df)
        if dropped:
            log.info("  Dropped %d rows with invalid bundle_id", dropped)

    return df.reset_index(drop=True)