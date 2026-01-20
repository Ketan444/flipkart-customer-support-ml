import re
import pandas as pd

def clean_text(text):
    """
    Cleans text by lowering, removing special chars, and normalizing spaces.
    """
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def prepare_text(df):
    """
    Combines 'Customer Remarks' and 'Issue_reported at' into a single clean text.
    """
    df["text"] = (
        df["Customer Remarks"].fillna("") + " " +
        df["Issue_reported at"].fillna("")
    )

    df["text"] = df["text"].apply(clean_text)
    return df
