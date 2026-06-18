import pandas as pd
import json
from pathlib import Path

from ingestion.pdf_loader import load_pdf
from ingestion.docx_loader import load_docx
from ingestion.ppt_loader import load_ppt


def load_document(file_path):

    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)

    elif ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".csv":
        df = pd.read_csv(file_path)
        return df.to_string()

    elif ext == ".xlsx":
        df = pd.read_excel(file_path)
        return df.to_string()

    elif ext == ".json":
        with open(file_path, "r") as f:
            return json.dumps(
                json.load(f),
                indent=2
            )

    elif ext == ".docx":
        return load_docx(file_path)

    elif ext == ".pptx":
        return load_ppt(file_path)

    else:
        raise ValueError(
            f"Unsupported file type: {ext}"
        )