"""Utilitários compartilhados e esquema unificado para os ETLs do CRUESP (USP, Unicamp, Unesp)."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_PARQUET = PROCESSED_DIR / "salarios_cruesp.parquet"

UNIFIED_COLUMNS = [
    "universidade",
    "competencia",
    "unidade",
    "cargo",
    "vinculo",
    "carreira",
    "nivel_tecnico",
    "salario_recorrente",
    "salario_bruto",
    "verbas_eventuais",
    "total_liquido",
]

FORBIDDEN_PERSONAL_COLUMNS = {
    "nome",
    "matricula",
    "matrícula",
    "cpf",
    "depto/setor",
}


def normalize_text(value: object) -> str:
    """Remove acentos, converte para maiúsculas e colapsa espaços."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip().upper()
    text = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", text)


def parse_brl_currency(series: pd.Series) -> pd.Series:
    """Converte valores monetários em formato brasileiro ('R$ 12.345,67') ou padrão ('5122.67') para float."""

    def _convert(val: object) -> float:
        if val is None or pd.isna(val):
            return 0.0
        cleaned = re.sub(r"[\s\xa0R$]+", "", str(val))
        if not cleaned or cleaned.lower() in {"nan", "none", "-"}:
            return 0.0
        if "," in cleaned:
            cleaned = cleaned.replace(".", "").replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return np.nan

    return series.map(_convert).astype("float64")


def validate_anonymization(df: pd.DataFrame) -> pd.DataFrame:
    """Valida esquema unificado, anonimização estrita e positividade salarial."""
    lower_cols = {c.lower() for c in df.columns}
    leaked = FORBIDDEN_PERSONAL_COLUMNS.intersection(lower_cols)
    if leaked:
        raise AssertionError(
            f"Colunas de identificação pessoal detectadas antes de salvar: {sorted(leaked)}"
        )

    missing = [c for c in UNIFIED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no esquema unificado: {missing}")

    out = df[UNIFIED_COLUMNS].copy()
    valid_mask = (out["salario_recorrente"] > 0) & (out["salario_bruto"] > 0)
    out = out[valid_mask].reset_index(drop=True)
    return out


def log_etl_summary(
    universidade: str,
    total_raw: int,
    df_out: pd.DataFrame,
    outros_label: str = "Outros Níveis",
) -> None:
    """Imprime relatório padrão de auditoria do ETL no terminal."""
    removed = total_raw - len(df_out)
    print(f"\n[{universidade}] Registros brutos: {total_raw:,} | Removidos: {removed:,} | Válidos: {len(df_out):,}")
    print(f"[{universidade}] Vínculos:")
    print(df_out["vinculo"].value_counts(dropna=False).to_string())
    print(f"[{universidade}] Carreiras:")
    print(df_out["carreira"].value_counts(dropna=False).to_string())
    print(f"[{universidade}] Níveis Técnico-Administrativos:")
    print(df_out["nivel_tecnico"].value_counts(dropna=True).to_string())

    outros_df = df_out[df_out["nivel_tecnico"] == outros_label]
    print(
        f"[{universidade}] Cargos em '{outros_label}' ({len(outros_df)} registros, "
        f"{outros_df['cargo'].nunique()} distintos):"
    )
    if outros_df.empty:
        print("  (Nenhum cargo não classificado)")
    else:
        print(outros_df["cargo"].value_counts().to_string())
