"""Orquestrador ETL para consolidar USP, Unicamp e Unesp em uma base anonimizada."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from etl_common import PROCESSED_DIR, PROCESSED_PARQUET, validate_anonymization  # noqa: E402
from etl_unesp import load_unesp  # noqa: E402
from etl_unicamp import load_unicamp  # noqa: E402
from etl_usp import load_usp  # noqa: E402


def build_cruesp_dataset() -> pd.DataFrame:
    """Executa os três ETLs, consolida no esquema unificado e salva em Parquet."""
    df_usp = load_usp()
    df_unicamp = load_unicamp()
    df_unesp = load_unesp()

    df_all = pd.concat([df_usp, df_unicamp, df_unesp], ignore_index=True)
    df_all = validate_anonymization(df_all)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_all.to_parquet(PROCESSED_PARQUET, index=False, engine="pyarrow")

    # Remove base legada exclusivamente da Unicamp para evitar arquivos obsoletos
    legacy_parquet = PROCESSED_DIR / "salarios_limpos.parquet"
    if legacy_parquet.exists():
        legacy_parquet.unlink()
        print(f"\n[Build] Removido arquivo legado: {legacy_parquet.name}")

    size_kb = PROCESSED_PARQUET.stat().st_size / 1024
    print(f"\n[Build] Base consolidada salva em {PROCESSED_PARQUET} ({size_kb:.1f} KB)")
    print(f"[Build] Total de registros CRUESP: {len(df_all):,}")
    print("\n[Build] Resumo por universidade e vínculo:")
    print(df_all.groupby(["universidade", "vinculo"]).size().to_string())
    print("\n[Build] Resumo por universidade e carreira:")
    print(df_all.groupby(["universidade", "carreira"]).size().to_string())
    print("\n[Build] Medianas salariais recorrentes (R$):")
    print(
        df_all.groupby(["universidade", "carreira"])["salario_recorrente"]
        .median()
        .round(2)
        .to_string()
    )
    return df_all


if __name__ == "__main__":
    build_cruesp_dataset()
