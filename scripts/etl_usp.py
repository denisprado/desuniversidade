"""Pipeline de ETL e anonimização dos dados salariais da USP."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from etl_common import (  # noqa: E402
    RAW_DIR,
    log_etl_summary,
    normalize_text,
    parse_brl_currency,
    validate_anonymization,
)


def classify_vinculo_usp(categoria: object) -> str:
    """Mapeia Categoria da USP para Ativo ou Aposentado."""
    cat = normalize_text(categoria)
    if cat in {"DOCENTE", "CELETISTA", "FUNC AUT"}:
        return "Ativo"
    if cat in {"DOC APOS", "FUNC APOS", "COMPL APOS"}:
        return "Aposentado"
    return "Não especificado"


def classify_carreira_usp(categoria: object, classe: object) -> str:
    """Mapeia Categoria e Classe da USP para Docente ou Técnico-Administrativo."""
    cat = normalize_text(categoria)
    cls = normalize_text(classe)
    if cat in {"DOCENTE", "DOC APOS"}:
        return "Docente"
    if re.search(r"\b(PROF|DOCENTE|AUX ENSINO|ASSISTENTE)\b", cls):
        return "Docente"
    return "Técnico-Administrativo"


def classify_nivel_usp(classe: object, funcao: object, carreira: str) -> str | None:
    """Classifica servidores Técnico-Administrativos da USP por escolaridade/complexidade."""
    if carreira != "Técnico-Administrativo":
        return None

    cls = normalize_text(classe)
    func = normalize_text(funcao)

    # Prioridade 1: Classe oficial da USP
    if cls.startswith("SUPERIOR") or cls in {
        "BIOLOG",
        "BIOLOG CHEFE",
        "HISTORIOGR",
        "GEOGRAFO",
        "ETNOLOGO",
        "ENG AGRI",
        "MUSEOLOGO",
        "MATEMATICO",
    }:
        return "Nível Superior"

    if cls.startswith("TECNICO") or cls.startswith("TEC "):
        return "Nível Médio / Técnico"

    if cls.startswith("BASICO") or cls == "ALIMENTACAO":
        return "Nível Fundamental / Operacional"

    # Prioridade 2: Classe 'Administrativa' ou ausente — classificar pela Função
    if re.search(
        r"\b(ADVOGAD\w*|BIBLIOTECONOMIST\w*|BIBLIOTECARI\w*|ANALISTA|"
        r"ESPECIALISTA|MEDIC\w*|ENFERMEIR\w*|ENGENHEIR\w*|PROCURADOR\w*|"
        r"CONTADOR\w*|ADMINISTRADOR\w*|PSICOLOG\w*|BIOLOG\w*|FARMACEUTIC\w*|"
        r"QUIMIC\w*|FISIC\w*|PEDAGOG\w*|JORNALIST\w*|ARQUITET\w*|ECONOMIST\w*|"
        r"CIRURGIAO|DENTIST\w*|FISIOTERAPEUT\w*|NUTRICIONIST\w*)\b",
        func,
    ):
        return "Nível Superior"

    if re.search(
        r"\b(ASSISTENTE|TECNICO|TECNICA|SECRETARI\w*|OPERADOR DE COMPUTADOR|"
        r"PROGRAMADOR\w*|DESENHISTA|FOTOGRAFO|COMPRADOR\w*)\b",
        func,
    ):
        return "Nível Médio / Técnico"

    if re.search(
        r"\b(AUXILIAR|TORNEIRO|MOTORISTA|VIGIA|VIGILANTE|OPERADOR|"
        r"OFICIAL|SERVENTE|COPEIRO|COZINHEIRO|ATENDENTE|RECEPCIONISTA|"
        r"TELEFONISTA|JARDINEIRO|PEDREIRO|MARCENEIRO|MECANICO|ELETRICISTA|"
        r"ENCANADOR|TRABALHADOR|AGENTE DE VIGILANCIA)\b",
        func,
    ):
        return "Nível Fundamental / Operacional"

    return "Outros Níveis"


def load_usp(txt_path: Path | None = None) -> pd.DataFrame:
    """Executa o ETL da USP e retorna o DataFrame no esquema unificado."""
    path = txt_path or (RAW_DIR / "usp_salarios.txt")
    if not path.exists():
        raise FileNotFoundError(f"Arquivo da USP não encontrado em {path}")

    print(f"[USP] Lendo {path.name} (encoding='latin1', sep=';')")
    df = pd.read_csv(path, sep=";", encoding="latin1", dtype=str, index_col=False)
    df.columns = [c.strip() for c in df.columns]
    total_raw = len(df)

    # Remove linhas auxiliares de gratificação sem Categoria (docentes aposentados já têm linha principal)
    cat_valid = df["Categoria"].notna() & (df["Categoria"].str.strip() != "")
    df = df[cat_valid].copy()

    salario_recorrente = parse_brl_currency(df["Salário Mensal"])
    verbas_eventuais = parse_brl_currency(df["Parcelas Eventuais"])
    salario_bruto = salario_recorrente + verbas_eventuais
    total_liquido = parse_brl_currency(df["Líquido"])

    cargo = df["Função"].fillna("").str.strip()
    classe_clean = df["Classe"].fillna("").str.strip()
    cargo = cargo.where(cargo != "", classe_clean)
    cargo = cargo.where(cargo != "", "NÃO INFORMADO")

    out = pd.DataFrame(index=df.index)
    out["universidade"] = "USP"
    out["competencia"] = "2026-11"
    out["unidade"] = (
        df["Unid/Orgão"]
        .fillna("NÃO INFORMADA")
        .str.strip()
        .replace("", "NÃO INFORMADA")
    )
    out["cargo"] = cargo
    out["vinculo"] = df["Categoria"].map(classify_vinculo_usp)
    out["carreira"] = [
        classify_carreira_usp(cat, cls)
        for cat, cls in zip(df["Categoria"], df["Classe"])
    ]
    out["nivel_tecnico"] = [
        classify_nivel_usp(cls, fn, car)
        for cls, fn, car in zip(df["Classe"], out["cargo"], out["carreira"])
    ]
    out["salario_recorrente"] = salario_recorrente.round(2)
    out["salario_bruto"] = salario_bruto.round(2)
    out["verbas_eventuais"] = verbas_eventuais.round(2)
    out["total_liquido"] = total_liquido.round(2)

    out = validate_anonymization(out)
    log_etl_summary("USP", total_raw, out)
    return out


if __name__ == "__main__":
    load_usp()
