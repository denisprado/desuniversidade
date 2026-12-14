"""Pipeline de ETL e anonimização dos dados salariais da Unesp."""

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


def classify_vinculo_unesp(situacao: object, funcao: object) -> str:
    """Mapeia Situação/Função da Unesp para Ativo ou Aposentado."""
    sit = normalize_text(situacao)
    fn = normalize_text(funcao)
    if sit.startswith("APOSENTADO") or re.search(
        r"\b(APOSENTADORIA|PENSIONISTA)\b", fn
    ):
        return "Aposentado"
    return "Ativo"


def classify_carreira_unesp(funcao: object) -> str:
    """Mapeia Função da Unesp para Docente ou Técnico-Administrativo."""
    fn = normalize_text(funcao)
    if re.search(
        r"(\bPROF\b|PROF\.|\bDOC ENS|\bPESQUISADOR\b|"
        r"\bAUXILIAR DE ENSINO\b|\bDEM I\b|\bDEM II\b)",
        fn,
    ):
        return "Docente"
    return "Técnico-Administrativo"


def classify_nivel_unesp(funcao: object, carreira: str) -> str | None:
    """Classifica servidores Técnico-Administrativos da Unesp por escolaridade/complexidade."""
    if carreira != "Técnico-Administrativo":
        return None

    fn = normalize_text(funcao)

    if re.search(r"\b(APOSENTADORIA CAT M|PENSIONISTA CAT M)\b", fn):
        return "Outros Níveis"

    # Nível Superior (verificar ASSIST TEC ADM, ASSIST SUP ACAD III/IV e TEC SUP ADM antes de Médio)
    if re.search(
        r"(\bASSIST TEC ADM\b|\bASSIST SUP ACAD (?:III|IV)\b|\bTEC SUP ADM UNIV\b|"
        r"\bANALISTA\b|\bBIBLIOTECARI\w*|\bENFERMEIR\w*|\bPEDAGOG\w*|"
        r"\bASSISTENTE SOCIAL\b|\bMEDICO\b|\bCONTADOR\w*|\bPSICOLOG\w*|"
        r"\bBIOLOGO\b|\bBIOLOGISTA\b|\bCIRURGIAO DENTISTA\b|\bADMINISTRADOR\b|"
        r"\bENGENHEIR\w*|\bNUTRICIONIST\w*|\bFARMACEUTIC\w*|\bQUIMIC\w*|"
        r"\bFISIOTERAPEUT\w*|\bFONOAUDIOLOG\w*|\bTERAPEUT OCUPACIONAL\b|"
        r"\bJORNALISTA\b|\bADVOGADO\b|\bPR UNIV\b|\bASSIST JURIDICO\b|"
        r"\bZOOTECNISTA\b|\bHISTORIOGRAFO\b|\bMETEOROLOGISTA\b|\bARQUITETO\b|"
        r"\bBIOMEDICO\b|\bFISICO\b|\bECONOMISTA\b|\bORTOPTISTA\b|\bTECNOLOGO\b|"
        r"\bRELACOES PUBLICAS\b|\bREGENTE DE CORAL\b|\bPRODUTOR\b|\bREVISOR\b|"
        r"\bASSES\b|\bASSESSOR\b|\bDIR TEC\b|\bSUPERVISOR TEC\b)",
        fn,
    ):
        return "Nível Superior"

    # Nível Médio / Técnico
    if re.search(
        r"(\bASSIST ADMINIST\b|\bASSIST SUP ACAD (?:I|II)\b|\bASSIST DE INFORM\b|"
        r"\bTEC\b|\bOFICIAL DE ADM UNIV\b|\bSECRETARIO\b|\bRECREACIONISTA\b|"
        r"\bPROGRAMADOR\b|\bINSTRUM CIRURGICO\b|\bASSIST EDUCACIONAL\b|"
        r"\bASSIST DE TELEFONIA\b|\bCONTR FINANCEIRO\b|\bCONTR PAGTO PESSOAL\b|"
        r"\bLOCUTOR\b|\bDISCOTECARIO\b|\bSALVA VIDAS\b|\bOP DE RADIO\b|"
        r"\bASSIST TEC (?:DIR|GAB)\b)",
        fn,
    ):
        return "Nível Médio / Técnico"

    # Nível Fundamental / Operacional
    if re.search(
        r"(\bASSIST OPER\b|\bAG DE VIG\b|\bAG DE TEL\b|\bAUX\b|\bAUXILIAR\b|"
        r"\bMOTORISTA\b|\bOPERADOR DE MAQUINAS\b|\bOP FORNO\b|\bATEND\b|"
        r"\bOFICIAL DE SERV\b|\bOF AP DE PRECISAO\b|\bJARDINEIRO\b)",
        fn,
    ):
        return "Nível Fundamental / Operacional"

    return "Outros Níveis"


def load_unesp(csv_path: Path | None = None) -> pd.DataFrame:
    """Executa o ETL da Unesp e retorna o DataFrame no esquema unificado."""
    path = csv_path or (RAW_DIR / "unesp_salarios.csv")
    if not path.exists():
        raise FileNotFoundError(f"Arquivo da Unesp não encontrado em {path}")

    print(f"[Unesp] Lendo {path.name} (encoding='utf-8-sig', sep=',')")
    df = pd.read_csv(path, sep=",", encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    total_raw = len(df)

    vencimentos = parse_brl_currency(df["Vencimentos"])
    remuneracao = parse_brl_currency(df["Remuneração"])
    redutor = parse_brl_currency(df["Redutor Constitucional"])
    liquido = parse_brl_currency(df["Salário Líquido"])

    # Na Unesp: Remuneração = base recorrente; Vencimentos = base + eventuais;
    # Redutor Constitucional está dentro de Descontos (Vencimentos - Descontos == Salário Líquido).
    salario_recorrente = remuneracao - redutor
    salario_bruto = vencimentos - redutor
    verbas_eventuais = salario_bruto - salario_recorrente

    anos = df["Ano"].fillna("2026").astype(str).str.strip()
    meses = df["Mês"].fillna("11").astype(str).str.strip().str.zfill(2)
    competencia = anos + "-" + meses

    situacao_col = "Situacao:" if "Situacao:" in df.columns else "Situacao"
    situacao_series = df[situacao_col] if situacao_col in df.columns else pd.Series("", index=df.index)

    out = pd.DataFrame(index=df.index)
    out["universidade"] = "Unesp"
    out["competencia"] = competencia
    out["unidade"] = "Não informada (SIC Unesp)"
    out["cargo"] = df["Função"].fillna("NÃO INFORMADO").str.strip()
    out["vinculo"] = [
        classify_vinculo_unesp(s, f)
        for s, f in zip(situacao_series, out["cargo"])
    ]
    out["carreira"] = out["cargo"].map(classify_carreira_unesp)
    out["nivel_tecnico"] = [
        classify_nivel_unesp(fn, car)
        for fn, car in zip(out["cargo"], out["carreira"])
    ]
    out["salario_recorrente"] = salario_recorrente.round(2)
    out["salario_bruto"] = salario_bruto.round(2)
    out["verbas_eventuais"] = verbas_eventuais.round(2)
    out["total_liquido"] = liquido.round(2)

    out = validate_anonymization(out)
    log_etl_summary("Unesp", total_raw, out)
    return out


if __name__ == "__main__":
    load_unesp()
