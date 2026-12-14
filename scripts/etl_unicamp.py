"""Pipeline de ETL e anonimização dos dados salariais da Unicamp."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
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


def detect_csv_params(csv_path: Path) -> tuple[str, str]:
    """Detecta encoding (utf-8 / latin1) e delimitador ('|', ';', ',') do CSV."""
    raw_bytes = csv_path.read_bytes()[:8192]
    encoding = "utf-8-sig"
    try:
        sample = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        encoding = "latin1"
        sample = raw_bytes.decode("latin1")

    first_line = sample.splitlines()[0] if sample.splitlines() else ""
    candidates = ["|", ";", ","]
    sep = max(candidates, key=lambda c: first_line.count(c))
    if first_line.count(sep) == 0:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="|;,")
            sep = dialect.delimiter
        except csv.Error:
            sep = ";"
    return encoding, sep


def find_unicamp_csv() -> Path:
    """Localiza o CSV bruto da Unicamp em data/raw/."""
    preferred = RAW_DIR / "consultar-salarios.csv"
    if preferred.exists():
        return preferred
    candidates = [
        p
        for p in sorted(RAW_DIR.glob("*.csv"))
        if "unesp" not in p.name.lower() and "usp" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Nenhum arquivo CSV da Unicamp encontrado em {RAW_DIR}."
        )
    return candidates[0]


def find_column(columns: list[str], patterns: list[str]) -> str | None:
    """Encontra uma coluna cujo nome normalizado corresponda a algum padrão regex."""
    norm_map = {col: normalize_text(col) for col in columns}
    for pattern in patterns:
        for orig, norm in norm_map.items():
            if re.search(pattern, norm):
                return orig
    return None


def extract_unit_name(lotacao: str) -> str:
    """Extrai o nome da Unidade/Instituto de topo da coluna Lotação.

    Remove o código numérico inicial (ex.: '05.15 ') e preserva siglas
    com 'P/' internas ao nome da unidade (como 'CENTRO MULTIDISC P/ ...').
    """
    if pd.isna(lotacao):
        return "NÃO INFORMADA"
    top_level = re.split(r"(?<! P)/", str(lotacao).strip())[0]
    cleaned = re.sub(r"^\d+(?:\.\d+)*\s+", "", top_level).strip()
    return cleaned if cleaned else "NÃO INFORMADA"


def classify_carreira(cargo: str, referencia: str) -> str:
    """Classifica o servidor em Docente, Técnico-Administrativo ou Temporário/Estágio."""
    c_norm = normalize_text(cargo)
    r_norm = str(referencia).strip().upper() if pd.notna(referencia) else ""

    if re.search(
        r"\b(ESTAGIARI\w*|RESIDENTE\w*|BOLSISTA\w*|TEMPORARI\w*)\b", c_norm
    ):
        return "Temporário/Estágio"

    if (
        re.search(
            r"(\bPROFESSOR\b|\bPROF\.|\bPROF TITULAR|\bPESQUISADOR\b|\bDOCENTE\b)",
            c_norm,
        )
        or r_norm == "MS1"
    ):
        return "Docente"

    return "Técnico-Administrativo"


def classify_nivel_tecnico(
    cargo: str, referencia: str, carreira: str
) -> tuple[str | None, str]:
    """Classifica servidores Técnico-Administrativos (PAEPE) por escolaridade/complexidade."""
    if carreira != "Técnico-Administrativo":
        return None, "nao_tecnico"

    full = normalize_text(cargo)
    prefix = full.split("/", 1)[0].strip() if "/" in full else ""
    role = full.split("/", 1)[1].strip() if "/" in full else full

    if re.search(r"\b(NIVEL SUPERIOR|NIVEL SUP|APOIO SUPERIOR)\b", role):
        return "Nível Superior", "cargo"
    if re.search(r"\b(NIVEL MEDIO|APOIO MEDIO)\b", role):
        return "Nível Médio / Técnico", "cargo"

    if re.search(r"\bASSISTENTE SOCIAL\b", role):
        return "Nível Superior", "cargo"

    if re.search(
        r"\b(AUXILIAR|AUX|SERVENTE|VIGIA|VIGILANTE|OPERADOR|OFICIAL|"
        r"ATENDENTE|RECEPCIONISTA|TELEFONISTA|COPEIRO|COZINHEIRO|"
        r"TRABALHADOR|ZELADOR|REPARADOR|JARDINEIRO|PEDREIRO|PINTOR|"
        r"CARPINTEIRO|SERRALHEIRO|ENCANADOR|ALMOXARIFE|TAPECEIRO|"
        r"INSPETOR|PORTARIA|PORTEIRO|MOTORISTA|COSTUREIR\w*|CONTINUO|"
        r"GARCOM|FAXINEIR\w*|ASCENSORISTA|LAVANDERIA)\b",
        role,
    ):
        return "Nível Fundamental / Operacional", "cargo"

    is_explicit_superior_title = bool(
        re.search(
            r"\b(PROFISSIONAL|PROFISS|PROFIS|ANALISTA|ANAL|ENGENHEIR\w*|MEDICO)\b",
            role,
        )
    )
    if not is_explicit_superior_title and (
        re.search(
            r"\b(TECNICO|TEC|ELETROTECNICO|CITOTECNICO|CENOTECNICO|"
            r"ASSISTENTE|PROGRAMADOR|PROGR|DESENHISTA|DESEN|FOTOGRAFO|"
            r"COMPRADOR|SEGURANCA|FISCAL|MESTRE|PROTETICO|RECREACIONISTA)\b",
            role,
        )
        or re.search(r"\b(TECNICO|TEC)\b", prefix)
    ):
        return "Nível Médio / Técnico", "cargo"

    if re.search(
        r"\b(PROFISSIONAL|PROFISS|PROFIS|ANALISTA|ANAL|MEDICO|ENFERMEIR\w*|"
        r"ENGENHEIR\w*|ENG|ADVOGAD\w*|PROCURADOR\w*|BIBLIOTECARI\w*|"
        r"PSICOLOG\w*|BIOLOG\w*|FARMACEUTIC\w*|FISIOTERAPEUT\w*|"
        r"NUTRICIONIST\w*|QUIMIC\w*|FISIC\w*|ESTATISTIC\w*|CONTADOR\w*|"
        r"ADMINISTRADOR\w*|ADMIN DE SISTEMAS|ARQUITET\w*|DENTIST\w*|CIRURGIAO|CIR|"
        r"FONOAUDIOLOG\w*|TERAPEUT\w*|JORNALIST\w*|PEDAGOG\w*|ECONOMIST\w*|"
        r"BIOMEDIC\w*|BIOINFORMAT\w*|BIOTECNOLOGIST\w*|TECNOLOG\w*|"
        r"SOCIOLOG\w*|GEOLOG\w*|VETERINARI\w*|AUDITOR\w*|ASSESSOR\w*|"
        r"MUSIC\w*|TRADUTOR\w*|REVISOR\w*|EDITOR\w*|PRODUTOR\w*|"
        r"HISTORIADOR\w*|ANTROPOLOG\w*|GEOGRAF\w*|MATEMATIC\w*|ODONTOLOG\w*|"
        r"EDUCADOR\w*|ARTISTA|MAESTRO|REGENTE|DOCUMENTALISTA|MUSEOLOG\w*|"
        r"ARQUIVIST\w*|COMUNICADOR\w*|PUBLICITARI\w*|DESIGNER|CITOLOGIST\w*|"
        r"ORTOPTIST\w*|ORIENTADOR\w*|ESPECIALISTA|SECRETARIO EXECUTIVO|"
        r"RELACOES INTERNACIONAIS|RELACOES PUBLICAS|AGENTE DE COMUNICACAO|"
        r"PROF EDUCACAO|PROF ESPECIALIZADO|PROF DE PESQ)\b",
        role,
    ):
        return "Nível Superior", "cargo"

    if re.search(
        r"\b(ELETRICIST\w*|MECANIC\w*|INSTALADOR\w*|VIDREIR\w*|SOLDAD\w*|"
        r"MARCENEIR\w*|FUNILEIR\w*|CHAVEIR\w*|CALDEIREIR\w*)\b",
        role,
    ):
        return "Nível Fundamental / Operacional", "cargo"

    ref = str(referencia).strip().upper() if pd.notna(referencia) else ""
    if re.match(r"^S\d", ref):
        return "Nível Superior", "referencia_fallback"
    if re.match(r"^M\d", ref):
        return "Nível Médio / Técnico", "referencia_fallback"
    if re.match(r"^F\d", ref):
        return "Nível Fundamental / Operacional", "referencia_fallback"

    return "Outros Níveis", "nao_classificado"


def load_unicamp(csv_path: Path | None = None) -> pd.DataFrame:
    """Executa o ETL da Unicamp e retorna o DataFrame no esquema unificado."""
    path = csv_path or find_unicamp_csv()
    encoding, sep = detect_csv_params(path)
    print(f"[Unicamp] Lendo {path.name} (encoding={encoding}, sep={sep!r})")

    df = pd.read_csv(path, sep=sep, encoding=encoding, dtype=str)
    total_raw = len(df)

    cols = list(df.columns)
    col_lotacao = find_column(cols, [r"LOTACAO", r"UNIDADE", r"ORGAO"])
    col_cargo = find_column(cols, [r"^CARGO", r"FUNCAO"])
    col_ref = find_column(cols, [r"REFERENCIA", r"NIVEL"])
    col_vinculo = find_column(cols, [r"VINCULO", r"SITUACAO", r"STATUS"])

    col_rem_mes = find_column(cols, [r"REMUNERACAO DO MES", r"REMUNERACAO BRUTA", r"BRUTO"])
    col_abono = find_column(cols, [r"ABONO", r"INDENIZAC"])
    col_redutor = find_column(cols, [r"REDUTOR"])
    col_ferias_13 = find_column(cols, [r"FERIAS", r"13O", r"13º"])
    col_eventuais = find_column(cols, [r"EVENTUAIS", r"PLANT"])
    col_liquido = find_column(cols, [r"LIQUIDO"])

    if not col_cargo or not col_rem_mes:
        raise ValueError(f"Colunas obrigatórias não encontradas na Unicamp: {cols}")

    rem_mes = parse_brl_currency(df[col_rem_mes])
    abono = parse_brl_currency(df[col_abono]) if col_abono else pd.Series(0.0, index=df.index)
    redutor = parse_brl_currency(df[col_redutor]) if col_redutor else pd.Series(0.0, index=df.index)
    ferias_13 = parse_brl_currency(df[col_ferias_13]) if col_ferias_13 else pd.Series(0.0, index=df.index)
    eventuais = parse_brl_currency(df[col_eventuais]) if col_eventuais else pd.Series(0.0, index=df.index)
    liquido = parse_brl_currency(df[col_liquido]) if col_liquido else pd.Series(np.nan, index=df.index)

    verbas_eventuais = abono + ferias_13 + eventuais
    salario_recorrente = rem_mes - redutor
    salario_bruto = salario_recorrente + verbas_eventuais

    out = pd.DataFrame(index=df.index)
    out["universidade"] = "Unicamp"
    out["competencia"] = "2026-11"
    out["unidade"] = (
        df[col_lotacao].map(extract_unit_name)
        if col_lotacao
        else "NÃO INFORMADA"
    )
    out["cargo"] = df[col_cargo].fillna("NÃO INFORMADO").str.strip()
    out["vinculo"] = (
        df[col_vinculo].fillna("Não especificado").str.strip()
        if col_vinculo
        else "Não especificado"
    )

    ref_series = df[col_ref] if col_ref else pd.Series("", index=df.index)
    out["carreira"] = [
        classify_carreira(c, r) for c, r in zip(out["cargo"], ref_series)
    ]
    out["nivel_tecnico"] = [
        classify_nivel_tecnico(c, r, car)[0]
        for c, r, car in zip(out["cargo"], ref_series, out["carreira"])
    ]
    out["salario_recorrente"] = salario_recorrente.round(2)
    out["salario_bruto"] = salario_bruto.round(2)
    out["verbas_eventuais"] = verbas_eventuais.round(2)
    out["total_liquido"] = liquido.round(2)

    out = validate_anonymization(out)
    log_etl_summary("Unicamp", total_raw, out)
    return out


if __name__ == "__main__":
    load_unicamp()
