"""Pipeline de ETL e anonimização dos dados salariais da Unicamp.

Lê o CSV bruto em ``data/raw/``, limpa e converte valores monetários,
calcula remuneração recorrente vs. bruta total, classifica carreiras e
níveis PAEPE, remove dados pessoais identificáveis (Nome, Matrícula/CPF)
e exporta a base anonimizada em ``data/processed/salarios_limpos.parquet``.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_PATH = ROOT_DIR / "data" / "processed" / "salarios_limpos.parquet"


def normalize_text(value: str) -> str:
    """Remove acentos, converte para maiúsculas e normaliza espaços."""
    text = str(value).strip().upper()
    text = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )
    return re.sub(r"\s+", " ", text)


def parse_brl_currency(series: pd.Series) -> pd.Series:
    """Converte strings monetárias brasileiras ('12.345,67') ou padrão ('5122.67') em float."""
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("R$", "", regex=False)
        .str.replace(" ", "", regex=False)
    )

    def _convert(val: str) -> float:
        if not val or val.lower() in {"nan", "none", "-", ""}:
            return 0.0
        # Formato brasileiro com vírgula decimal: "12.345,67" ou "1234,56"
        if "," in val:
            val = val.replace(".", "").replace(",", ".")
        try:
            return float(val)
        except ValueError:
            return np.nan

    return cleaned.map(_convert).astype("float64")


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


def find_raw_csv() -> Path:
    """Localiza o CSV bruto em data/raw/."""
    csv_files = sorted(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Nenhum arquivo .csv encontrado em {RAW_DIR}. "
            "Coloque o arquivo de salários da Unicamp em data/raw/."
        )
    return csv_files[0]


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
    """Classifica o servidor em Docente, Técnico-Administrativo (PAEPE) ou Temporário/Estágio."""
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

    return "Técnico-Administrativo (PAEPE)"


def classify_nivel_paepe(
    cargo: str, referencia: str, carreira: str
) -> tuple[str | None, str]:
    """Classifica servidores PAEPE por escolaridade/complexidade a partir do cargo.

    Retorna ``(nivel_paepe, origem_classificacao)``, onde ``origem_classificacao``
    indica se a regra veio do nome do cargo, da referência oficial PAEPE (fallback
    apenas para títulos genéricos como 'Administrativo') ou não foi classificada.
    """
    if carreira != "Técnico-Administrativo (PAEPE)":
        return None, "nao_paepe"

    full = normalize_text(cargo)
    prefix = full.split("/", 1)[0].strip() if "/" in full else ""
    role = full.split("/", 1)[1].strip() if "/" in full else full

    # 1. Expressões explícitas de escolaridade no cargo
    if re.search(r"\b(NIVEL SUPERIOR|NIVEL SUP|APOIO SUPERIOR)\b", role):
        return "Nível Superior", "cargo"
    if re.search(r"\b(NIVEL MEDIO|APOIO MEDIO)\b", role):
        return "Nível Médio / Técnico", "cargo"

    # 2. Exceção de Nível Superior que contém a palavra "Assistente"
    if re.search(r"\bASSISTENTE SOCIAL\b", role):
        return "Nível Superior", "cargo"

    # 3. Nível Fundamental / Operacional (antes de Técnico/Superior para capturar
    #    'Auxiliar de Enfermagem', 'Auxiliar Técnico', 'Oficial', etc.)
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

    # 4. Nível Médio / Técnico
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

    # 5. Nível Superior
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

    # 6. Ofícios operacionais restantes (quando não vieram com prefixo Técnico)
    if re.search(
        r"\b(ELETRICIST\w*|MECANIC\w*|INSTALADOR\w*|VIDREIR\w*|SOLDAD\w*|"
        r"MARCENEIR\w*|FUNILEIR\w*|CHAVEIR\w*|CALDEIREIR\w*)\b",
        role,
    ):
        return "Nível Fundamental / Operacional", "cargo"

    # 7. Fallback pela Referência oficial da carreira PAEPE (F*, M*, S*) apenas
    #    para títulos genéricos (ex.: 'Administrativo', 'PAEPE APOSENTADO / Prof Assuntos Admin')
    ref = str(referencia).strip().upper() if pd.notna(referencia) else ""
    if re.match(r"^S\d", ref):
        return "Nível Superior", "referencia_fallback"
    if re.match(r"^M\d", ref):
        return "Nível Médio / Técnico", "referencia_fallback"
    if re.match(r"^F\d", ref):
        return "Nível Fundamental / Operacional", "referencia_fallback"

    return "Outros Níveis PAEPE", "nao_classificado"


def run_etl() -> pd.DataFrame:
    """Executa o pipeline completo de ETL e salva o arquivo Parquet anonimizado."""
    csv_path = find_raw_csv()
    encoding, sep = detect_csv_params(csv_path)
    print(f"[ETL] Lendo arquivo: {csv_path.name} (encoding={encoding}, sep={sep!r})")

    df = pd.read_csv(csv_path, sep=sep, encoding=encoding, dtype=str)
    total_raw = len(df)
    print(f"[ETL] Registros brutos lidos: {total_raw:,}")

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
        raise ValueError(
            f"Colunas obrigatórias não encontradas. Colunas disponíveis: {cols}"
        )

    # Conversão monetária segura (formato brasileiro e padrão float)
    rem_mes = parse_brl_currency(df[col_rem_mes])
    abono = parse_brl_currency(df[col_abono]) if col_abono else pd.Series(0.0, index=df.index)
    redutor = parse_brl_currency(df[col_redutor]) if col_redutor else pd.Series(0.0, index=df.index)
    ferias_13 = parse_brl_currency(df[col_ferias_13]) if col_ferias_13 else pd.Series(0.0, index=df.index)
    eventuais = parse_brl_currency(df[col_eventuais]) if col_eventuais else pd.Series(0.0, index=df.index)
    liquido = parse_brl_currency(df[col_liquido]) if col_liquido else pd.Series(np.nan, index=df.index)

    # Remuneração bruta total efetiva (considerando redutor do teto constitucional)
    # e remuneração recorrente (subtraindo verbas eventuais, férias/13º e abonos/indenizações)
    verbas_eventuais = abono + ferias_13 + eventuais
    salario_bruto = (rem_mes - redutor) + verbas_eventuais
    salario_recorrente = salario_bruto - verbas_eventuais  # == rem_mes - redutor

    out = pd.DataFrame(index=df.index)
    out["cargo"] = df[col_cargo].fillna("NÃO INFORMADO").str.strip()
    out["unidade"] = (
        df[col_lotacao].map(extract_unit_name)
        if col_lotacao
        else "NÃO INFORMADA"
    )
    if col_vinculo:
        out["vinculo"] = df[col_vinculo].fillna("Não informado").str.strip()

    ref_series = df[col_ref] if col_ref else pd.Series("", index=df.index)
    out["carreira"] = [
        classify_carreira(c, r) for c, r in zip(out["cargo"], ref_series)
    ]

    nivel_results = [
        classify_nivel_paepe(c, r, car)
        for c, r, car in zip(out["cargo"], ref_series, out["carreira"])
    ]
    out["nivel_paepe"] = [res[0] for res in nivel_results]
    origem_class = pd.Series([res[1] for res in nivel_results], index=df.index)

    out["salario_recorrente"] = salario_recorrente.round(2)
    out["salario_bruto"] = salario_bruto.round(2)
    out["verbas_eventuais"] = verbas_eventuais.round(2)
    out["total_liquido"] = liquido.round(2)

    # Remove registros com remuneração zerada ou negativa
    valid_mask = (out["salario_recorrente"] > 0) & (out["salario_bruto"] > 0)
    removed_count = int((~valid_mask).sum())
    out = out[valid_mask].reset_index(drop=True)
    origem_class = origem_class[valid_mask].reset_index(drop=True)

    # Logs de auditoria para revisão dos cargos PAEPE
    print(f"[ETL] Registros removidos (remuneração <= 0): {removed_count}")
    print(f"[ETL] Registros válidos finais: {len(out):,}")
    print("\n[ETL] Distribuição por carreira:")
    print(out["carreira"].value_counts().to_string())

    print("\n[ETL] Distribuição por nível PAEPE:")
    print(out["nivel_paepe"].value_counts(dropna=True).to_string())

    fallback_df = out[origem_class == "referencia_fallback"]
    if not fallback_df.empty:
        print(
            f"\n[ETL] Cargos PAEPE genéricos classificados via Referência oficial "
            f"(F/M/S): {len(fallback_df)} registros"
        )
        print(
            fallback_df.groupby(["cargo", "nivel_paepe"])
            .size()
            .sort_values(ascending=False)
            .to_string()
        )

    outros_df = out[out["nivel_paepe"] == "Outros Níveis PAEPE"]
    print(
        f"\n[ETL] Cargos em 'Outros Níveis PAEPE' para revisão "
        f"({len(outros_df)} registros, {outros_df['cargo'].nunique()} cargos distintos):"
    )
    if outros_df.empty:
        print("  (Nenhum cargo não classificado)")
    else:
        print(outros_df["cargo"].value_counts().to_string())

    # Garantir anonimização estrita (nenhuma coluna de Nome, Matrícula ou CPF)
    forbidden = {"nome", "matricula", "matrícula", "cpf"}
    assert forbidden.isdisjoint({c.lower() for c in out.columns}), (
        "Coluna pessoal detectada antes de salvar!"
    )

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PROCESSED_PATH, index=False, engine="pyarrow")
    size_kb = PROCESSED_PATH.stat().st_size / 1024
    print(
        f"\n[ETL] Base anonimizada salva em {PROCESSED_PATH} "
        f"({size_kb:.1f} KB, colunas={list(out.columns)})"
    )
    return out


if __name__ == "__main__":
    run_etl()
