"""Painel interativo de análise da desigualdade salarial nas universidades estaduais paulistas (CRUESP).

Compara USP, Unicamp e Unesp e permite inspeção detalhada por universidade e unidade.

Execução local:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "data" / "processed" / "salarios_cruesp.parquet"

UNIVERSIDADES_ORDEM = ["USP", "Unicamp", "Unesp"]
UNIVERSIDADES_CORES = {
    "USP": "#0369A1",      # Azul
    "Unicamp": "#B91C1C",  # Vermelho
    "Unesp": "#0F766E",    # Verde-petróleo
}

CARREIRA_DOCENTE = "Docente"
CARREIRA_TECNICO = "Técnico-Administrativo"

COLOR_DOCENTE = "#B91C1C"
COLOR_TECNICO = "#0F766E"
COLOR_GERAL = "#1E293B"
COLOR_IGUALDADE = "#94A3B8"

NIVEL_ORDEM = [
    "Nível Fundamental / Operacional",
    "Nível Médio / Técnico",
    "Nível Superior",
    "Outros Níveis",
]
NIVEL_PRINCIPAIS = [
    "Nível Fundamental / Operacional",
    "Nível Médio / Técnico",
    "Nível Superior",
]
NIVEL_CORES = {
    "Nível Fundamental / Operacional": "#64748B",
    "Nível Médio / Técnico": "#0284C7",
    "Nível Superior": "#0F766E",
    "Outros Níveis": "#D97706",
}


# ---------------------------------------------------------------------------
# Funções estatísticas e formatação
# ---------------------------------------------------------------------------

def calcular_gini(valores: pd.Series | np.ndarray) -> float:
    """Calcula o Índice de Gini (escala de 0 a 1) de forma exata via NumPy.

    Fórmula discreta para vetor ordenado crescente x_1 <= ... <= x_n:
        G = sum_{i=1}^{n} (2*i - n - 1) * x_i / (n * sum(x))
    """
    arr = np.asarray(valores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    arr = arr[arr >= 0]
    n = arr.size
    if n == 0:
        return float("nan")
    total = arr.sum()
    if total <= 0:
        return float("nan")
    if n == 1:
        return 0.0

    arr_sorted = np.sort(arr)
    indices = np.arange(1, n + 1, dtype=np.float64)
    gini = np.sum((2.0 * indices - n - 1.0) * arr_sorted) / (n * total)
    return float(np.clip(gini, 0.0, 1.0))


def calcular_curva_lorenz(
    valores: pd.Series | np.ndarray, n_pontos: int = 201
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula os pontos percentuais da Curva de Lorenz (% servidores vs. % massa salarial)."""
    arr = np.asarray(valores, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if arr.size == 0 or arr.sum() <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    pct_pop_exato = np.linspace(0.0, 100.0, n + 1)
    pct_renda_exato = np.concatenate(
        [[0.0], np.cumsum(arr_sorted) / arr_sorted.sum() * 100.0]
    )

    grid = np.linspace(0.0, 100.0, n_pontos)
    renda_interp = np.interp(grid, pct_pop_exato, pct_renda_exato)
    return grid, renda_interp


def fmt_brl(valor: float) -> str:
    """Formata número em Real brasileiro (ex.: R$ 14.320,50)."""
    if pd.isna(valor):
        return "—"
    texto = f"{valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {texto}"


def fmt_num(valor: float, casas: int = 3) -> str:
    """Formata decimal com vírgula no padrão brasileiro."""
    if pd.isna(valor):
        return "—"
    texto = f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return texto


def fmt_int(valor: int | float) -> str:
    """Formata inteiro com separador de milhar por ponto."""
    if pd.isna(valor):
        return "—"
    return f"{int(valor):,}".replace(",", ".")


def resumir_universidade(df_univ: pd.DataFrame, col_salario: str) -> dict[str, float | int]:
    """Calcula os indicadores-chave de uma universidade para o recorte atual."""
    df_doc = df_univ[df_univ["carreira"] == CARREIRA_DOCENTE]
    df_tec = df_univ[df_univ["carreira"] == CARREIRA_TECNICO]

    med_doc = float(df_doc[col_salario].median()) if not df_doc.empty else float("nan")
    med_tec = float(df_tec[col_salario].median()) if not df_tec.empty else float("nan")
    razao_dt = (
        med_doc / med_tec
        if (pd.notna(med_doc) and pd.notna(med_tec) and med_tec > 0)
        else float("nan")
    )

    p10 = float(df_univ[col_salario].quantile(0.10)) if not df_univ.empty else float("nan")
    p90 = float(df_univ[col_salario].quantile(0.90)) if not df_univ.empty else float("nan")
    razao_p90_p10 = (
        p90 / p10 if (pd.notna(p10) and pd.notna(p90) and p10 > 0) else float("nan")
    )

    return {
        "Servidores": int(len(df_univ)),
        "Mediana Docentes": med_doc,
        "Mediana Técnico-Adm": med_tec,
        "Razão Doc/Téc": razao_dt,
        "Gini Geral": calcular_gini(df_univ[col_salario]),
        "Gini Docentes": calcular_gini(df_doc[col_salario]) if not df_doc.empty else float("nan"),
        "Gini Técnico-Adm": calcular_gini(df_tec[col_salario]) if not df_tec.empty else float("nan"),
        "Razão P90/P10": razao_p90_p10,
    }


def filtrar_por_vinculo(
    df: pd.DataFrame, vinculo_opcao: str, incluir_unicamp_consolidada: bool
) -> pd.DataFrame:
    """Aplica o filtro de vínculo respeitando a ausência da coluna detalhada na Unicamp."""
    if vinculo_opcao == "Todos (Ativos + Aposentados)":
        return df.copy()

    alvo = "Ativo" if vinculo_opcao == "Apenas Ativos" else "Aposentado"
    mask = df["vinculo"] == alvo
    if incluir_unicamp_consolidada:
        mask = mask | (df["universidade"] == "Unicamp")
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Carregamento e configuração da página
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Carregando base salarial CRUESP anonimizada...")
def carregar_dados() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(
            f"Base consolidada não encontrada em `{DATA_PATH}`. "
            "Execute `python scripts/build_dataset.py` antes de iniciar o painel."
        )
        st.stop()
    return pd.read_parquet(DATA_PATH)


st.set_page_config(
    page_title="Desigualdade Salarial — USP, Unicamp e Unesp",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetricLabel"] p {
        font-weight: 600;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Renderização das abas
# ---------------------------------------------------------------------------

def render_aba_comparativo(
    df_base: pd.DataFrame,
    col_salario: str,
    label_salario: str,
    vinculo_opcao: str,
    incluir_unicamp_consolidada: bool,
) -> None:
    """Renderiza a Aba 1: Comparativo USP × Unicamp × Unesp."""
    disponiveis = [u for u in UNIVERSIDADES_ORDEM if u in df_base["universidade"].unique()]
    univs_sel = st.multiselect(
        "Universidades na comparação",
        options=disponiveis,
        default=disponiveis,
        help="Selecione duas ou três universidades para comparar lado a lado.",
    )
    if not univs_sel:
        st.warning("Selecione ao menos uma universidade para visualizar o comparativo.")
        return

    df_comp = df_base[df_base["universidade"].isin(univs_sel)].copy()
    if df_comp.empty:
        st.warning("Nenhum servidor encontrado para os filtros selecionados.")
        return

    if vinculo_opcao != "Todos (Ativos + Aposentados)" and incluir_unicamp_consolidada and "Unicamp" in univs_sel:
        st.info(
            "Nota metodológica: a base pública da **Unicamp** não distingue ativos de aposentados; "
            "por isso ela aparece como base consolidada neste recorte (desmarque a opção na barra lateral "
            "para comparar estritamente **USP × Unesp**)."
        )

    # -----------------------------------------------------------------------
    # Quadro-resumo comparativo (cards + tabela)
    # -----------------------------------------------------------------------
    st.subheader("Quadro-Resumo Comparativo")
    resumos = []
    cols_cards = st.columns(len(univs_sel))
    for col_ui, univ in zip(cols_cards, univs_sel):
        df_u = df_comp[df_comp["universidade"] == univ]
        stats = resumir_universidade(df_u, col_salario)
        stats["Universidade"] = univ
        resumos.append(stats)

        with col_ui:
            cor = UNIVERSIDADES_CORES.get(univ, "#1E293B")
            st.markdown(
                f"<div style='border-left: 4px solid {cor}; padding-left: 0.65rem; margin-bottom: 0.4rem;'>"
                f"<strong style='font-size: 1.1rem;'>{univ}</strong> "
                f"<span style='color: #64748B;'>({fmt_int(stats['Servidores'])} servidores)</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            c_a, c_b = st.columns(2)
            c_a.metric("Gini Geral", fmt_num(stats["Gini Geral"], 3))
            c_b.metric(
                "Razão Doc/Téc",
                f"{fmt_num(stats['Razão Doc/Téc'], 2)}x" if pd.notna(stats["Razão Doc/Téc"]) else "—",
            )
            c_c, c_d = st.columns(2)
            c_c.metric("Mediana Docentes", fmt_brl(stats["Mediana Docentes"]))
            c_d.metric("Mediana Técnico-Adm", fmt_brl(stats["Mediana Técnico-Adm"]))

    df_resumo = pd.DataFrame(resumos)[
        [
            "Universidade",
            "Servidores",
            "Mediana Docentes",
            "Mediana Técnico-Adm",
            "Razão Doc/Téc",
            "Gini Geral",
            "Gini Docentes",
            "Gini Técnico-Adm",
            "Razão P90/P10",
        ]
    ]
    st.dataframe(
        df_resumo,
        width="stretch",
        hide_index=True,
        column_config={
            "Servidores": st.column_config.NumberColumn("Servidores", format="%d"),
            "Mediana Docentes": st.column_config.NumberColumn("Mediana Docentes", format="R$ %.2f"),
            "Mediana Técnico-Adm": st.column_config.NumberColumn("Mediana Técnico-Adm", format="R$ %.2f"),
            "Razão Doc/Téc": st.column_config.NumberColumn("Razão Doc/Téc", format="%.2fx"),
            "Gini Geral": st.column_config.NumberColumn("Gini Geral", format="%.3f"),
            "Gini Docentes": st.column_config.NumberColumn("Gini Docentes", format="%.3f"),
            "Gini Técnico-Adm": st.column_config.NumberColumn("Gini Técnico-Adm", format="%.3f"),
            "Razão P90/P10": st.column_config.NumberColumn("Razão P90/P10", format="%.2fx"),
        },
    )

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 1: Curvas de Lorenz Sobrepostas
    # -----------------------------------------------------------------------
    st.subheader("1. Curvas de Lorenz Sobrepostas — Concentração Salarial")
    recorte_lorenz = st.radio(
        "Recorte de carreira para a Curva de Lorenz",
        options=["Geral", "Docentes", "Técnico-Administrativo"],
        horizontal=True,
        key="lorenz_recorte_comparativo",
    )

    if recorte_lorenz == "Docentes":
        df_lor = df_comp[df_comp["carreira"] == CARREIRA_DOCENTE]
    elif recorte_lorenz == "Técnico-Administrativo":
        df_lor = df_comp[df_comp["carreira"] == CARREIRA_TECNICO]
    else:
        df_lor = df_comp

    fig_lorenz = go.Figure()
    fig_lorenz.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Igualdade Perfeita (Gini = 0,000)",
            line=dict(color=COLOR_IGUALDADE, width=2, dash="dot"),
            hovertemplate="Igualdade perfeita: %{x:.1f}% dos servidores = %{y:.1f}% da massa salarial<extra></extra>",
        )
    )

    concentracao_cards = []
    for univ in univs_sel:
        s_u = df_lor.loc[df_lor["universidade"] == univ, col_salario]
        x_pct, y_pct = calcular_curva_lorenz(s_u)
        if x_pct.size == 0:
            continue
        g_u = calcular_gini(s_u)
        base_50 = float(np.interp(50.0, x_pct, y_pct))
        topo_10 = 100.0 - float(np.interp(90.0, x_pct, y_pct))
        concentracao_cards.append((univ, base_50, topo_10, g_u))

        fig_lorenz.add_trace(
            go.Scatter(
                x=x_pct,
                y=y_pct,
                mode="lines",
                name=f"{univ} (Gini = {fmt_num(g_u, 3)})",
                line=dict(color=UNIVERSIDADES_CORES.get(univ, "#1E293B"), width=2.8),
                hovertemplate=(
                    f"<b>{univ} — {recorte_lorenz}</b><br>"
                    "%{x:.1f}% dos servidores (menores salários)<br>"
                    "concentram <b>%{y:.1f}%</b> da massa salarial"
                    "<extra></extra>"
                ),
            )
        )

    fig_lorenz.update_layout(
        xaxis=dict(
            title="% Acumulada de Servidores (ordenados do menor ao maior salário)",
            range=[0, 100],
            ticksuffix="%",
            dtick=10,
        ),
        yaxis=dict(
            title="% Acumulada da Massa Salarial",
            range=[0, 100],
            ticksuffix="%",
            dtick=10,
        ),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=10),
        height=460,
    )
    st.plotly_chart(fig_lorenz, width="stretch")

    if concentracao_cards:
        c_conc = st.columns(len(concentracao_cards))
        for col_c, (univ, b50, t10, _g) in zip(c_conc, concentracao_cards):
            col_c.info(
                f"**{univ} ({recorte_lorenz}):** os **50% menores** recebem **{fmt_num(b50, 1)}%** "
                f"da massa salarial; os **10% maiores** concentram **{fmt_num(t10, 1)}%**."
            )

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 2: Distribuição Salarial e Gini Interno por Carreira
    # -----------------------------------------------------------------------
    st.subheader("2. Distribuição Salarial e Gini Interno por Carreira")
    st.caption(f"Métrica ativa: {label_salario}")

    col_box_cmp, col_gini_cmp = st.columns([1.45, 1], gap="large")
    with col_box_cmp:
        fig_box = px.box(
            df_comp,
            x="carreira",
            y=col_salario,
            color="universidade",
            color_discrete_map=UNIVERSIDADES_CORES,
            category_orders={
                "carreira": [CARREIRA_DOCENTE, CARREIRA_TECNICO],
                "universidade": univs_sel,
            },
            points="outliers",
            hover_data={"cargo": True, "unidade": True, col_salario: ":,.2f"},
            labels={
                "carreira": "Carreira",
                col_salario: "Remuneração Mensal (R$)",
                "universidade": "Universidade",
                "cargo": "Cargo",
                "unidade": "Unidade",
            },
            title="Distribuição Salarial por Carreira e Universidade",
        )
        fig_box.update_traces(boxmean=True, marker=dict(opacity=0.35, size=4))
        fig_box.update_layout(
            yaxis=dict(tickprefix="R$ ", separatethousands=True),
            xaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=55, b=10),
            height=440,
        )
        st.plotly_chart(fig_box, width="stretch")

    with col_gini_cmp:
        df_gini_melt = df_resumo.melt(
            id_vars="Universidade",
            value_vars=["Gini Geral", "Gini Docentes", "Gini Técnico-Adm"],
            var_name="Indicador",
            value_name="Gini",
        )
        df_gini_melt["Gini_Label"] = df_gini_melt["Gini"].map(lambda v: fmt_num(v, 3))
        fig_gini_bar = px.bar(
            df_gini_melt,
            x="Indicador",
            y="Gini",
            color="Universidade",
            barmode="group",
            color_discrete_map=UNIVERSIDADES_CORES,
            category_orders={"Universidade": univs_sel},
            text="Gini_Label",
            labels={"Gini": "Índice de Gini (0 a 1)", "Indicador": ""},
            title="Comparação do Índice de Gini",
        )
        max_g = float(df_gini_melt["Gini"].max()) if not df_gini_melt["Gini"].isna().all() else 0.5
        fig_gini_bar.update_traces(textposition="outside", cliponaxis=False)
        fig_gini_bar.update_layout(
            yaxis=dict(range=[0, min(1.0, max_g * 1.25)]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=55, b=10),
            height=440,
        )
        st.plotly_chart(fig_gini_bar, width="stretch")

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 3: Carreira Técnico-Administrativa por Escolaridade
    # -----------------------------------------------------------------------
    st.subheader("3. Carreira Técnico-Administrativa por Nível de Escolaridade")
    st.markdown(
        "Comparação das faixas **Fundamental / Operacional**, **Médio / Técnico** e **Superior** "
        "entre as universidades."
    )

    df_tec_comp = df_comp[df_comp["carreira"] == CARREIRA_TECNICO]
    if df_tec_comp.empty:
        st.info("Não há servidores Técnico-Administrativos neste recorte.")
        return

    linhas_nivel = []
    for univ in univs_sel:
        df_u_tec = df_tec_comp[df_tec_comp["universidade"] == univ]
        for nivel in NIVEL_ORDEM:
            s_niv = df_u_tec.loc[df_u_tec["nivel_tecnico"] == nivel, col_salario]
            if s_niv.empty:
                continue
            linhas_nivel.append(
                {
                    "Universidade": univ,
                    "Nível": nivel,
                    "Servidores": int(s_niv.size),
                    "Mediana": float(s_niv.median()),
                    "Média": float(s_niv.mean()),
                    "P10": float(s_niv.quantile(0.10)),
                    "P90": float(s_niv.quantile(0.90)),
                    "Gini": calcular_gini(s_niv),
                }
            )

    if not linhas_nivel:
        st.info("Sem dados classificados por nível técnico-administrativo neste recorte.")
        return

    df_nivel_resumo = pd.DataFrame(linhas_nivel)
    df_nivel_plot = df_nivel_resumo[df_nivel_resumo["Nível"].isin(NIVEL_PRINCIPAIS)].copy()
    df_nivel_plot["Mediana_Label"] = df_nivel_plot["Mediana"].map(fmt_brl)

    fig_niv = px.bar(
        df_nivel_plot,
        x="Nível",
        y="Mediana",
        color="Universidade",
        barmode="group",
        color_discrete_map=UNIVERSIDADES_CORES,
        category_orders={"Nível": NIVEL_PRINCIPAIS, "Universidade": univs_sel},
        text="Mediana_Label",
        hover_data={"Servidores": True, "Média": ":,.2f", "Gini": ":.3f", "Mediana_Label": False},
        labels={"Mediana": "Mediana Salarial (R$)", "Nível": ""},
        title="Mediana Salarial Técnico-Administrativa por Nível",
    )
    max_med_niv = float(df_nivel_plot["Mediana"].max()) if not df_nivel_plot.empty else 1.0
    fig_niv.update_traces(textposition="outside", cliponaxis=False)
    fig_niv.update_layout(
        yaxis=dict(tickprefix="R$ ", separatethousands=True, range=[0, max_med_niv * 1.22]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=55, b=10),
        height=420,
    )
    st.plotly_chart(fig_niv, width="stretch")

    st.dataframe(
        df_nivel_resumo,
        width="stretch",
        hide_index=True,
        column_config={
            "Servidores": st.column_config.NumberColumn("Servidores", format="%d"),
            "Mediana": st.column_config.NumberColumn("Mediana", format="R$ %.2f"),
            "Média": st.column_config.NumberColumn("Média", format="R$ %.2f"),
            "P10": st.column_config.NumberColumn("P10", format="R$ %.2f"),
            "P90": st.column_config.NumberColumn("P90", format="R$ %.2f"),
            "Gini": st.column_config.NumberColumn("Gini", format="%.3f"),
        },
    )


def render_aba_raiox(
    df_base: pd.DataFrame,
    col_salario: str,
    label_salario: str,
    vinculo_opcao: str,
) -> None:
    """Renderiza a Aba 2: Raio-X aprofundado por Universidade e Unidade/Instituto."""
    disponiveis = [u for u in UNIVERSIDADES_ORDEM if u in df_base["universidade"].unique()]
    if not disponiveis:
        st.warning("Nenhuma universidade disponível para o filtro atual.")
        return

    default_idx = disponiveis.index("Unicamp") if "Unicamp" in disponiveis else 0
    col_sel_u, col_sel_unid = st.columns([1, 2])
    with col_sel_u:
        univ_sel = st.selectbox(
            "Universidade",
            options=disponiveis,
            index=default_idx,
            key="raiox_universidade",
        )

    df_univ = df_base[df_base["universidade"] == univ_sel].copy()
    tem_unidades_reais = univ_sel != "Unesp"

    with col_sel_unid:
        if tem_unidades_reais:
            unidades_ordenadas = sorted(df_univ["unidade"].dropna().unique().tolist())
            unidade_sel = st.selectbox(
                "Unidade / Instituto",
                options=["Todas as Unidades"] + unidades_ordenadas,
                index=0,
                key="raiox_unidade",
            )
        else:
            unidade_sel = "Todas as Unidades"
            st.info(
                "O arquivo público do SIC Unesp não traz coluna de campus/unidade; "
                "exibindo os dados consolidados de toda a Unesp."
            )

    if univ_sel == "Unicamp" and vinculo_opcao != "Todos (Ativos + Aposentados)":
        st.caption(
            "ℹ️ A base pública da Unicamp não separa ativos de aposentados; exibindo todos os vínculos consolidados."
        )

    df_escopo_unidades = df_univ.copy()
    df_filtrado = (
        df_univ[df_univ["unidade"] == unidade_sel].copy()
        if (tem_unidades_reais and unidade_sel != "Todas as Unidades")
        else df_univ
    )

    if df_filtrado.empty:
        st.warning("Nenhum servidor encontrado para os filtros selecionados.")
        return

    subtitulo_unidade = (
        f"{univ_sel} — Visão Geral"
        if unidade_sel == "Todas as Unidades"
        else f"{univ_sel} — {unidade_sel}"
    )
    st.caption(f"{subtitulo_unidade} • {fmt_int(len(df_filtrado))} servidores • {label_salario}")

    df_doc = df_filtrado[df_filtrado["carreira"] == CARREIRA_DOCENTE]
    df_tec = df_filtrado[df_filtrado["carreira"] == CARREIRA_TECNICO]

    mediana_doc = float(df_doc[col_salario].median()) if not df_doc.empty else float("nan")
    mediana_tec = float(df_tec[col_salario].median()) if not df_tec.empty else float("nan")
    razao_doc_tec = (
        mediana_doc / mediana_tec
        if (pd.notna(mediana_doc) and pd.notna(mediana_tec) and mediana_tec > 0)
        else float("nan")
    )
    gini_geral = calcular_gini(df_filtrado[col_salario])

    # 4 KPIs no topo
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            label="Mediana Salarial — Docentes",
            value=fmt_brl(mediana_doc),
            delta=f"{fmt_int(len(df_doc))} servidores",
            delta_color="off",
        )
    with k2:
        st.metric(
            label="Mediana Salarial — Técnico-Adm",
            value=fmt_brl(mediana_tec),
            delta=f"{fmt_int(len(df_tec))} servidores",
            delta_color="off",
        )
    with k3:
        st.metric(
            label="Razão Docente / Técnico",
            value=f"{fmt_num(razao_doc_tec, 2)}x" if pd.notna(razao_doc_tec) else "—",
            help="Quantas vezes a mediana salarial docente supera a mediana dos Técnico-Administrativos no recorte.",
        )
    with k4:
        st.metric(
            label="Índice de Gini Geral",
            value=fmt_num(gini_geral, 3),
            help=(
                "O Índice de Gini varia de 0 a 1: "
                "0 indica igualdade perfeita (todos recebem exatamente o mesmo valor) "
                "e 1 indica desigualdade máxima (um único servidor concentra toda a massa salarial)."
            ),
        )

    st.divider()

    # Seção 1: Docentes vs. Técnico-Administrativos
    st.subheader(f"1. Docentes vs. Técnico-Administrativos ({univ_sel})")
    gini_doc = calcular_gini(df_doc[col_salario]) if not df_doc.empty else float("nan")
    gini_tec = calcular_gini(df_tec[col_salario]) if not df_tec.empty else float("nan")

    col_box, col_gini = st.columns([3, 1.2], gap="large")
    with col_box:
        fig_box = px.box(
            df_filtrado,
            x="carreira",
            y=col_salario,
            color="carreira",
            color_discrete_map={
                CARREIRA_DOCENTE: COLOR_DOCENTE,
                CARREIRA_TECNICO: COLOR_TECNICO,
            },
            points="outliers",
            category_orders={"carreira": [CARREIRA_DOCENTE, CARREIRA_TECNICO]},
            hover_data={"cargo": True, "unidade": True, "carreira": False, col_salario: ":,.2f"},
            labels={
                "carreira": "Carreira",
                col_salario: "Remuneração Mensal (R$)",
                "cargo": "Cargo",
                "unidade": "Unidade",
            },
        )
        fig_box.update_traces(boxmean=True, marker=dict(opacity=0.45, size=5))
        fig_box.update_layout(
            showlegend=False,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(tickprefix="R$ ", separatethousands=True),
            xaxis_title="",
            height=420,
        )
        st.plotly_chart(fig_box, width="stretch")

    with col_gini:
        st.markdown("#### Gini Interno por Carreira")
        st.metric(
            label="Gini — Docentes",
            value=fmt_num(gini_doc, 3),
            delta=f"Média: {fmt_brl(df_doc[col_salario].mean())}" if not df_doc.empty else "Sem dados",
            delta_color="off",
        )
        st.metric(
            label="Gini — Técnico-Adm",
            value=fmt_num(gini_tec, 3),
            delta=f"Média: {fmt_brl(df_tec[col_salario].mean())}" if not df_tec.empty else "Sem dados",
            delta_color="off",
        )
        if pd.notna(gini_doc) and pd.notna(gini_tec):
            maior_grupo = (
                "carreira Técnico-Administrativa" if gini_tec > gini_doc else "carreira Docente"
            )
            st.caption(
                f"Neste recorte, a desigualdade interna é maior na **{maior_grupo}**. "
                "A linha tracejada em cada caixa do boxplot indica a média."
            )

    st.divider()

    # Seção 2: Curva de Lorenz
    st.subheader(f"2. Curva de Lorenz — Concentração Salarial ({univ_sel})")
    fig_lorenz = go.Figure()
    fig_lorenz.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            name="Igualdade Perfeita (Gini = 0,000)",
            line=dict(color=COLOR_IGUALDADE, width=2, dash="dot"),
            hovertemplate="Igualdade perfeita: %{x:.1f}% dos servidores = %{y:.1f}% da massa salarial<extra></extra>",
        )
    )

    curvas = [
        ("Geral (Recorte Atual)", df_filtrado[col_salario], COLOR_GERAL, 3.0),
        ("Docentes", df_doc[col_salario], COLOR_DOCENTE, 2.4),
        ("Técnico-Administrativos", df_tec[col_salario], COLOR_TECNICO, 2.4),
    ]
    resumo_lor: dict[str, tuple[float, float]] = {}
    for nome_c, serie, cor, largura in curvas:
        x_pct, y_pct = calcular_curva_lorenz(serie)
        if x_pct.size == 0:
            continue
        g_c = calcular_gini(serie)
        resumo_lor[nome_c] = (
            float(np.interp(50.0, x_pct, y_pct)),
            100.0 - float(np.interp(90.0, x_pct, y_pct)),
        )
        fig_lorenz.add_trace(
            go.Scatter(
                x=x_pct,
                y=y_pct,
                mode="lines",
                name=f"{nome_c} (Gini = {fmt_num(g_c, 3)})",
                line=dict(color=cor, width=largura),
                hovertemplate=(
                    f"<b>{nome_c}</b><br>"
                    "%{x:.1f}% dos servidores (menores salários)<br>"
                    "concentram <b>%{y:.1f}%</b> da massa salarial"
                    "<extra></extra>"
                ),
            )
        )

    fig_lorenz.update_layout(
        xaxis=dict(
            title="% Acumulada de Servidores (ordenados do menor ao maior salário)",
            range=[0, 100],
            ticksuffix="%",
            dtick=10,
        ),
        yaxis=dict(
            title="% Acumulada da Massa Salarial",
            range=[0, 100],
            ticksuffix="%",
            dtick=10,
        ),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=10),
        height=460,
    )
    st.plotly_chart(fig_lorenz, width="stretch")

    if "Geral (Recorte Atual)" in resumo_lor:
        b50, t10 = resumo_lor["Geral (Recorte Atual)"]
        c_l1, c_l2 = st.columns(2)
        c_l1.info(
            f"**50% de menor remuneração** no recorte concentram **{fmt_num(b50, 1)}%** da massa salarial."
        )
        c_l2.info(
            f"**10% de maior remuneração** no recorte concentram **{fmt_num(t10, 1)}%** da massa salarial."
        )

    st.divider()

    # Seção 3: Desigualdade Interna Técnico-Administrativa por Nível
    st.subheader(f"3. Desigualdade Interna Técnico-Administrativa ({univ_sel})")
    if df_tec.empty:
        st.info("Não há servidores Técnico-Administrativos neste recorte.")
    else:
        niveis_presentes = [n for n in NIVEL_ORDEM if n in df_tec["nivel_tecnico"].dropna().unique()]
        linhas_niv = []
        for nivel in niveis_presentes:
            s_niv = df_tec.loc[df_tec["nivel_tecnico"] == nivel, col_salario]
            linhas_niv.append(
                {
                    "Nível": nivel,
                    "Servidores": int(s_niv.size),
                    "Mediana": float(s_niv.median()),
                    "Média": float(s_niv.mean()),
                    "P10": float(s_niv.quantile(0.10)),
                    "P90": float(s_niv.quantile(0.90)),
                    "Gini": calcular_gini(s_niv),
                }
            )
        df_niv_res = pd.DataFrame(linhas_niv)
        df_plot_niv = df_niv_res.copy()
        df_plot_niv["Mediana_Label"] = df_plot_niv["Mediana"].map(fmt_brl)

        fig_niv = px.bar(
            df_plot_niv,
            x="Mediana",
            y="Nível",
            orientation="h",
            color="Nível",
            color_discrete_map=NIVEL_CORES,
            text="Mediana_Label",
            category_orders={"Nível": list(reversed(niveis_presentes))},
            hover_data={"Nível": False, "Servidores": True, "Média": ":,.2f", "Gini": ":.3f", "Mediana_Label": False},
            labels={"Mediana": "Mediana Salarial (R$)", "Nível": ""},
        )
        max_med = float(df_plot_niv["Mediana"].max()) if not df_plot_niv.empty else 1.0
        fig_niv.update_traces(textposition="outside", cliponaxis=False)
        fig_niv.update_layout(
            showlegend=False,
            xaxis=dict(tickprefix="R$ ", separatethousands=True, range=[0, max_med * 1.22]),
            margin=dict(l=10, r=20, t=15, b=10),
            height=300,
        )
        st.plotly_chart(fig_niv, width="stretch")

        st.dataframe(
            df_niv_res,
            width="stretch",
            hide_index=True,
            column_config={
                "Servidores": st.column_config.NumberColumn("Servidores", format="%d"),
                "Mediana": st.column_config.NumberColumn("Mediana", format="R$ %.2f"),
                "Média": st.column_config.NumberColumn("Média", format="R$ %.2f"),
                "P10": st.column_config.NumberColumn("P10", format="R$ %.2f"),
                "P90": st.column_config.NumberColumn("P90", format="R$ %.2f"),
                "Gini": st.column_config.NumberColumn("Gini", format="%.3f"),
            },
        )

    st.divider()

    # Seção 4: Ranking de Desigualdade por Unidade/Instituto
    st.subheader(f"4. Ranking de Desigualdade por Unidade / Instituto ({univ_sel})")
    if not tem_unidades_reais:
        st.info(
            "A base pública do SIC Unesp não inclui a coluna de Unidade/Campus, "
            "não sendo possível ranquear unidades internas para a Unesp."
        )
    elif unidade_sel != "Todas as Unidades":
        st.info(
            "Selecione **\"Todas as Unidades\"** acima para visualizar o ranking comparativo "
            f"de Índice de Gini entre todas as unidades da **{univ_sel}**."
        )
    else:
        st.markdown(
            "Unidades e institutos ordenados pelo **Índice de Gini** "
            "(considerando apenas unidades com **pelo menos 15 servidores** para evitar distorção estatística)."
        )
        linhas_unid = []
        for unidade, grp in df_escopo_unidades.groupby("unidade"):
            n_srv = len(grp)
            if n_srv < 15:
                continue
            s_val = grp[col_salario]
            p10 = float(s_val.quantile(0.10))
            p90 = float(s_val.quantile(0.90))
            pct_doc = float((grp["carreira"] == CARREIRA_DOCENTE).mean() * 100.0)
            linhas_unid.append(
                {
                    "Unidade / Instituto": unidade,
                    "Servidores": n_srv,
                    "Índice de Gini": calcular_gini(s_val),
                    "Mediana Salarial": float(s_val.median()),
                    "Razão P90/P10": p90 / p10 if p10 > 0 else float("nan"),
                    "% Docentes": pct_doc,
                }
            )

        if not linhas_unid:
            st.warning("Nenhuma unidade com pelo menos 15 servidores neste recorte.")
        else:
            df_rank = (
                pd.DataFrame(linhas_unid)
                .sort_values("Índice de Gini", ascending=False)
                .reset_index(drop=True)
            )
            df_rank.insert(0, "#", np.arange(1, len(df_rank) + 1))

            altura_chart = max(460, min(1400, len(df_rank) * 24))
            fig_rank = px.bar(
                df_rank.sort_values("Índice de Gini", ascending=True),
                x="Índice de Gini",
                y="Unidade / Instituto",
                orientation="h",
                color="Índice de Gini",
                color_continuous_scale="RdYlBu_r",
                text=df_rank.sort_values("Índice de Gini", ascending=True)["Índice de Gini"].map(
                    lambda v: fmt_num(v, 3)
                ),
                hover_data={
                    "Servidores": True,
                    "Mediana Salarial": ":,.2f",
                    "Razão P90/P10": ":.2f",
                    "% Docentes": ":.1f",
                    "Índice de Gini": ":.4f",
                },
            )
            max_g = float(df_rank["Índice de Gini"].max())
            fig_rank.update_traces(textposition="outside", cliponaxis=False)
            fig_rank.update_layout(
                coloraxis_showscale=False,
                xaxis=dict(title="Índice de Gini (0 a 1)", range=[0, min(1.0, max_g * 1.18)]),
                yaxis=dict(title=""),
                margin=dict(l=10, r=25, t=15, b=10),
                height=altura_chart,
            )
            st.plotly_chart(fig_rank, width="stretch")

            with st.expander("Ver tabela completa do ranking por unidade", expanded=True):
                st.dataframe(
                    df_rank,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "#": st.column_config.NumberColumn("#", format="%d", width="small"),
                        "Unidade / Instituto": st.column_config.TextColumn("Unidade / Instituto", width="large"),
                        "Servidores": st.column_config.NumberColumn("Servidores", format="%d"),
                        "Índice de Gini": st.column_config.NumberColumn("Índice de Gini", format="%.3f"),
                        "Mediana Salarial": st.column_config.NumberColumn("Mediana Salarial", format="R$ %.2f"),
                        "Razão P90/P10": st.column_config.NumberColumn("Razão P90/P10", format="%.2fx"),
                        "% Docentes": st.column_config.NumberColumn("% Docentes", format="%.1f%%"),
                    },
                )


# ---------------------------------------------------------------------------
# Ponto de entrada principal
# ---------------------------------------------------------------------------

def main() -> None:
    df_completo = carregar_dados()

    with st.sidebar:
        st.header("Filtros e Controles")

        incluir_eventuais = st.toggle(
            "Incluir verbas eventuais/indenizações",
            value=False,
            help=(
                "Desativado (padrão): usa a remuneração mensal recorrente "
                "(já deduzido o redutor constitucional), excluindo férias, "
                "13º, abonos e parcelas eventuais. Ativado: usa a remuneração bruta total."
            ),
        )
        col_salario = "salario_bruto" if incluir_eventuais else "salario_recorrente"
        label_salario = (
            "Remuneração Bruta Total (com eventuais/indenizações)"
            if incluir_eventuais
            else "Remuneração Recorrente (sem eventuais/indenizações)"
        )

        vinculo_opcao = st.radio(
            "Vínculo",
            options=[
                "Todos (Ativos + Aposentados)",
                "Apenas Ativos",
                "Apenas Aposentados",
            ],
            index=0,
        )

        incluir_unicamp_consolidada = True
        if vinculo_opcao != "Todos (Ativos + Aposentados)":
            st.warning(
                "A base pública da **Unicamp** não possui coluna separando Ativos de Aposentados."
            )
            incluir_unicamp_consolidada = st.checkbox(
                "Incluir Unicamp (base consolidada) na comparação",
                value=True,
            )

        st.divider()
        st.caption(
            f"**Competência:** Nov/2026 (USP, Unicamp e Unesp)\n\n"
            f"**Métrica ativa:** {label_salario}\n\n"
            "**Privacidade:** Base 100% anonimizada (sem Nome, Matrícula ou CPF). "
            "Registros com remuneração zerada foram removidos no ETL."
        )

    df_filtrado = filtrar_por_vinculo(
        df_completo, vinculo_opcao, incluir_unicamp_consolidada
    )

    st.title("Desigualdade Salarial nas Estaduais Paulistas (CRUESP)")
    st.caption(
        f"Comparativo USP, Unicamp e Unesp • Competência Nov/2026 • "
        f"{fmt_int(len(df_filtrado))} registros no recorte • {label_salario}"
    )

    aba_cmp, aba_raiox = st.tabs(
        ["Comparativo USP × Unicamp × Unesp", "Raio-X por Universidade"]
    )

    with aba_cmp:
        render_aba_comparativo(
            df_filtrado,
            col_salario=col_salario,
            label_salario=label_salario,
            vinculo_opcao=vinculo_opcao,
            incluir_unicamp_consolidada=incluir_unicamp_consolidada,
        )

    with aba_raiox:
        render_aba_raiox(
            df_filtrado,
            col_salario=col_salario,
            label_salario=label_salario,
            vinculo_opcao=vinculo_opcao,
        )


if __name__ == "__main__":
    main()
