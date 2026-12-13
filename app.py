"""Painel interativo de análise da desigualdade salarial na Unicamp.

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

DATA_PATH = Path(__file__).resolve().parent / "data" / "processed" / "salarios_limpos.parquet"

CARREIRA_DOCENTE = "Docente"
CARREIRA_PAEPE = "Técnico-Administrativo (PAEPE)"

COLOR_DOCENTE = "#B91C1C"   # Vermelho institucional (inspiração Unicamp)
COLOR_PAEPE = "#0F766E"     # Verde-petróleo contrastante
COLOR_GERAL = "#1E293B"     # Ardósia escuro
COLOR_IGUALDADE = "#94A3B8" # Cinza neutro

NIVEL_PAEPE_ORDEM = [
    "Nível Fundamental / Operacional",
    "Nível Médio / Técnico",
    "Nível Superior",
    "Outros Níveis PAEPE",
]

NIVEL_PAEPE_CORES = {
    "Nível Fundamental / Operacional": "#64748B",
    "Nível Médio / Técnico": "#0284C7",
    "Nível Superior": "#0F766E",
    "Outros Níveis PAEPE": "#D97706",
}


# ---------------------------------------------------------------------------
# Funções estatísticas e de formatação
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
    """Calcula os pontos percentuais da Curva de Lorenz.

    Retorna ``(pct_servidores, pct_massa_salarial)`` em escala 0..100,
    interpolados em uma grade regular de ``n_pontos`` (ex.: passo de 0,5%)
    para tooltips interativos precisos e desempenho fluido no Plotly.
    """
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


# ---------------------------------------------------------------------------
# Carregamento da base anonimizada
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Carregando base salarial anonimizada...")
def carregar_dados() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(
            f"Base processada não encontrada em `{DATA_PATH}`. "
            "Execute `python scripts/etl_unicamp.py` antes de iniciar o painel."
        )
        st.stop()
    return pd.read_parquet(DATA_PATH)


# ---------------------------------------------------------------------------
# Configuração da página e estilos leves
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Desigualdade Salarial na Unicamp",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1rem;
    }
    div[data-testid="stMetricLabel"] p {
        font-weight: 600;
        color: #334155;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    df_completo = carregar_dados()

    # -----------------------------------------------------------------------
    # Barra lateral de controles
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Filtros e Controles")

        incluir_eventuais = st.toggle(
            "Incluir verbas eventuais/indenizações",
            value=False,
            help=(
                "Desativado (padrão): usa a remuneração mensal recorrente "
                "(já deduzido o redutor do teto constitucional), excluindo "
                "férias, 13º, abonos e pagamentos eventuais. "
                "Ativado: usa a remuneração bruta total do mês."
            ),
        )

        col_salario = "salario_bruto" if incluir_eventuais else "salario_recorrente"
        label_salario = (
            "Remuneração Bruta Total (com eventuais/indenizações)"
            if incluir_eventuais
            else "Remuneração Recorrente (sem eventuais/indenizações)"
        )

        unidades_ordenadas = sorted(df_completo["unidade"].dropna().unique().tolist())
        unidade_sel = st.selectbox(
            "Unidade / Instituto",
            options=["Todas as Unidades"] + unidades_ordenadas,
            index=0,
        )

        # Filtro de Vínculo (Ativos vs. Aposentados), caso a coluna exista no CSV
        vinculo_sel: list[str] | None = None
        if "vinculo" in df_completo.columns and df_completo["vinculo"].notna().any():
            vinculos_disp = sorted(df_completo["vinculo"].dropna().unique().tolist())
            vinculo_sel = st.multiselect(
                "Vínculo",
                options=vinculos_disp,
                default=vinculos_disp,
            )
        else:
            st.caption(
                "ℹ️ A base pública atual da Unicamp não traz uma coluna separada "
                "de Vínculo (Ativos vs. Aposentados)."
            )

        st.divider()
        st.caption(
            f"**Métrica ativa:** {label_salario}\n\n"
            "**Privacidade:** Base 100% anonimizada (sem Nome, Matrícula ou CPF). "
            "Registros com remuneração zerada foram removidos no ETL."
        )

    # Aplica filtros
    df_filtrado = df_completo.copy()
    if vinculo_sel is not None:
        df_filtrado = df_filtrado[df_filtrado["vinculo"].isin(vinculo_sel)]

    df_escopo_unidades = df_filtrado.copy()  # Base para o ranking geral (Seção 4)
    if unidade_sel != "Todas as Unidades":
        df_filtrado = df_filtrado[df_filtrado["unidade"] == unidade_sel]

    # -----------------------------------------------------------------------
    # Cabeçalho
    # -----------------------------------------------------------------------
    st.title("Desigualdade Salarial na Unicamp")
    subtitulo_unidade = (
        "Visão geral da Universidade"
        if unidade_sel == "Todas as Unidades"
        else f"Recorte: {unidade_sel}"
    )
    st.caption(
        f"{subtitulo_unidade} • {fmt_int(len(df_filtrado))} servidores analisados • "
        f"{label_salario}"
    )

    if df_filtrado.empty:
        st.warning("Nenhum servidor encontrado para os filtros selecionados.")
        return

    df_doc = df_filtrado[df_filtrado["carreira"] == CARREIRA_DOCENTE]
    df_paepe = df_filtrado[df_filtrado["carreira"] == CARREIRA_PAEPE]

    mediana_doc = float(df_doc[col_salario].median()) if not df_doc.empty else float("nan")
    mediana_paepe = float(df_paepe[col_salario].median()) if not df_paepe.empty else float("nan")
    razao_doc_paepe = (
        mediana_doc / mediana_paepe
        if (pd.notna(mediana_doc) and pd.notna(mediana_paepe) and mediana_paepe > 0)
        else float("nan")
    )
    gini_geral = calcular_gini(df_filtrado[col_salario])

    # -----------------------------------------------------------------------
    # 4 KPIs principais no topo
    # -----------------------------------------------------------------------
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
            value=fmt_brl(mediana_paepe),
            delta=f"{fmt_int(len(df_paepe))} servidores",
            delta_color="off",
        )
    with k3:
        st.metric(
            label="Razão Docente / Técnico",
            value=f"{fmt_num(razao_doc_paepe, 2)}x" if pd.notna(razao_doc_paepe) else "—",
            help="Quantas vezes a mediana salarial docente supera a mediana dos servidores Técnico-Administrativos (PAEPE) no recorte selecionado.",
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

    # -----------------------------------------------------------------------
    # Seção 1: Docentes vs. Técnico-Administrativos
    # -----------------------------------------------------------------------
    st.subheader("1. Docentes vs. Técnico-Administrativos (PAEPE)")
    st.markdown(
        "Comparação da dispersão salarial entre as duas principais carreiras da universidade "
        "e da desigualdade interna medida pelo Índice de Gini em cada grupo."
    )

    df_comp = df_filtrado[
        df_filtrado["carreira"].isin([CARREIRA_DOCENTE, CARREIRA_PAEPE])
    ].copy()

    gini_doc = calcular_gini(df_doc[col_salario]) if not df_doc.empty else float("nan")
    gini_paepe = calcular_gini(df_paepe[col_salario]) if not df_paepe.empty else float("nan")

    col_box, col_gini = st.columns([3, 1.2], gap="large")
    with col_box:
        if df_comp.empty:
            st.info("Não há registros de Docentes ou Técnico-Administrativos neste recorte.")
        else:
            fig_box = px.box(
                df_comp,
                x="carreira",
                y=col_salario,
                color="carreira",
                color_discrete_map={
                    CARREIRA_DOCENTE: COLOR_DOCENTE,
                    CARREIRA_PAEPE: COLOR_PAEPE,
                },
                points="outliers",
                category_orders={"carreira": [CARREIRA_DOCENTE, CARREIRA_PAEPE]},
                hover_data={
                    "cargo": True,
                    "unidade": True,
                    "carreira": False,
                    col_salario: ":,.2f",
                },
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
            help="Mede a concentração salarial exclusivamente entre servidores da carreira Docente.",
        )
        st.metric(
            label="Gini — Técnico-Adm (PAEPE)",
            value=fmt_num(gini_paepe, 3),
            delta=f"Média: {fmt_brl(df_paepe[col_salario].mean())}" if not df_paepe.empty else "Sem dados",
            delta_color="off",
            help="Mede a concentração salarial exclusivamente entre servidores da carreira PAEPE.",
        )
        if pd.notna(gini_doc) and pd.notna(gini_paepe):
            maior_grupo = (
                "carreira Técnico-Administrativa (PAEPE)"
                if gini_paepe > gini_doc
                else "carreira Docente"
            )
            st.caption(
                f"Neste recorte, a desigualdade interna é maior na **{maior_grupo}**. "
                "A linha tracejada dentro de cada caixa do boxplot representa a média salarial."
            )

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 2: Curva de Lorenz — Concentração Salarial
    # -----------------------------------------------------------------------
    st.subheader("2. Curva de Lorenz — Concentração Salarial")
    st.markdown(
        "Quanto mais distante a curva estiver da diagonal pontilhada (igualdade perfeita), "
        "maior é a concentração da massa salarial nos maiores salários."
    )

    fig_lorenz = go.Figure()

    # Diagonal de igualdade perfeita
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

    curvas_config = [
        ("Geral (Recorte Atual)", df_filtrado[col_salario], COLOR_GERAL, 3.0),
        ("Docentes", df_doc[col_salario], COLOR_DOCENTE, 2.4),
        ("Técnico-Administrativos (PAEPE)", df_paepe[col_salario], COLOR_PAEPE, 2.4),
    ]

    lorenz_resumo: dict[str, tuple[float, float]] = {}
    for nome_curva, serie, cor, largura in curvas_config:
        x_pct, y_pct = calcular_curva_lorenz(serie)
        if x_pct.size == 0:
            continue
        gini_c = calcular_gini(serie)
        # Parcela dos 50% menores e dos 10% maiores
        base_50 = float(np.interp(50.0, x_pct, y_pct))
        topo_10 = 100.0 - float(np.interp(90.0, x_pct, y_pct))
        lorenz_resumo[nome_curva] = (base_50, topo_10)

        fig_lorenz.add_trace(
            go.Scatter(
                x=x_pct,
                y=y_pct,
                mode="lines",
                name=f"{nome_curva} (Gini = {fmt_num(gini_c, 3)})",
                line=dict(color=cor, width=largura),
                hovertemplate=(
                    f"<b>{nome_curva}</b><br>"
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
        height=470,
    )
    st.plotly_chart(fig_lorenz, width="stretch")

    if "Geral (Recorte Atual)" in lorenz_resumo:
        b50, t10 = lorenz_resumo["Geral (Recorte Atual)"]
        c_l1, c_l2 = st.columns(2)
        c_l1.info(
            f"**50% de menor remuneração** no recorte concentram **{fmt_num(b50, 1)}%** da massa salarial."
        )
        c_l2.info(
            f"**10% de maior remuneração** no recorte concentram **{fmt_num(t10, 1)}%** da massa salarial."
        )

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 3: Desigualdade Interna PAEPE
    # -----------------------------------------------------------------------
    st.subheader("3. Desigualdade Interna na Carreira PAEPE")
    st.markdown(
        "Comparação da remuneração e da desigualdade entre os níveis de escolaridade/complexidade "
        "dos servidores Técnico-Administrativos (PAEPE)."
    )

    if df_paepe.empty:
        st.info("Não há servidores Técnico-Administrativos (PAEPE) neste recorte.")
    else:
        niveis_presentes = [
            n for n in NIVEL_PAEPE_ORDEM if n in df_paepe["nivel_paepe"].dropna().unique()
        ]
        linhas_paepe = []
        for nivel in niveis_presentes:
            s_niv = df_paepe.loc[df_paepe["nivel_paepe"] == nivel, col_salario]
            linhas_paepe.append(
                {
                    "Nível PAEPE": nivel,
                    "Servidores": int(s_niv.size),
                    "Mediana": float(s_niv.median()),
                    "Média": float(s_niv.mean()),
                    "P10": float(s_niv.quantile(0.10)),
                    "P90": float(s_niv.quantile(0.90)),
                    "Gini": calcular_gini(s_niv),
                }
            )

        df_paepe_resumo = pd.DataFrame(linhas_paepe)

        # Gráfico de barras horizontais (mediana salarial)
        df_plot_paepe = df_paepe_resumo.copy()
        df_plot_paepe["Mediana_Label"] = df_plot_paepe["Mediana"].map(fmt_brl)

        fig_paepe = px.bar(
            df_plot_paepe,
            x="Mediana",
            y="Nível PAEPE",
            orientation="h",
            color="Nível PAEPE",
            color_discrete_map=NIVEL_PAEPE_CORES,
            text="Mediana_Label",
            category_orders={"Nível PAEPE": list(reversed(niveis_presentes))},
            hover_data={
                "Nível PAEPE": False,
                "Servidores": True,
                "Mediana": ":,.2f",
                "Média": ":,.2f",
                "Gini": ":.3f",
                "Mediana_Label": False,
            },
            labels={"Mediana": "Mediana Salarial (R$)", "Nível PAEPE": ""},
        )
        max_med = float(df_plot_paepe["Mediana"].max()) if not df_plot_paepe.empty else 1.0
        fig_paepe.update_traces(textposition="outside", cliponaxis=False)
        fig_paepe.update_layout(
            showlegend=False,
            xaxis=dict(
                tickprefix="R$ ",
                separatethousands=True,
                range=[0, max_med * 1.22],
            ),
            margin=dict(l=10, r=20, t=15, b=10),
            height=300,
        )
        st.plotly_chart(fig_paepe, width="stretch")

        # Tabela resumo formatada
        df_paepe_exib = df_paepe_resumo.copy()
        df_paepe_exib["Servidores"] = df_paepe_exib["Servidores"].map(fmt_int)
        for col_m in ["Mediana", "Média", "P10", "P90"]:
            df_paepe_exib[col_m] = df_paepe_exib[col_m].map(fmt_brl)
        df_paepe_exib["Gini"] = df_paepe_exib["Gini"].map(lambda v: fmt_num(v, 3))

        st.dataframe(
            df_paepe_exib,
            width="stretch",
            hide_index=True,
        )

    st.divider()

    # -----------------------------------------------------------------------
    # Seção 4: Ranking de Desigualdade por Unidade/Instituto
    # -----------------------------------------------------------------------
    st.subheader("4. Ranking de Desigualdade por Unidade / Instituto")

    if unidade_sel != "Todas as Unidades":
        st.info(
            "Selecione **\"Todas as Unidades\"** na barra lateral para visualizar o ranking "
            "comparativo de Índice de Gini entre todas as unidades e institutos da Unicamp."
        )
    else:
        st.markdown(
            "Unidades e institutos ordenados pelo **Índice de Gini** "
            "(considerando apenas unidades com **pelo menos 15 servidores** para evitar distorção estatística)."
        )

        linhas_unidades = []
        for unidade, grp in df_escopo_unidades.groupby("unidade"):
            n_srv = len(grp)
            if n_srv < 15:
                continue
            s_val = grp[col_salario]
            p10 = float(s_val.quantile(0.10))
            p90 = float(s_val.quantile(0.90))
            pct_doc = float((grp["carreira"] == CARREIRA_DOCENTE).mean() * 100.0)
            linhas_unidades.append(
                {
                    "Unidade / Instituto": unidade,
                    "Servidores": n_srv,
                    "Índice de Gini": calcular_gini(s_val),
                    "Mediana Salarial": float(s_val.median()),
                    "Razão P90/P10": p90 / p10 if p10 > 0 else float("nan"),
                    "% Docentes": pct_doc,
                }
            )

        if not linhas_unidades:
            st.warning("Nenhuma unidade com pelo menos 15 servidores no recorte atual.")
        else:
            df_rank = (
                pd.DataFrame(linhas_unidades)
                .sort_values("Índice de Gini", ascending=False)
                .reset_index(drop=True)
            )
            df_rank.insert(0, "#", np.arange(1, len(df_rank) + 1))

            # Gráfico horizontal das unidades ranqueadas
            altura_chart = max(460, len(df_rank) * 24)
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


if __name__ == "__main__":
    main()
