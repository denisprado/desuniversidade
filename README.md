# Desigualdade Salarial nas Estaduais Paulistas — USP, Unicamp e Unesp (`desigualdade-unicamp`)

Projeto de análise de dados e painel interativo em Python/Streamlit para investigar e comparar a estrutura salarial, a concentração de renda e a desigualdade interna entre carreiras, níveis e unidades das três universidades estaduais públicas de São Paulo (**CRUESP**: **USP**, **Unicamp** e **Unesp**), com dados públicos de **Novembro/2026**.

## Estrutura do Projeto

```text
desigualdade-unicamp/
├── app.py                                # Painel comparativo CRUESP e Raio-X individual
├── requirements.txt                      # Versões exatas das dependências (Streamlit Cloud)
├── .streamlit/
│   └── config.toml                       # Tema e configuração do servidor Streamlit
├── scripts/
│   ├── etl_common.py                     # Esquema unificado, conversão BRL e checagem de privacidade
│   ├── etl_usp.py                        # ETL do Portal da Transparência da USP
│   ├── etl_unicamp.py                    # ETL do Portal da Transparência da Unicamp
│   ├── etl_unesp.py                      # ETL do SIC / Transparência da Unesp
│   └── build_dataset.py                  # Consolida USP + Unicamp + Unesp no Parquet final
└── data/
    ├── raw/                              # Arquivos brutos nominais (ignorados pelo Git)
    └── processed/
        └── salarios_cruesp.parquet       # Base consolidada e 100% anonimizada (55.207 registros)
```

## Metodologia e Harmonização Contábil

Para permitir uma comparação justa entre as três instituições na mesma competência (**Novembro/2026**), os pipelines aplicam um esquema unificado:

1. **Salário Recorrente vs. Salário Bruto Total:**
   - **USP (`usp_salarios.txt`):** `Salário Mensal` representa a remuneração mensal recorrente (`salario_recorrente`), e `Parcelas Eventuais` é somada para compor `salario_bruto`. Linhas auxiliares sem `Categoria` (gratificações isoladas de função de estrutura) são filtradas.
   - **Unicamp (`consultar-salarios.csv`):** `salario_recorrente = Remuneração do Mês - Redutor Salarial`; `salario_bruto` soma `Abono/Indenizações`, `Férias e 13º` e `Pagamentos Eventuais`.
   - **Unesp (`unesp_salarios.csv`):** na estrutura do SIC Unesp, `Vencimentos - Descontos = Salário Líquido`, com o `Redutor Constitucional` incluído nos descontos. Assim, `salario_recorrente = Remuneração - Redutor Constitucional` e `salario_bruto = Vencimentos - Redutor Constitucional`.
   - Registros com remuneração recorrente ou bruta `<= 0` são removidos em todas as bases.

2. **Vínculo (Ativos vs. Aposentados):**
   - **USP** (`Categoria`) e **Unesp** (`Situacao:`) distinguem claramente servidores **Ativos** e **Aposentados**.
   - **Unicamp:** o CSV público atual não traz uma coluna separando ativos e aposentados, sendo marcado como `Não especificado`. No painel, ao filtrar por *Apenas Ativos* ou *Apenas Aposentados*, o usuário pode manter a Unicamp como referência consolidada ou desmarcá-la para comparar estritamente **USP × Unesp**.

3. **Unidades / Institutos:**
   - **USP** (`Unid/Orgão`, 74 unidades) e **Unicamp** (`Lotação` de topo, 45 unidades) possuem detalhamento por unidade/instituto e permitem o ranking interno de Índice de Gini (`n >= 15` servidores).
   - **Unesp:** o arquivo público do SIC não informa campus/unidade, sendo exibido em âmbito consolidado.

4. **Carreiras e Níveis Técnico-Administrativos:**
   - Padronização em **`Docente`** (carreiras docentes e de pesquisa) e **`Técnico-Administrativo`**, subdividindo os técnico-administrativos em `Nível Fundamental / Operacional`, `Nível Médio / Técnico`, `Nível Superior` e `Outros Níveis`.

5. **Métricas de Desigualdade:**
   - **Índice de Gini (0 a 1)** via fórmula discreta exata em NumPy:
     $$G = \frac{\sum_{i=1}^{n}(2i - n - 1)x_i}{n \sum_{i=1}^{n} x_i}$$
   - **Curva de Lorenz** comparando a distribuição acumulada de servidores vs. massa salarial frente à igualdade perfeita.

6. **Privacidade e Anonimização:**
   - Nenhuma coluna nominal (`Nome`, `Matrícula`, `CPF`, `Depto/Setor`) é mantida em `data/processed/salarios_cruesp.parquet`. O `.gitignore` bloqueia `data/raw/`, `*.csv` e `*.txt`.

## Como Executar Localmente

1. Crie e ative um ambiente virtual Python 3.10+:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opcional — para reprocessar as bases brutas em `data/raw/`)*:
   ```bash
   python scripts/build_dataset.py
   ```
4. Inicie o painel interativo:
   ```bash
   streamlit run app.py
   ```

## Publicação no Streamlit Community Cloud

1. Envie o repositório para o GitHub (`git push -u origin main`).
2. Em [share.streamlit.io](https://share.streamlit.io), selecione seu repositório, branch `main` e `app.py` como arquivo principal, e clique em **Deploy**.
