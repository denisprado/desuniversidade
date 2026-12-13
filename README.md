# Desigualdade Salarial na Unicamp (`desigualdade-unicamp`)

Projeto de análise de dados e painel interativo em Python/Streamlit para investigar a estrutura salarial, a concentração de renda e a desigualdade interna entre carreiras, níveis e unidades/institutos da Universidade Estadual de Campinas (Unicamp), com base em dados públicos de transparência salarial.

## Estrutura do Projeto

```text
desigualdade-unicamp/
├── app.py                                # Painel interativo Streamlit
├── requirements.txt                      # Versões exatas das dependências (Streamlit Cloud)
├── .streamlit/
│   └── config.toml                       # Tema e configuração do servidor Streamlit
├── scripts/
│   └── etl_unicamp.py                    # Pipeline de limpeza, classificação e anonimização
└── data/
    ├── raw/                              # CSV bruto da transparência (ignorado pelo Git)
    └── processed/
        └── salarios_limpos.parquet       # Base limpa e anonimizada publicada no app
```

## Metodologia

### 1. Limpeza e Definição das Variáveis Salariais
- O pipeline [`scripts/etl_unicamp.py`](scripts/etl_unicamp.py) detecta automaticamente o separador (`|`, `;` ou `,`) e o encoding (`utf-8` / `latin1`) do CSV bruto, convertendo valores monetários no formato brasileiro (`"12.345,67"`) ou decimal padrão (`"5122.67"`) para `float`.
- **`salario_recorrente`** (padrão do painel): corresponde à remuneração mensal recorrente após aplicação do teto constitucional (`Remuneração do Mês - Redutor Salarial`), excluindo parcelas pontuais ou indenizatórias (`Abono Permanência e Outras Indenizações`, `Férias e 13º Salário` e `Pagamentos Eventuais`).
- **`salario_bruto`**: soma a remuneração recorrente às verbas eventuais e indenizações (`salario_recorrente + verbas_eventuais`), permitindo alternar no painel entre a análise estrutural (recorrente) e o desembolso bruto total do mês.
- Registros com remuneração zerada ou negativa são descartados.

### 2. Classificação de Carreiras e Níveis PAEPE
- **Carreiras (`carreira`):**
  - `Docente`: professores universitários, professores do magistério secundário técnico, pesquisadores, docentes e instrutores da carreira MS.
  - `Técnico-Administrativo (PAEPE)`: demais servidores efetivos/celetistas da carreira técnica e administrativa.
  - `Temporário/Estágio`: estagiários, residentes, bolsistas e vínculos temporários (quando presentes na base).
- **Níveis PAEPE (`nivel_paepe`):** subdivide exclusivamente os servidores `Técnico-Administrativo (PAEPE)` em `Nível Fundamental / Operacional`, `Nível Médio / Técnico`, `Nível Superior` e `Outros Níveis PAEPE`, a partir do título do cargo (com fallback pela referência oficial `F`/`M`/`S` da carreira PAEPE apenas para cargos de título genérico como `"Administrativo"`).

### 3. Métricas de Desigualdade
- **Índice de Gini (0 a 1):** calculado em NumPy sobre o vetor ordenado de remunerações $x_1 \le \dots \le x_n$:
  $$G = \frac{\sum_{i=1}^{n}(2i - n - 1)x_i}{n \sum_{i=1}^{n} x_i}$$
  Quanto mais próximo de `0`, mais igualitária é a distribuição; quanto mais próximo de `1`, maior a concentração salarial.
- **Curva de Lorenz:** relaciona o percentual acumulado de servidores (ordenados do menor para o maior salário) ao percentual acumulado da massa salarial, comparando o recorte geral, Docentes e Técnico-Administrativos (PAEPE) frente à linha de igualdade perfeita.
- **Ranking por Unidade/Instituto:** exibe apenas unidades com **pelo menos 15 servidores** para evitar distorções estatísticas em pequenos órgãos.

### 4. Privacidade e Anonimização
Antes de gerar `data/processed/salarios_limpos.parquet`, o pipeline remove integralmente quaisquer identificadores pessoais (`Nome`, `Matrícula`, `CPF`) e sublotações granulares, preservando apenas o nome da unidade/instituto de topo, cargo, carreira, nível PAEPE e valores salariais. O arquivo `.gitignore` bloqueia o envio da pasta `data/raw/` para o GitHub.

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
3. *(Opcional — para reprocessar um novo CSV)* Coloque o CSV bruto em `data/raw/` e rode o ETL:
   ```bash
   python scripts/etl_unicamp.py
   ```
4. Inicie o painel interativo:
   ```bash
   streamlit run app.py
   ```

## Publicação no Streamlit Community Cloud

1. Crie um repositório público ou privado no GitHub chamado `desigualdade-unicamp`.
2. Conecte este repositório local e envie o commit inicial (`git remote add origin ...` e `git push -u origin main`).
3. Acesse [share.streamlit.io](https://share.streamlit.io), clique em **Create app**, selecione o repositório `desigualdade-unicamp`, a branch `main` e o arquivo principal `app.py`, e clique em **Deploy**.
