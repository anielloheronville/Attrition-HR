# Análise de Attrition de Colaboradores: Dashboard de RH e Modelo Random Forest

[English](README.md) | **Português**

Um dashboard interativo em Streamlit para explorar a rotatividade (turnover) de colaboradores, junto com um pipeline scikit-learn que prevê quais colaboradores têm maior chance de sair.

## Visão geral

Repor um colaborador custa caro, então as equipes de RH querem saber quais fatores impulsionam o attrition e quem está em risco. O projeto tem duas partes:

1. **Um script de treinamento** (`treinar_modelo_attrition.py`). Ele cria um atributo de tempo de casa a partir das datas de admissão e desligamento, treina um Random Forest com pesos de classe dentro de um pipeline de pré-processamento, ajusta o limiar de decisão e salva o pipeline.
2. **Um dashboard** (`dashboard_rh.py`) com filtros dinâmicos, KPIs e gráficos Plotly que permitem a gestores de RH e analistas segmentar a rotatividade por departamento, cargo, gênero, horas extras e salário.

## Dataset

- **Esquema:** as colunas correspondem ao dataset [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), acrescido de duas colunas de data, `admission_date` e `resignation_date` (`dd/mm/aaaa`).
- **Dados sintéticos:** segundo a página do Kaggle, o dataset da IBM é *"um conjunto de dados fictício criado por cientistas de dados da IBM"*. O repositório não documenta a origem das colunas de data adicionadas.
- **Tamanho e balanceamento:** o arquivo que o dashboard baixa tem 1.470 colaboradores e 37 colunas. 237 colaboradores (**16,1%**) têm `Attrition = Yes`, e apenas eles têm `resignation_date`.
- **Licença:** o Kaggle informa para o dataset da IBM *Database: Open Database, Contents: Database Contents* (ODbL / DbCL).
- **Localização:** os dados **não estão armazenados neste repositório**. O dashboard baixa um CSV separado por `;` de um link do Google Drive definido em `dashboard_rh.py`. O script de treinamento lê `RH_with_dates.csv` de um caminho do Colab (`/content/drive/MyDrive/Projetos/`).

## Abordagem

| Etapa | O que o código faz |
|---|---|
| Engenharia de atributos | `tenure_in_days` = (data de desligamento, ou a data mais recente do arquivo para colaboradores ativos) menos a data de admissão. Linhas com tempo de casa ausente ou negativo são descartadas |
| Limpeza | Remove as datas brutas, o identificador `EmployeeNumber` e as colunas constantes `EmployeeCount`, `Over18`, `StandardHours` |
| Alvo | `Attrition` mapeado para 1 (Yes) e 0 (No) |
| Pré-processamento | `ColumnTransformer`: `StandardScaler` nas colunas numéricas e `OneHotEncoder(handle_unknown="ignore")` nas categóricas, dentro de um único `Pipeline` |
| Modelo | `RandomForestClassifier`, 100 árvores, `class_weight="balanced"` |
| Divisão | Divisão estratificada 80/20 entre treino e teste (`random_state=42`) |
| Limiar | Escolhe o corte que maximiza o F1 na curva precisão-recall |
| Relatórios | Imprime acurácia, matriz de confusão e relatório de classificação. Plota a curva PR, um heatmap da matriz de confusão, os 15 atributos mais importantes, a curva ROC (com AUC), a distribuição do tempo de casa e o attrition por departamento e por cargo |
| Exportação | Salva o pipeline ajustado como `modelo_attrition_pipeline.joblib` e `.pkl` |

### Dashboard (`dashboard_rh.py`)

- **Filtros:** departamento, cargo e gênero (seleção múltipla).
- **KPIs:** total de colaboradores, taxa de attrition e tempo médio de casa em anos.
- **Gráficos:** taxa de attrition por departamento, contagem de attrition por horas extras, distribuição do salário mensal por status de attrition e taxa de attrition por cargo (top 10).
- **Seção de previsão:** o dashboard carrega o pipeline treinado e tem o título "Ferramenta de Previsão de Attrition", mas **o formulário de previsão não está implementado na versão do repositório**. A seção termina em um comentário provisório.

## Resultados

Nenhuma métrica está salva no repositório. O script de treinamento imprime as métricas e exibe os gráficos de forma interativa (`plt.show()`), sem gravá-los em disco. Execute o script para reproduzi-los e interprete-os à luz das limitações abaixo.

## Tecnologias

Python · pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, RandomForest) · Streamlit · Plotly Express · Matplotlib / Seaborn (gráficos do treinamento) · joblib / pickle

## Estrutura do projeto

```
.
├── treinar_modelo_attrition.py        # engenharia de atributos, treinamento, ajuste de limiar, gráficos, exportação
├── dashboard_rh.py                    # dashboard Streamlit (filtros, KPIs, gráficos)
├── modelo_attrition_pipeline.joblib   # pipeline ajustado (pré-processamento + Random Forest)
├── modelo_attrition_pipeline.pkl      # mesmo pipeline em formato pickle (o dashboard carrega este primeiro)
├── requirements.txt                   # dependências do dashboard (sem versão fixa)
└── .gitignore
```

## Como executar

Nenhuma variável de ambiente é necessária. O dashboard precisa de acesso à internet para baixar os dados.

```bash
git clone https://github.com/anielloheronville/Attrition-HR.git
cd Attrition-HR
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "scikit-learn==1.7.1"   # versão usada para salvar o pipeline
streamlit run dashboard_rh.py
```

Para retreinar, instale as bibliotecas de gráficos que o script importa (elas não estão no `requirements.txt`), aponte a chamada `pd.read_csv(...)` para a sua cópia do CSV e execute o script:

```bash
pip install matplotlib seaborn
python treinar_modelo_attrition.py
```

## Limitações e próximos passos

- **Ferramenta de previsão ausente:** o dashboard ainda não pontua colaboradores. Adicione um formulário que monte um DataFrame de uma linha com as colunas do treino e chame `predict_proba`. Salve o limiar ajustado junto com o pipeline para que o app aplique a mesma regra.
- **Limiar ajustado no conjunto de teste:** o limiar que maximiza o F1 é escolhido nos mesmos 20% usados depois para reportar as métricas, então os resultados reportados são otimistas. Ajuste o limiar com validação cruzada ou com uma divisão de validação separada e mantenha o conjunto de teste intocado.
- **Acurácia em dados desbalanceados:** com 16% de desligados, prever "No" para todos já dá cerca de 84% de acurácia. Priorize recall e precisão para quem sai, PR-AUC e o custo de não detectar um desligamento versus uma ação de retenção desnecessária.
- **Divergência na leitura de datas:** o script de treinamento converte as datas sem `dayfirst=True`, enquanto os dados e o dashboard usam `dd/mm/aaaa`. Uma verificação com pandas 2.2.3 sobre a fonte de dados do dashboard manteve apenas 575 de 1.470 linhas (89 de 237 desligados) com a leitura do script de treinamento. O restante foi descartado por datas inválidas ou tempo de casa negativo. Converta com `dayfirst=True` (ou um `format=` explícito) e retreine.
- **Vazamento de informação do alvo em `tenure_in_days`:** o tempo de casa termina na data de desligamento apenas para quem saiu, então os desligados têm tempo de casa menor por construção. As datas adicionadas também têm pouca relação com a coluna `YearsAtCompany` do próprio dataset (correlação de cerca de 0,05), o que sugere que foram geradas separadamente. Prefira um desenho com data de corte (atributos medidos em uma data de referência, rótulo = saiu nos N meses seguintes), ou use `YearsAtCompany`.
- **Uso responsável:** o modelo usa `Age`, `Gender` e `MaritalStatus`. Antes de qualquer decisão de RH, audite os resultados entre grupos, avalie excluir atributos protegidos e use os scores para apoiar conversas de retenção, não para tomar decisões automáticas.
- **Engenharia:** o caminho do CSV está fixo para o Colab, as dependências não têm versão fixa e o mesmo modelo está versionado duas vezes (`.pkl` e `.joblib`, cerca de 1 MB cada). Arquivos pickle e joblib executam código ao serem carregados, então carregue apenas arquivos confiáveis. Próximos passos: fixar versões, manter um único artefato, salvar métricas e gráficos, adicionar testes e incluir explicações do modelo (por exemplo, SHAP) no dashboard.
