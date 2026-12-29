<img alt="rossmann" title="#logo" src="img/rossmann_header.jpg"/>


## 1.0. Introdução ao problema de negócio

A Rossmann é uma das maiores redes de drogarias da Europa, operando milhares de lojas em diversos países europeus. O CFO da empresa planeja fazer uma reforma em cada loja e, em reunião com os gerentes individuais, solicitou uma previsão das próximas **6 semanas de vendas** de cada unidade, pois com base nessas informações seria definido o orçamento destinado a cada reforma.

Como Cientista de Dados da Rossmann, fui acionado para trabalhar em uma solução ponta a ponta (*End-to-End*) capaz de responder a essa demanda com precisão e disponibilidade contínua.

### 1.1. Questões do negócio

- Fazer uma predição das vendas diárias de cada loja pelas próximas 6 semanas (42 dias).


## 2.0. Premissas do negócio

- A coluna `"Customers"` foi descartada no treinamento, pois é uma informação indisponível no momento da predição futura (não sabemos quantos clientes entrarão nas lojas ao longo das próximas 6 semanas).
- Os valores vazios da coluna `competition_distance` foram substituídos por `200.000m` (quase 3x o valor máximo original de `75.860m`). Assumimos que, sem essa informação, não há concorrentes próximos.
- Quando a data de abertura do concorrente ou de início da `Promo2` está ausente, utiliza-se a própria data da venda como referência para viabilizar o cálculo de tempo decorrido.
- Linhas indicando que as lojas estão fechadas (`Open == 0`) ou com `Sales == 0` foram retiradas, pois faturamento fechado é zero por definição.


## 3.0. Planejamento da Solução

### 3.1. Entrega Final

- A entrega consiste em uma **API REST em Flask** (`webapp/handler.py` + `webapp/rossmann/Rossmann.py`) servindo o modelo **XGBoost**, integrada a um **Bot do Telegram** (`rossmann-telegram-bot/rossmann-bot.py`) capaz de receber o número da loja e devolver a soma total da predição das próximas 6 semanas de vendas.

<h1 align="center"><img alt="rossmann" title="#vendas" src="img/DAILY_STORE_SALES.png" /></h1>

### 3.2. Algumas das ferramentas utilizadas

- [Python 3.12]
- [Jupyter Notebook]
- [Scikit-Learn]
- [XGBoost]
- Boruta
- [Git] e [GitHub]
- [Flask]
- [Telegram Bot]

### 3.3. Processo até a solução

Foi utilizado o método **CRISP-DS** ao longo de todo o projeto, seguindo suas etapas de forma cíclica para garantir uma entrega rápida, reproduzível e com qualidade em produção:

- **Business Problem:** Recebimento da demanda de previsão de vendas para planejamento de reformas.
- **Business Understand:** Entendimento da motivação do CFO por trás da solicitação da predição de 6 semanas.
- **Data Collect:** Coleta dos dados históricos da Rossmann no [Kaggle](https://www.kaggle.com/c/rossmann-store-sales) (`train.csv`, `test.csv`, `store.csv`).
- **Data Cleaning:** Tratamento de valores ausentes (`NaN`), padronização de nomes em *snake_case* e conversão de tipos (`M02`).
- **Data Description:** Análise de dimensões, tipos de variáveis, estatística descritiva (tendência central, dispersão, *skewness* e *kurtosis*) e boxplots categóricos.
- **Feature Engineering:** Criação de novas variáveis temporais (`competition_since_month`, `promo_since_year`, `day`, `month`, `week_of_year`) a partir do Mapa Mental de Hipóteses (`M03`).
- **EDA:** Análise univariada, bivariada e multivariada para validar as hipóteses de negócio e entender o impacto de cada variável nas vendas (`M04`).
- **Data Preparation:** Aplicação de `RobustScaler` (para variáveis com *outliers*), `MinMaxScaler`, *Ordinal/Label Encoding*, transformação logarítmica no alvo (`log1p` / `expm1`) e transformação cíclica (`sin` / `cos`) para variáveis de calendário (`M05`).
- **Feature Selection:** Seleção das **20 features** mais relevantes utilizando o algoritmo **Boruta** (`M06`).
- **Machine Learning Modeling:** Treinamento e comparação entre *Baseline*, Regressão Linear, Lasso, Random Forest e XGBoost (`M07` e `M09`).
- **Hyperparameter Fine Tuning:** Uso de **Random Search** para encontrar os melhores parâmetros do modelo escolhido.
- **Avaliação do modelo:** Medição com `MAE`, `MAPE`, `MPE` e `RMSE` em validação cruzada temporal (`5 folds` de 6 semanas) sem embaralhamento de datas (`helpers.py`).
- **Resultados financeiros:** Tradução do erro do modelo para impacto financeiro por loja (melhor e pior cenário).
- **Deploy para produção:** Empacotamento do pipeline na classe `Rossmann`, exposição via API Flask e consumo pelo Bot do Telegram (`M10`).


## 4.0. Os 5 principais insights do negócio

- ### **H10 (Verdadeira):** Lojas vendem mais depois do dia 10 de cada mês
<h1 align="center"><img alt="h10_dia10" src="img/insight_h10_dia10.png" /></h1>

- ### **H11 (Verdadeira):** Lojas vendem menos nos finais de semana (maior parte fecha aos domingos)
<h1 align="center"><img alt="h11_fim_semana" src="img/insight_h11_fim_semana.png" /></h1>

- ### **H2 (Falsa / Contraintuitiva):** Lojas com competidores mais próximos vendem mais
<h1 align="center"><img alt="h2_competidores" src="img/insight_h2_competidores.png" /></h1>

- ### **Análise de Feriados (`StateHoliday`):** Feriados públicos concentram mais dias abertos (27 datas), mas a venda por loja aberta é maior na Páscoa (6 datas) e no Natal (4 datas)
<h1 align="center"><img alt="feriados" src="img/insight_feriados.png" /></h1>

- ### **Estatística Descritiva (`CompetitionDistance`):** O preenchimento de `200.000m` elevou o *skew* de `2,93` para `10,32`, justificando o uso do `RobustScaler`
<h1 align="center"><img alt="assimetria" src="img/insight_assimetria.png" /></h1>


## 5.0. Modelo de Machine Learning

Com os dados tratados e as 20 melhores *features* selecionadas pelo Boruta, foram treinados e comparados cinco algoritmos nesse ciclo do CRISP-DS:

- Average Model (*Baseline model*)
- Linear Regression
- Linear Regression Regularized Model (*Lasso*)
- Random Forest Regressor
- XGBoost Regressor

### 5.1. Resultado singular

| MODEL NAME              | MAE        | MAPE     | RMSE        |
|-------------------------|------------|----------|-------------|
| Random Forest Regressor | 680.666295 | 0.100038 | 1013.765554 |
| XGBoost Regressor       | 865.203568 | 0.126193 | 1279.176785 |
| Average Model           | 1354.800353| 0.455051 | 1835.135542 |

### 5.2. Performance Real - Cross Validation Time Series

| MODEL NAME              | MAE MEAN          | MAPE MEAN     | RMSE MEAN          |
|-------------------------|-------------------|---------------|--------------------|
| Random Forest Model     | 839.32 +/- 219.88 | 0.12 +/- 0.02 | 1259.45 +/- 320.62 |
| XGBoost Model           | 1048.61 +/- 183.00| 0.15 +/- 0.02 | 1506.54 +/- 245.06 |
| Linear Model            | 2077.72 +/- 295.95| 0.30 +/- 0.02 | 2945.54 +/- 469.14 |

### 5.3. Seleção do modelo

Embora o Random Forest tenha apresentado erro ligeiramente menor, o **XGBoost Regressor** foi escolhido para seguir para produção pelos seguintes motivos:

- Treinamento rápido e escalável com `tree_method='hist'`
- Modelo muito mais leve em disco e memória para deploy em API/nuvem
- Ótimo equilíbrio entre precisão (`~87%` fora da amostra) e tempo de resposta

### 5.4. Resultado após ajuste nos hyperparametros do modelo

Aplicado o método de **Random Search** para otimizar os hiperparâmetros do XGBoost no notebook de deploy (`M10`), e após o retreinamento completo com toda a base histórica em produção (`train_model.py`):

| MODEL NAME                         | MAE        | MAPE     | RMSE        |
|------------------------------------|------------|----------|-------------|
| XGBoost Regressor (Tuned - M10)    | 896.487199 | 0.130693 | 1315.877304 |
| XGBoost Regressor (Produção - All) | 468.10     | 0.0692   | 681.83      |

<h1 align="center"><img alt="model_performance" src="img/model_performance.png" /></h1>


## 6.0. Business Results

A partir das predições geradas pelo modelo de produção (`webapp/model/model_rossman.json`) sobre as **856 lojas** de `test.csv`, conseguimos montar a projeção financeira para as próximas 6 semanas, incluindo o pior e o melhor cenário calculados com o `MAE` de cada loja:

| CENÁRIO        | VALORES          |
|----------------|------------------|
| predições      | € 235,833,184.00 |
| pior cenário   | € 235,430,476.66 |
| melhor cenário | € 236,235,884.81 |

### Amostra por loja

| Store | predictions  | worst_scenario | best_scenario | MAE    | MAPE   |
|-------|--------------|----------------|---------------|--------|--------|
| 1     | € 177,060.34 | € 176,825.03   | € 177,295.66  | 235.31 | 5.24%  |
| 3     | € 270,446.06 | € 270,092.94   | € 270,799.18  | 353.12 | 4.90%  |
| 7     | € 394,737.03 | € 394,293.98   | € 395,180.08  | 443.05 | 4.23%  |
| 8     | € 241,109.72 | € 240,683.07   | € 241,536.36  | 426.64 | 6.02%  |
| 9     | € 290,228.63 | € 289,851.30   | € 290,605.95  | 377.32 | 5.12%  |


## 7.0. Conclusão

Conseguimos atender ao pedido feito pelo CFO, entregando todo o ciclo de Ciência de Dados documentado nos notebooks (`M2` a `M10`), modularizado em `helpers.py` e `webapp/rossmann/Rossmann.py`, com uma API Flask (`webapp/handler.py`) e um **Bot do Telegram revitalizado** (`rossmann-telegram-bot/rossmann-bot.py`) rodando 24/7 via Docker (*long-polling*) que responde sob demanda com a previsão das próximas 6 semanas de vendas por loja em Euros (€).

### Demonstração do Bot no Telegram *(respostas reais da API)*

<p align="center">
  <img alt="Demonstração do Bot Rossmann no Telegram" src="img/telegram_bot_demo.gif" width="420" />
</p>

#### Como executar localmente (ou com Docker):

- **Docker Compose (API + Bot Telegram em *long-polling* juntos):**
  ```bash
  TELEGRAM_TOKEN=seu_token_do_botfather docker compose up --build -d
  ```
- **API + Bot via Python:**
  ```bash
  pip install -r requirements.txt
  TELEGRAM_TOKEN=seu_token_do_botfather python start_service.py
  ```
- **Somente treinar modelo e encoders:** `python train_model.py` *(requer `train.csv`)*
- **Somente API Flask:** `python webapp/handler.py` *(disponível em `http://127.0.0.1:5000/rossmann/predict`)*
- **Comandos do Bot no Telegram:** `/start`, `/help`, `/lojas` ou apenas o número da loja (ex.: `22`, `/42` ou `loja 100`)

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/vrito4020/Rossman_store_sales)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB5B2B?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
