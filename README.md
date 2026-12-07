<p align="center">
  <img src="img/rossmann_banner.jpg" alt="Rossmann Store Sales Forecasting Banner" width="100%" />
</p>

<h1 align="center">Rossmann Store Sales Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.1-EB5B2B?style=for-the-badge&logo=xgboost&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-API-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Telegram-Bot-26A5E4?style=for-the-badge&logo=telegram&logoColor=white" />
</p>

Projeto ponta a ponta (*End-to-End*) de Ciência de Dados para previsão de vendas diárias nas próximas **6 semanas** das lojas da rede farmacêutica **Rossmann**, com pipeline completo de limpeza, *feature engineering*, validação cruzada temporal, API REST em **Flask** e integração com **Bot do Telegram**.

---

## 1. Problema de Negócio

O CFO da rede **Rossmann** precisa definir o orçamento para reforma das lojas e, para isso, solicitou uma previsão do faturamento diário de cada unidade para as próximas **6 semanas** (42 dias).

O conjunto histórico reúne registros de **1.115 lojas** entre 2013 e julho de 2015, incluindo informações de feriados estaduais e escolares, promoções (`Promo`, `Promo2`), tipo de loja (`StoreType`), sortimento (`Assortment`) e distância de concorrentes (`CompetitionDistance`).

### Premissas de Negócio adotadas
- Dias em que a loja está fechada (`Open == 0`) ou sem vendas (`Sales == 0`) são removidos do treino e da predição, pois faturamento fechado é zero por definição.
- Lojas sem informação de distância de concorrente recebem `200.000m` (simulando ausência de concorrência próxima).
- Quando a data de abertura do concorrente ou início da `Promo2` está ausente, utiliza-se a data da própria venda como referência para não invalidar o cálculo de tempo decorrido.

---

## 2. Arquitetura da Solução

```mermaid
flowchart LR
    U["Usuário (Telegram)"] -->|"Envia /store_id"| B["rossmann-bot.py"]
    B -->|"Lê test.csv + store.csv"| B
    B -->|"POST /rossmann/predict (JSON)"| API["Flask API (webapp/handler.py)"]
    API -->|"Limpeza + Features + Scalers"| P["Classe Rossmann (Rossmann.py)"]
    P -->|"20 features (Boruta)"| M["XGBRegressor (model_rossman.json)"]
    M -->|"np.expm1(pred)"| API
    API -->|"Previsão 6 semanas (JSON)"| B
    B -->|"Soma prevista da loja"| U
```

---

## 3. Análises e Principais Insights de Negócio (EDA)

Durante a revisão e Análise Exploratória dos Dados ([M04](m4_v01_Analise-Exploratória-Copy1.ipynb) e [M09](m09_v01_store_sales_prediction%20MEIGAROM.ipynb)), foram validadas hipóteses e investigados padrões estatísticos importantes na base:

<p align="center">
  <img src="img/eda_hipoteses.png" alt="Principais Análises e Hipóteses de Negócio" width="100%" />
</p>

### Hipóteses de Negócio
| Hipótese | Descrição | Resultado | Insight |
| :--- | :--- | :---: | :--- |
| **H2** | Lojas com competidores mais próximos deveriam vender menos | **Falsa** | Lojas com concorrentes mais próximos **vendem mais** (estão em polos comerciais mais movimentados). |
| **H3 / H4 / H6** | Concorrentes antigos ou promoções prolongadas/consecutivas vendem mais | **Falsas** | O efeito positivo se desgasta ao longo do tempo. |
| **H10** | Lojas deveriam vender mais depois do dia 10 de cada mês | **Verdadeira** | O volume total de vendas após o dia 10 é claramente superior. |
| **H11** | Lojas deveriam vender menos nos finais de semana | **Verdadeira** | Há queda expressiva no volume total aos finais de semana (grande parte das lojas fecha aos domingos). |
| **H12** | Lojas deveriam vender menos durante feriados escolares | **Verdadeira\*** | Vendem menos na maioria dos feriados escolares, **exceto em julho e agosto**. |

### Descobertas de Estatística Descritiva & Dados
- **Impacto do preenchimento em `CompetitionDistance`**: originalmente, a mediana era **`2.325m`**, o máximo era **`75.860m`** e a assimetria (*skew*) era **`2,93`** (com apenas 3 lojas sem dado). Ao imputar `200.000m`, o *skew* saltou para **`10,32`** — razão pela qual o **`RobustScaler`** foi escolhido no pré-processamento para proteger a escala contra *outliers*.
- **Comportamento em Feriados (`StateHoliday`)**: olhando as datas únicas em `train.csv`, há **27 feriados públicos (`a`)** (`694` registros de lojas abertas, mediana `7.556`), contra apenas **6 datas de Páscoa (`b`)** (`145` registros abertos, mediana `8.423`) e **4 datas de Natal (`c`)** (`71` registros abertos, mediana `8.397`). Ou seja, o feriado público concentra mais registros abertos por ocorrer mais vezes, mas a venda por loja aberta é maior na Páscoa e no Natal.

---

## 4. Pipeline de Ciência de Dados (CRISP-DS)

1. **Limpeza e Estatística Descritiva (`M02`)**: análise de tendência central, dispersão, *skewness* e *kurtosis*.
2. **Feature Engineering (`M03`)**: criação de variáveis temporais (`day`, `month`, `year`, `week_of_year`), duração da concorrência (`competition_since_month`) e duração da promoção (`promo_since_year`).
3. **Preparação dos Dados (`M05`)**:
   - Transformação logarítmica no alvo (`np.log1p(Sales)` / `np.expm1(pred)`).
   - `RobustScaler` em variáveis com *outliers* (`competition_distance`, `competition_since_month`).
   - `MinMaxScaler` em `year` e `promo_since_year`.
   - *Ordinal Encoding* em `assortment` (`basic < extended < extra`) e `LabelEncoder` em `store_type`.
   - Transformação cíclica (`sin` / `cos`) em `day_of_week`, `day`, `month` e `week_of_year`.
4. **Seleção de Atributos (`M06`)**: seleção das **20 features** mais relevantes com o algoritmo **Boruta**.
5. **Modelagem e Validação Temporal (`M07` e `M09`)**: validação cruzada temporal (`5 folds` em janelas deslizantes de 6 semanas) sem embaralhamento de datas para evitar *data leakage*.

---

## 5. Resultados dos Modelos

### Validação nas últimas 6 semanas (*Out-of-Sample* — Notebooks)
| Modelo | MAE | MAPE | RMSE |
| :--- | :---: | :---: | :---: |
| Baseline (*Average Model*) | 1.354,80 | 45,5% | 1.835,14 |
| XGBoost Regressor (Inicial) | 865,20 | 12,6% | 1.279,18 |
| **XGBoost Regressor (Final Deploy)** | **896,49** | **13,1%** | **1.315,88** |
| Random Forest Regressor | 680,67 | 10,0% | 1.013,77 |

### Validação Cruzada Temporal (*5-Fold Time Series CV*)
| Modelo | MAE CV | MAPE CV | RMSE CV |
| :--- | :---: | :---: | :---: |
| Linear Model | 2.077,72 ± 295,95 | 30% ± 2% | 2.945,54 ± 469,14 |
| XGBoost Model | 1.048,61 ± 183,00 | 15% ± 2% | 1.506,54 ± 245,06 |
| Random Forest Model | 839,32 ± 219,88 | 12% ± 2% | 1.259,45 ± 320,62 |

> **Por que o XGBoost foi escolhido para produção?** Embora o Random Forest tenha obtido erro ligeiramente menor, o modelo **XGBoost** gera um artefato muito mais leve e rápido em memória, ideal para deploy em API e nuvem.

<p align="center">
  <img src="img/model_performance.png" alt="Desempenho do Modelo XGBoost nas Últimas 6 Semanas" width="100%" />
</p>

*(Acima: aderência do modelo de produção `model_rossman.json`, treinado com todo o histórico de `train.csv`, sobre as últimas 6 semanas — apresentando MAE `468,10` e MAPE `6,9%` in-sample).*

---

## 6. Resultados Financeiros (*Business Results*)

Aplicando o modelo de produção (`model_rossman.json`) sobre o conjunto futuro **`test.csv`** (**856 lojas** com previsão nas próximas 6 semanas), o faturamento total projetado e os cenários considerando o `MAE` por loja são:

| Cenário | Valor Total Previsto (6 semanas) |
| :--- | :---: |
| **Previsão Total (`predictions`)** | **€ 235.833.184,00** |
| Pior Cenário (`worst_scenario`) | € 235.430.476,66 |
| Melhor Cenário (`best_scenario`) | € 236.235.884,81 |

### Amostra por Loja (`test.csv`)
| Loja (`Store`) | Previsão 6 Semanas | Pior Cenário | Melhor Cenário | MAE | MAPE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | € 177.060,34 | € 176.825,03 | € 177.295,66 | 235,31 | 5,2% |
| **3** | € 270.446,06 | € 270.092,94 | € 270.799,18 | 353,12 | 4,9% |
| **7** | € 394.737,03 | € 394.293,98 | € 395.180,08 | 443,05 | 4,2% |
| **8** | € 241.109,72 | € 240.683,07 | € 241.536,36 | 426,64 | 6,0% |
| **9** | € 290.228,63 | € 289.851,30 | € 290.605,95 | 377,32 | 5,1% |

---

## 7. Estrutura do Repositório

```text
rossmann-store-sales/
├── m2_v01_Analise_Exploratoria_dos _Dados.ipynb
├── m3_v01_Feature_Engineering.ipynb
├── m4_v01_Analise-Exploratória-Copy1.ipynb
├── m5_v01_Preparação dos Dados.ipynb
├── m6_v01_Seleção de Atributos.ipynb
├── m7_v01_Machine Learning.ipynb
├── m09_v01_store_sales_prediction MEIGAROM.ipynb
├── m10_v01_Deploy do Modelo.ipynb
├── helpers.py                      # Métricas (MAE, MAPE, MPE, RMSE), CV temporal e V de Cramér
├── train_model.py                  # Re-treina encoders (.pkl) e modelo XGBoost (.json)
├── img/                            # Banner exclusivo e gráficos das análises
├── store.csv
├── test.csv
├── webapp/
│   ├── handler.py                  # API Flask (GET / e POST /rossmann/predict)
│   ├── rossmann/
│   │   └── Rossmann.py             # Pipeline de limpeza, features e predição
│   ├── model/
│   │   └── model_rossman.json      # Modelo XGBoost treinado
│   └── parameter/                  # Scalers e encoders serializados (.pkl)
└── rossmann-telegram-bot/
    └── rossmann-bot.py             # Bot do Telegram (usa TELEGRAM_TOKEN e ROSSMANN_API_URL)
```

---

## 8. Como Executar Localmente

### 1) Treinar o modelo e gerar os encoders (opcional — requer `train.csv`)
```bash
python train_model.py
```

### 2) Iniciar a API Flask
```bash
python webapp/handler.py
```
A API ficará disponível em `http://127.0.0.1:5000`:
- `GET /` — verificação de saúde (*healthcheck*).
- `POST /rossmann/predict` — recebe uma lista de registros JSON (mesmo formato de `test.csv` + `store.csv`) e retorna os registros com a coluna `prediction`.

### 3) Testar a API com Python
```python
import pandas as pd
import requests

test = pd.read_csv('test.csv')
store = pd.read_csv('store.csv')
df = test.merge(store, on='Store', how='left')
df = df[(df['Store'] == 22) & (df['Open'] != 0) & (~df['Open'].isna())].drop('Id', axis=1)

resp = requests.post(
    'http://127.0.0.1:5000/rossmann/predict',
    data=df.to_json(orient='records'),
    headers={'Content-Type': 'application/json'},
)
pred_df = pd.DataFrame(resp.json())
print('Previsão total 6 semanas (Loja 22):', round(pred_df['prediction'].sum(), 2))
```

### 4) Executar o Bot do Telegram (opcional)
```bash
export TELEGRAM_TOKEN="seu_token_aqui"
export ROSSMANN_API_URL="http://127.0.0.1:5000/rossmann/predict"
python rossmann-telegram-bot/rossmann-bot.py
```

---

## 9. Próximos Passos
- Adicionar *lags* de vendas e médias móveis por loja para reduzir ainda mais o MAPE.
- Testar `LightGBM` e `CatBoost` na mesma validação cruzada temporal.
- Criar um dashboard web interativo consumindo `POST /rossmann/predict` e adicionar testes automatizados com `pytest`.
