# Rossmann Store Sales Prediction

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

## 3. Principais Insights de Negócio (EDA)

Durante a Análise Exploratória dos Dados ([M04](m4_v01_Analise-Exploratória-Copy1.ipynb)), foram testadas hipóteses de negócio:

| Hipótese | Descrição | Resultado | Insight |
| :--- | :--- | :---: | :--- |
| **H2** | Lojas com competidores mais próximos deveriam vender menos | **Falsa** | Lojas com concorrentes mais próximos **vendem mais** (estão em polos comerciais mais movimentados). |
| **H3 / H4 / H6** | Concorrentes antigos ou promoções prolongadas/consecutivas vendem mais | **Falsas** | O efeito positivo se desgasta ao longo do tempo. |
| **H10** | Lojas deveriam vender mais depois do dia 10 de cada mês | **Verdadeira** | O volume de vendas é maior na segunda quinzena/após o dia 10. |
| **H11** | Lojas deveriam vender menos nos finais de semana | **Verdadeira** | Há queda clara de vendas nos fins de semana. |
| **H12** | Lojas deveriam vender menos durante feriados escolares | **Verdadeira\*** | Vendem menos na maioria dos feriados escolares, **exceto em julho e agosto**. |

---

## 4. Pipeline de Ciência de Dados (CRISP-DS)

1. **Limpeza e Estatística Descritiva (`M02`)**: análise de tendência central, dispersão, *skewness* e *kurtosis* (identificando, por exemplo, a assimetria gerada pelo preenchimento de `200.000m` em `competition_distance`).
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

### Validação nas últimas 6 semanas (*Single Split*)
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

---

## 6. Estrutura do Repositório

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

## 7. Como Executar Localmente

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

## 8. Próximos Passos
- Adicionar *lags* de vendas e médias móveis por loja para reduzir o MAPE.
- Testar `LightGBM` e `CatBoost` na mesma validação cruzada temporal.
- Criar um dashboard web interativo consumindo `POST /rossmann/predict` e adicionar testes automatizados com `pytest`.
