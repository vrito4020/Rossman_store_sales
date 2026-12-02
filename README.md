# Rossmann Store Sales Prediction

Projeto ponta a ponta de Ciência de Dados para previsão de vendas diárias nas próximas **6 semanas** de lojas da rede farmacêutica **Rossmann**, utilizando **XGBoost Regressor**, validação cruzada temporal, API REST em **Flask** e integração com **Bot do Telegram**.

---

## 1. Problema de Negócio

O CFO da rede Rossmann precisa prever o faturamento de cada loja para as próximas **6 semanas** com o objetivo de planejar o orçamento de reformas.

Os dados históricos incluem informações de vendas diárias, feriados estaduais e escolares, promoções contínuas (`Promo`, `Promo2`), distância de concorrentes e características de cada loja (`StoreType`, `Assortment`).

---

## 2. Estratégia da Solução (CRISP-DS)

1. **Descrição e Limpeza dos Dados**: tratamento de valores ausentes com regras de negócio (`competition_distance`, `competition_open_since`, `promo2_since`), padronização de colunas e conversão de tipos.
2. **Feature Engineering e Hipóteses**: criação de atributos temporais, duração da concorrência e promoções (`competition_since_month`, `promo_since_year`) e validação de hipóteses de negócio (ex.: vendas maiores após o dia 10, queda nos finais de semana e feriados escolares fora de julho/agosto).
3. **Preparação dos Dados**:
   - Transformação logarítmica no alvo (`np.log1p(Sales)` / `np.expm1(pred)`).
   - `RobustScaler` para variáveis com *outliers* (`competition_distance`, `competition_since_month`).
   - `MinMaxScaler`, `LabelEncoder` e *Ordinal Encoding* para `assortment`.
   - Transformação cíclica (`sin`/`cos`) para variáveis de calendário (`day_of_week`, `day`, `month`, `week_of_year`).
4. **Seleção de Atributos**: seleção das **20 features** mais relevantes com o algoritmo **Boruta**.
5. **Modelagem e Validação Temporal**: comparação entre *Baseline* (média), Regressão Linear, Random Forest e **XGBoost Regressor** usando validação cruzada temporal em janelas deslizantes de 6 semanas.

---

## 3. Resultados do Modelo (Validação)

| Modelo | MAE | MAPE | RMSE |
| :--- | :---: | :---: | :---: |
| Baseline (Average Model) | 1.354,80 | 45,5% | 1.835,14 |
| Linear Model (CV 5-fold) | 2.077,72 ± 295,95 | 30% ± 2% | 2.945,54 ± 469,14 |
| XGBoost Regressor (Final Deploy) | 896,49 | **13,1%** | 1.315,88 |
| Random Forest Regressor | 680,67 | **10,0%** | 1.013,77 |

> O **XGBoost Regressor** foi escolhido para produção por entregar erro percentual próximo ao Random Forest com um artefato de modelo muito mais leve e rápido para deploy em API.

---

## 4. Estrutura do Projeto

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
├── train_model.py                  # Re-treina encoders e modelo XGBoost (.json)
├── store.csv
├── test.csv
├── webapp/
│   ├── handler.py                  # API Flask (/rossmann/predict)
│   ├── rossmann/
│   │   └── Rossmann.py             # Pipeline de limpeza, features e predição
│   ├── model/
│   │   └── model_rossman.json
│   └── parameter/                  # Scalers e encoders (.pkl)
└── rossmann-telegram-bot/
    └── rossmann-bot.py             # Bot do Telegram (usa TELEGRAM_TOKEN)
```

---

## 5. Como Executar Localmente

### Treinar o modelo e encoders (opcional, requer `train.csv`)
```bash
python train_model.py
```

### Subir a API Flask
```bash
python webapp/handler.py
```
A API ficará disponível em `http://127.0.0.1:5000` com o endpoint `POST /rossmann/predict`.

### Executar o Bot do Telegram
Configure as variáveis de ambiente antes de iniciar:
```bash
export TELEGRAM_TOKEN="seu_token_aqui"
export ROSSMANN_API_URL="http://127.0.0.1:5000/rossmann/predict"
python rossmann-telegram-bot/rossmann-bot.py
```
