"""Script de treinamento do modelo XGBoost e geração dos encoders para produção.

Lê os dados históricos (train.csv e store.csv), aplica o mesmo pipeline de
limpeza e feature engineering da classe Rossmann, ajusta e salva os scalers/
encoders em webapp/parameter/ e treina o XGBRegressor salvando em JSON.
"""

import os
import pickle
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEBAPP_DIR = os.path.join(BASE_DIR, 'webapp')
PARAM_DIR = os.path.join(WEBAPP_DIR, 'parameter')
sys.path.insert(0, WEBAPP_DIR)

from rossmann.Rossmann import Rossmann


def fit_and_save_encoders(df2: pd.DataFrame) -> None:
    """Ajusta e serializa os scalers e encoders usados na preparação dos dados.

    - RobustScaler: usado em variáveis com outliers extremos (ex.: competition_distance).
    - MinMaxScaler: usado em variáveis contínuas sem outliers severos.
    - LabelEncoder: converte store_type ('a', 'b', 'c', 'd') em inteiros.
    """
    os.makedirs(PARAM_DIR, exist_ok=True)
    encoders = {
        'enconding_promo_since_year.pkl': MinMaxScaler().fit(df2[['promo_since_year']].values),
        'enconding_year.pkl': MinMaxScaler().fit(df2[['year']].values),
        'enconding_competition_distance.pkl': RobustScaler().fit(df2[['competition_distance']].values),
        'enconding_competition_since_month.pkl': RobustScaler().fit(df2[['competition_since_month']].values),
        'enconding_store_type.pkl': LabelEncoder().fit(df2['store_type']),
    }
    for filename, enc in encoders.items():
        with open(os.path.join(PARAM_DIR, filename), 'wb') as f:
            pickle.dump(enc, f)


def main() -> None:
    """Executa o fluxo completo de treino e salva o modelo final em webapp/model/."""
    print('Carregando train.csv e store.csv...')
    df_sales = pd.read_csv(os.path.join(BASE_DIR, 'train.csv'), low_memory=False)
    df_store = pd.read_csv(os.path.join(BASE_DIR, 'store.csv'), low_memory=False)
    df_raw = pd.merge(df_sales, df_store, how='left', on='Store')

    # Lojas fechadas ou sem vendas não entram no treino; log1p reduz assimetria do alvo
    df_raw = df_raw[(df_raw['Open'] != 0) & (df_raw['Sales'] > 0)].copy()
    y_train = np.log1p(df_raw['Sales'].values)

    pipeline = Rossmann.__new__(Rossmann)
    print('Executando limpeza e feature engineering...')
    df1 = pipeline.data_cleaning(df_raw)
    df2 = pipeline.feature_engeneering(df1)

    print('Gerando encoders compatíveis com scikit-learn atual...')
    fit_and_save_encoders(df2)

    pipeline = Rossmann(base_path=WEBAPP_DIR)
    x_train = pipeline.data_preparation(df2)

    print(f'Treinando XGBRegressor com {len(x_train)} linhas e {x_train.shape[1]} features...')
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=500,
        learning_rate=0.05,
        max_depth=10,
        subsample=0.7,
        colsample_bytree=0.9,
        tree_method='hist',
        n_jobs=-1,
        random_state=42,
    )
    model.fit(x_train, y_train)

    out_dir = os.path.join(WEBAPP_DIR, 'model')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'model_rossman.json')
    model.save_model(out_path)
    print(f'Modelo salvo com sucesso em: {out_path}')


if __name__ == '__main__':
    main()
