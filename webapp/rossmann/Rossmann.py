import datetime
import math
import os
import pickle

import inflection
import numpy as np
import pandas as pd


class Rossmann:
    """Pipeline de limpeza, feature engineering, preparação e predição para vendas Rossmann."""

    def __init__(self, base_path: str | None = None):
        """Carrega os scalers e encoders ajustados durante o treinamento."""
        if base_path is None:
            base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        param_dir = os.path.join(base_path, 'parameter')

        with open(os.path.join(param_dir, 'enconding_promo_since_year.pkl'), 'rb') as f:
            self.enconding_promo_since_year = pickle.load(f)
        with open(os.path.join(param_dir, 'enconding_competition_distance.pkl'), 'rb') as f:
            self.enconding_competition_distance = pickle.load(f)
        with open(os.path.join(param_dir, 'enconding_year.pkl'), 'rb') as f:
            self.enconding_year = pickle.load(f)
        with open(os.path.join(param_dir, 'enconding_competition_since_month.pkl'), 'rb') as f:
            self.enconding_competition_since_month = pickle.load(f)
        with open(os.path.join(param_dir, 'enconding_store_type.pkl'), 'rb') as f:
            self.enconding_store_type = pickle.load(f)

    def data_cleaning(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """Padroniza nomes de colunas, converte datas e preenche valores ausentes com regras de negócio."""
        columns_old = [
            'Store', 'DayOfWeek', 'Date', 'Open', 'Promo',
            'StateHoliday', 'SchoolHoliday', 'StoreType', 'Assortment',
            'CompetitionDistance', 'CompetitionOpenSinceMonth',
            'CompetitionOpenSinceYear', 'Promo2', 'Promo2SinceWeek',
            'Promo2SinceYear', 'PromoInterval'
        ]
        df_raw = df_raw[columns_old].copy()
        df_raw.columns = [inflection.underscore(c) for c in columns_old]

        df_raw['date'] = pd.to_datetime(df_raw['date'])
        # Ausência de distância indica concorrente muito distante; assume 200.000m
        df_raw['competition_distance'] = df_raw['competition_distance'].apply(
            lambda x: 200000 if pd.isna(x) else x
        )
        # Se não houver data de abertura da concorrência ou Promo2, usa a data da linha
        # para evitar NaN no cálculo de tempo decorrido (resultando em 0)
        df_raw['competition_open_since_month'] = df_raw.apply(
            lambda x: x['date'].month if pd.isna(x['competition_open_since_month']) else x['competition_open_since_month'],
            axis=1,
        )
        df_raw['competition_open_since_year'] = df_raw.apply(
            lambda x: x['date'].year if pd.isna(x['competition_open_since_year']) else x['competition_open_since_year'],
            axis=1,
        )
        df_raw['promo2_since_week'] = df_raw.apply(
            lambda x: x['date'].isocalendar().week if pd.isna(x['promo2_since_week']) else x['promo2_since_week'],
            axis=1,
        )
        df_raw['promo2_since_year'] = df_raw.apply(
            lambda x: x['date'].year if pd.isna(x['promo2_since_year']) else x['promo2_since_year'],
            axis=1,
        )

        month_map = {
            1: 'Jan', 2: 'Fev', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
            7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
        }
        df_raw['promo_interval'] = df_raw['promo_interval'].fillna(0)
        df_raw['month_map'] = df_raw['date'].dt.month.map(month_map)
        df_raw['promo_is'] = df_raw[['promo_interval', 'month_map']].apply(
            lambda x: 0 if x['promo_interval'] == 0 else (1 if x['month_map'] in str(x['promo_interval']).split(',') else 0),
            axis=1,
        )

        df_raw['competition_open_since_month'] = df_raw['competition_open_since_month'].astype('int64')
        df_raw['competition_open_since_year'] = df_raw['competition_open_since_year'].astype('int64')
        df_raw['promo2_since_week'] = df_raw['promo2_since_week'].astype('int64')
        df_raw['promo2_since_year'] = df_raw['promo2_since_year'].astype('int64')

        return df_raw

    def feature_engeneering(self, df2: pd.DataFrame) -> pd.DataFrame:
        """Extrai variáveis de calendário, tempo de competição/promoção e filtra apenas dias abertos."""
        df2 = df2.copy()
        df2['day'] = df2['date'].dt.day
        df2['month'] = df2['date'].dt.month
        df2['year'] = df2['date'].dt.year
        df2['week_of_year'] = df2['date'].dt.isocalendar().week.astype('int64')
        df2['year_week'] = df2['date'].dt.strftime('%Y-%W')

        df2['competition_since'] = df2.apply(
            lambda x: datetime.datetime(year=int(x['competition_open_since_year']), month=int(x['competition_open_since_month']), day=1),
            axis=1,
        )
        df2['competition_since_month'] = ((df2['date'] - df2['competition_since']) / 30).apply(lambda x: x.days).astype(int)

        df2['promo_since'] = df2.apply(
            lambda x: f"{int(x['promo2_since_year'])}-{int(x['promo2_since_week'])}",
            axis=1,
        )
        df2['promo_since'] = df2['promo_since'].apply(
            lambda x: datetime.datetime.strptime(x + '-1', '%Y-%W-%w') - datetime.timedelta(days=7)
        )
        df2['promo_since_year'] = ((df2['date'] - df2['promo_since']) / 7).apply(lambda x: x.days).astype(int)

        df2['assortment'] = df2['assortment'].apply(
            lambda x: 'basic' if x == 'a' else ('extra' if x == 'b' else 'extended')
        )
        df2['state_holiday'] = df2['state_holiday'].apply(
            lambda x: 'public_holiday' if x == 'a' else ('easter_holiday' if x == 'b' else ('christmas' if x == 'c' else 'regular_day'))
        )

        # Lojas fechadas têm venda 0 por definição e não entram na predição do modelo
        df2 = df2[df2['open'] != 0]
        df2 = df2.drop(['open', 'promo_interval', 'month_map'], axis=1)

        return df2

    def data_preparation(self, df5: pd.DataFrame) -> pd.DataFrame:
        """Aplica scalers, encodings cíclicos (seno/cosseno) e seleciona as 20 features do Boruta."""
        df5 = df5.copy()
        df5['promo_since_year'] = self.enconding_promo_since_year.transform(df5[['promo_since_year']].values)
        df5['competition_distance'] = self.enconding_competition_distance.transform(df5[['competition_distance']].values)
        df5['year'] = self.enconding_year.transform(df5[['year']].values)
        df5['competition_since_month'] = self.enconding_competition_since_month.transform(df5[['competition_since_month']].values)

        df5 = pd.get_dummies(df5, prefix=['state_holiday'], columns=['state_holiday'])
        df5['store_type'] = self.enconding_store_type.transform(df5['store_type'])

        # Ordinal Encoding preserva a hierarquia natural do sortimento
        assortment_oe = {'basic': 1, 'extended': 2, 'extra': 3}
        df5['assortment'] = df5['assortment'].map(assortment_oe)

        # Transformação cíclica (seno/cosseno) preserva continuidade temporal (ex.: domingo -> segunda)
        df5['day_of_week_sin'] = df5['day_of_week'].apply(lambda x: np.sin(x * (2. * np.pi / 7)))
        df5['day_of_week_cos'] = df5['day_of_week'].apply(lambda x: np.cos(x * (2. * np.pi / 7)))
        df5['day_sin'] = df5['day'].apply(lambda x: np.sin(x * (2. * np.pi / 30)))
        df5['day_cos'] = df5['day'].apply(lambda x: np.cos(x * (2. * np.pi / 30)))
        df5['month_sin'] = df5['month'].apply(lambda x: np.sin(x * (2. * np.pi / 12)))
        df5['month_cos'] = df5['month'].apply(lambda x: np.cos(x * (2. * np.pi / 12)))
        df5['week_of_year_sin'] = df5['week_of_year'].apply(lambda x: np.sin(x * (2. * np.pi / 52)))
        df5['week_of_year_cos'] = df5['week_of_year'].apply(lambda x: np.cos(x * (2. * np.pi / 52)))

        cols_selected_boruta = [
            'store', 'promo', 'store_type', 'assortment', 'competition_distance',
            'competition_open_since_month', 'competition_open_since_year',
            'promo2', 'promo2_since_week', 'promo2_since_year',
            'competition_since_month', 'promo_since_year',
            'day_of_week_sin', 'day_of_week_cos', 'day_sin', 'day_cos',
            'month_sin', 'month_cos', 'week_of_year_sin', 'week_of_year_cos'
        ]

        return df5[cols_selected_boruta]

    def get_prediction(self, model, original_data: pd.DataFrame, test_data: pd.DataFrame) -> str:
        """Executa a predição e reverte o log1p (expm1) para retornar vendas na escala real em JSON."""
        pred = model.predict(test_data)
        result = original_data.copy()
        result['prediction'] = np.expm1(pred)
        return result.to_json(orient='records', date_format='iso')
