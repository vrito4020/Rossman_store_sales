"""Funções auxiliares de avaliação, validação temporal e estatística para o projeto Rossmann."""

import datetime

import numpy as np
import pandas as pd
import scipy.stats as ss
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mean_percentage_error(y: np.ndarray, yhat: np.ndarray) -> float:
    """Calcula o Erro Percentual Médio (MPE) para identificar viés positivo ou negativo."""
    return float(np.mean((y - yhat) / y))


def mean_absolute_percentage_error(y: np.ndarray, yhat: np.ndarray) -> float:
    """Calcula o Erro Percentual Absoluto Médio (MAPE)."""
    return float(np.mean(np.abs((y - yhat) / y)))


def ml_error(model_name: str, y: np.ndarray, yhat: np.ndarray) -> pd.DataFrame:
    """Retorna um DataFrame com MAE, MAPE e RMSE para comparar modelos de regressão."""
    mae = mean_absolute_error(y, yhat)
    mape = mean_absolute_percentage_error(y, yhat)
    rmse = np.sqrt(mean_squared_error(y, yhat))

    return pd.DataFrame(
        {
            'Model Name': model_name,
            'MAE': mae,
            'MAPE': mape,
            'RMSE': rmse,
        },
        index=[0],
    )


def cross_validation(
    x_training: pd.DataFrame,
    kfold: int,
    model_name: str,
    model,
    verbose: bool = False,
) -> pd.DataFrame:
    """Executa validação cruzada temporal em janelas deslizantes de 6 semanas."""
    mae_list = []
    mape_list = []
    rmse_list = []

    for k in reversed(range(1, kfold + 1)):
        if verbose:
            print(f'\nKFold Number: {k}')

        # Define janela de 6 semanas (6 * 7 dias) respeitando a ordem temporal
        validation_start_date = x_training['date'].max() - datetime.timedelta(days=k * 6 * 7)
        validation_end_date = x_training['date'].max() - datetime.timedelta(days=(k - 1) * 6 * 7)

        training = x_training[x_training['date'] < validation_start_date]
        validation = x_training[
            (x_training['date'] >= validation_start_date)
            & (x_training['date'] <= validation_end_date)
        ]

        xtraining = training.drop(['date', 'sales'], axis=1)
        ytraining = training['sales']

        xvalidation = validation.drop(['date', 'sales'], axis=1)
        yvalidation = validation['sales']

        m = model.fit(xtraining, ytraining)
        yhat = m.predict(xvalidation)

        # Reverte log1p antes de calcular as métricas na escala real de vendas
        m_result = ml_error(model_name, np.expm1(yvalidation), np.expm1(yhat))

        mae_list.append(m_result['MAE'].iloc[0])
        mape_list.append(m_result['MAPE'].iloc[0])
        rmse_list.append(m_result['RMSE'].iloc[0])

    return pd.DataFrame(
        {
            'Model Name': model_name,
            'MAE CV': f'{np.mean(mae_list):.2f} +/- {np.std(mae_list):.2f}',
            'MAPE CV': f'{np.mean(mape_list):.2f} +/- {np.std(mape_list):.2f}',
            'RMSE CV': f'{np.mean(rmse_list):.2f} +/- {np.std(rmse_list):.2f}',
        },
        index=[0],
    )


def cramer_v(x: pd.Series, y: pd.Series) -> float:
    """Calcula a correlação V de Cramér (com correção de viés) entre duas variáveis categóricas."""
    cm = pd.crosstab(x, y).to_numpy()
    n = cm.sum()
    r, k = cm.shape

    chi2 = ss.chi2_contingency(cm)[0]
    chi2corr = max(0, chi2 - (k - 1) * (r - 1) / (n - 1))

    kcorr = k - (k - 1) ** 2 / (n - 1)
    rcorr = r - (r - 1) ** 2 / (n - 1)

    return float(np.sqrt((chi2corr / n) / min(kcorr - 1, rcorr - 1)))
