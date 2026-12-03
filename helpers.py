"""Funções auxiliares de avaliação, validação cruzada temporal e estatística.

Centraliza as métricas de regressão (MAE, MAPE, MPE, RMSE), a validação
cruzada respeitando a ordem temporal das vendas e o cálculo do V de Cramér
para correlação entre variáveis categóricas.
"""

import datetime

import numpy as np
import pandas as pd
import scipy.stats as ss
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mean_percentage_error(y: np.ndarray, yhat: np.ndarray) -> float:
    """Calcula o Erro Percentual Médio (MPE).

    Valores positivos indicam que o modelo tende a subestimar as vendas;
    valores negativos indicam tendência a superestimar.
    """
    return float(np.mean((y - yhat) / y))


def mean_absolute_percentage_error(y: np.ndarray, yhat: np.ndarray) -> float:
    """Calcula o Erro Percentual Absoluto Médio (MAPE) para interpretação de negócio."""
    return float(np.mean(np.abs((y - yhat) / y)))


def ml_error(model_name: str, y: np.ndarray, yhat: np.ndarray) -> pd.DataFrame:
    """Consolida MAE, MAPE e RMSE em um DataFrame para comparação entre modelos.

    Args:
        model_name: Nome identificador do modelo avaliado.
        y: Valores reais de vendas (já na escala original, após expm1).
        yhat: Valores previstos pelo modelo (já na escala original).
    """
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
    """Executa validação cruzada temporal em janelas deslizantes de 6 semanas.

    Em séries temporais não se embaralha os dados aleatoriamente para evitar
    vazamento de informação futura. A cada fold, o modelo treina no histórico
    anterior e valida nas 6 semanas (42 dias) seguintes.
    """
    mae_list = []
    mape_list = []
    rmse_list = []

    for k in reversed(range(1, kfold + 1)):
        if verbose:
            print(f'\nKFold Number: {k}')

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

        # Reverte np.log1p aplicado no alvo para medir o erro na escala real de vendas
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
    """Calcula a correlação V de Cramér (com correção de viés) entre duas variáveis categóricas.

    Retorna um valor entre 0 (sem associação) e 1 (associação perfeita).
    """
    cm = pd.crosstab(x, y).to_numpy()
    n = cm.sum()
    r, k = cm.shape

    chi2 = ss.chi2_contingency(cm)[0]
    chi2corr = max(0, chi2 - (k - 1) * (r - 1) / (n - 1))

    kcorr = k - (k - 1) ** 2 / (n - 1)
    rcorr = r - (r - 1) ** 2 / (n - 1)

    return float(np.sqrt((chi2corr / n) / min(kcorr - 1, rcorr - 1)))
