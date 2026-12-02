"""API Flask responsável por receber dados das lojas e retornar previsões de vendas."""

import os
import pandas as pd
import xgboost as xgb
from rossmann.Rossmann import Rossmann
from flask import Flask, request, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Carrega o modelo XGBoost uma única vez na inicialização do servidor
model = xgb.XGBRegressor()
model.load_model(os.path.join(BASE_DIR, 'model', 'model_rossman.json'))

app = Flask(__name__)


@app.route('/', methods=['GET'])
def health():
    """Endpoint de verificação de saúde da API."""
    return {
        'status': 'ok',
        'service': 'Rossmann Store Sales API',
        'endpoint': 'POST /rossmann/predict',
    }


@app.route('/rossmann/predict', methods=['POST'])
def rossmann_predict():
    """Recebe JSON com dados de uma ou mais lojas, aplica o pipeline e retorna as previsões."""
    test_json = request.get_json()

    if test_json:
        # Aceita tanto um único registro (dict) quanto uma lista de registros (list[dict])
        if isinstance(test_json, dict):
            test_raw = pd.DataFrame(test_json, index=[0])
        else:
            test_raw = pd.DataFrame(test_json, columns=test_json[0].keys())

        pipeline = Rossmann()
        df1 = pipeline.data_cleaning(test_raw)
        df2 = pipeline.feature_engeneering(df1)
        df3 = pipeline.data_preparation(df2)
        df_response = pipeline.get_prediction(model, test_raw, df3)

        return Response(df_response, status=200, mimetype='application/json')

    return Response('{}', status=200, mimetype='application/json')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
