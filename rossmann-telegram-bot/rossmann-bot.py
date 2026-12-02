"""Bot do Telegram que consulta a API Rossmann e responde com a previsão de 6 semanas por loja."""

import requests
import json
import pandas as pd
import os

from flask import Flask, request, Response

token = os.environ.get('TELEGRAM_TOKEN', '')
API_URL = os.environ.get('ROSSMANN_API_URL', 'http://127.0.0.1:5000/rossmann/predict')


def send_message(chat_id, text):
    """Envia uma mensagem de texto para o usuário no Telegram."""
    url = 'https://api.telegram.org/bot{}'.format(token)
    url = url + '/sendMessage?chat_id={}'.format(chat_id)
    
    r = requests.post(url, json={'text': text})
    print('Status code {}'.format(r.status_code))
    
    return None


def load_dataset(store_id):
    """Carrega e prepara os dados futuros da loja informada em formato JSON."""
    df10 = pd.read_csv('test.csv')
    df_store_raw = pd.read_csv('store.csv')

    df_test = pd.merge(df10, df_store_raw, how='left', on='Store')
    df_test = df_test[df_test['Store'] == store_id]
    
    if not df_test.empty:
        # Remove dias em que a loja estará fechada
        df_test = df_test[df_test['Open'] != 0]
        df_test = df_test[~df_test['Open'].isnull()]
        df_test = df_test.drop('Id', axis=1)

        data = json.dumps(df_test.to_dict(orient='records'))
    else:
        data = 'error'
    
    return data


def predict(data):
    """Envia os dados da loja para a API de predição e retorna o DataFrame com as previsões."""
    url = API_URL
    header = {'Content-type': 'application/json'}
 
    r = requests.post(url, data=data, headers=header)
    print(f'Status Code {r.status_code}')

    d1 = pd.DataFrame(r.json(), columns=r.json()[0].keys())

    return d1


def parse_message(message):
    """Extrai o chat_id e o número da loja a partir da mensagem recebida do Telegram."""
    chat_id = message['message']['chat']['id']
    store_id = message['message']['text']

    store_id = store_id.replace('/', '')

    try:
        store_id = int(store_id)
    
    except ValueError:
        store_id = 'error'
    
    return chat_id, store_id

#API initialize
app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        message = request.get_json()

        chat_id, store_id = parse_message(message)
        
        if store_id != 'error':
            #loading data
            data = load_dataset(store_id)
            
            if data != 'error':
                #prediction
                d1 = predict(data)
                #calculation
                d2 = d1[['store', 'prediction']].groupby('store').sum().reset_index()
                msg = 'The store number {} will sell R${:.2f} in the next 6 weeks.'.format(
                             d2['store'].values[0], 
                             d2['prediction'].values[0])
                #send message
                send_message(chat_id, msg)
                return Response('Ok', status=200) 
            else:
                send_message(chat_id, 'Store is Not Available')
                return Response('Ok', status=200)
                
        else:
            send_message(chat_id, 'Store ID is Wrong')
            return Response('Ok', status=200)
    else:
        return '<h1> Rossmann Telegram BOT </h1>'

if __name__ == '__main__':
    port = os.environ.get('PORT', 5000)
    app.run(host='0.0.0.0', port=port)