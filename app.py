from flask import Flask, jsonify, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load('model.pkl')
features = joblib.load('features.pkl')
accounts = pd.read_csv('processed_accounts.csv')

@app.route('/')
def home():
    return "Mule Account Detection API. Use /predict/<account_id> to get prediction."

@app.route('/predict/<account_id>')
def predict(account_id):
    acc_data = accounts[accounts['account_id'] == account_id]
    if acc_data.empty:
        return jsonify({'error': 'Account not found'})
    X = acc_data[features]
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return jsonify({
        'account_id': account_id,
        'prediction': 'Mule' if pred == 1 else 'Legitimate',
        'probability': float(prob)
    })

if __name__ == '__main__':
    app.run(debug=True)