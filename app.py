from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
from datetime import datetime, timedelta
import os

app = Flask(__name__)
CORS(app)

MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

class WastePredictor:
    def __init__(self):
        self.model = LinearRegression()
        self.bin_id = None
        
    def train_model(self, data):
        df = pd.DataFrame(data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')
        df['hours_elapsed'] = (df['timestamp'] - df['timestamp'].iloc[0]).dt.total_seconds() / 3600
        
        X = df[['hours_elapsed']].values
        y = df['fill_level'].values
        
        self.model.fit(X, y)
        self.bin_id = df['bin_id'].iloc[0]
        
        y_pred = self.model.predict(X)
        mae = np.mean(np.abs(y - y_pred))
        
        return {
            'bin_id': self.bin_id,
            'fill_rate': float(self.model.coef_[0]),
            'mae': float(mae),
            'data_points': len(df)
        }
    
    def predict(self, current_level):
        fill_rate = self.model.coef_[0]
        
        if current_level >= 100:
            return {
                'predicted_time': datetime.now().isoformat(),
                'hours_until_full': 0,
                'days_until_full': 0,
                'fill_rate': float(fill_rate),
                'status': 'full'
            }
        
        if fill_rate <= 0:
            return {
                'predicted_time': None,
                'hours_until_full': None,
                'days_until_full': None,
                'fill_rate': float(fill_rate),
                'status': 'error'
            }
        
        remaining = 100 - current_level
        hours_until_full = remaining / fill_rate
        predicted_time = datetime.now() + timedelta(hours=hours_until_full)
        
        if hours_until_full < 24:
            status = 'critical'
        elif hours_until_full < 48:
            status = 'warning'
        else:
            status = 'normal'
        
        return {
            'predicted_time': predicted_time.isoformat(),
            'hours_until_full': round(hours_until_full, 2),
            'days_until_full': round(hours_until_full / 24, 2),
            'fill_rate': round(fill_rate, 4),
            'status': status
        }
    
    def save(self, filename):
        joblib.dump({'model': self.model, 'bin_id': self.bin_id}, filename)
    
    @staticmethod
    def load(filename):
        data = joblib.load(filename)
        predictor = WastePredictor()
        predictor.model = data['model']
        predictor.bin_id = data['bin_id']
        return predictor

models = {}

def get_model_path(bin_id):
    return os.path.join(MODEL_DIR, f'{bin_id}_model.pkl')

def load_model(bin_id):
    if bin_id in models:
        return models[bin_id]
    
    model_path = get_model_path(bin_id)
    if os.path.exists(model_path):
        models[bin_id] = WastePredictor.load(model_path)
        return models[bin_id]
    
    return None

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'message': 'Waste Management ML API',
        'version': '1.1',
        'endpoints': ['/health', '/train', '/predict', '/models', '/delete']
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/train', methods=['POST'])
def train():
    try:
        body = request.json
        bin_id = body.get('bin_id')
        data = body.get('data')
        
        if not bin_id or not data:
            return jsonify({'error': 'Missing bin_id or data'}), 400
        
        for item in data:
            item['bin_id'] = bin_id
        
        predictor = WastePredictor()
        metrics = predictor.train_model(data)
        
        model_path = get_model_path(bin_id)
        predictor.save(model_path)
        models[bin_id] = predictor
        
        return jsonify({
            'success': True,
            'message': f'Model trained for {bin_id}',
            'metrics': metrics
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        body = request.json
        bin_id = body.get('bin_id')
        current_level = body.get('current_level')
        
        if not bin_id or current_level is None:
            return jsonify({'error': 'Missing bin_id or current_level'}), 400
        
        if current_level < 0 or current_level > 100:
            return jsonify({'error': 'current_level must be between 0 and 100'}), 400
        
        predictor = load_model(bin_id)
        if predictor is None:
            return jsonify({'error': f'Model not found for {bin_id}'}), 404
        
        prediction = predictor.predict(current_level)
        
        return jsonify({
            'success': True,
            'bin_id': bin_id,
            'prediction': prediction
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/models', methods=['GET'])
def list_models():
    model_files = [f.replace('_model.pkl', '') for f in os.listdir(MODEL_DIR) if f.endswith('_model.pkl')]
    return jsonify({'models': model_files}), 200

@app.route('/delete', methods=['POST'])
def delete_model():
    """
    Delete a model by bin_id
    Request body: {"bin_id": "BIN_A"}
    """
    try:
        body = request.json
        bin_id = body.get('bin_id')
        
        if not bin_id:
            return jsonify({'error': 'Missing bin_id'}), 400
        
        model_path = get_model_path(bin_id)
        
        # Check if model exists
        if not os.path.exists(model_path):
            return jsonify({'error': f'Model not found for {bin_id}'}), 404
        
        # Remove from memory cache
        if bin_id in models:
            del models[bin_id]
        
        # Delete file
        os.remove(model_path)
        
        return jsonify({
            'success': True,
            'message': f'Model deleted for {bin_id}'
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f" * Starting Waste ML API on port {port}")
    print(f" * Debug mode: off")
    print(f" * Running on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)