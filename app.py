"""
Flask Web Application for Weather Prediction
Provides a simple web interface for making predictions
"""

from flask import Flask, render_template, request, jsonify
import linear_regression
import decision_tree
import random_forest
import config

app = Flask(__name__)


@app.route('/')
def home():
    """Render the home page with input form"""
    return render_template('index.html', 
                         feature_columns=config.FEATURE_COLUMNS,
                         target_column=config.TARGET_COLUMN)


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get input data from form
        input_data = {}
        for feature in config.FEATURE_COLUMNS:
            value = request.form.get(feature)
            if value is None or value == '':
                return jsonify({'error': f'Missing value for {feature}'}), 400
            input_data[feature] = float(value)
        
        # Get predictions from all three models
        lr_prediction = linear_regression.predict(input_data)
        dt_prediction = decision_tree.predict(input_data)
        rf_prediction = random_forest.predict(input_data)
        
        # Prepare response
        results = {
            'input': input_data,
            'predictions': {
                'Linear Regression': round(lr_prediction, 2),
                'Decision Tree': round(dt_prediction, 2),
                'Random Forest': round(rf_prediction, 2)
            },
            'target': config.TARGET_COLUMN
        }
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/train', methods=['POST'])
def train_models():
    """Train all models (optional endpoint)"""
    try:
        linear_regression.train_model()
        decision_tree.train_model()
        random_forest.train_model()
        return jsonify({'message': 'All models trained successfully!'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Train models on startup if they don't exist
    import os
    if not os.path.exists('models'):
        print("Training models for the first time...")
        linear_regression.train_model()
        decision_tree.train_model()
        random_forest.train_model()
    
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.DEBUG_MODE)
