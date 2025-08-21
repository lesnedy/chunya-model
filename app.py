from flask import Flask, request, jsonify
import joblib
import pandas as pd
from flask_cors import CORS  # To allow requests from your web interface

app = Flask(__name__)
CORS(app)  # Enable CORS

# Load the model once when the server starts
model = joblib.load('simple_economic_predictor.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the JSON data from the request
        data = request.get_json(force=True)

        # Convert the data into a DataFrame with the correct column order
        input_df = pd.DataFrame([data])
        
        # Make a prediction
        prediction = model.predict(input_df)

        # Convert the prediction to a human-readable label
        result = 'High Risk' if prediction[0] == 1 else 'Low Risk'

        # Return the prediction as a JSON response
        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(port=5000)