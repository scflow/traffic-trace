from flask import Flask, request, jsonify, send_from_directory
import os
import json
import time

app = Flask(__name__)
DATA_DIR = 'data'

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def send_static(path):
    return send_from_directory('.', path)

@app.route('/save_trajectory', methods=['POST'])
def save_trajectory():
    try:
        data = request.get_json()
        trajectory_type = data.get('type', 'unknown')
        points = data.get('points', [])
        timestamp = int(time.time() * 1000)
        
        filename = f"{trajectory_type}_{timestamp}.json"
        filepath = os.path.join(DATA_DIR, filename)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
            
        return jsonify({'status': 'success', 'message': f'Trajectory saved to {filepath}'}), 200
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500