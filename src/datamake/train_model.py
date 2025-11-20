import os
import json
import numpy as np
import pickle
from tslearn.barycenters import dtw_barycenter_averaging
from recognizer import Recognizer  # Import the recognizer to use its preprocessing

DATA_DIR = 'src/datamake/data/'
MODEL_PATH = 'models/trace_recognize.pkl'
def load_trajectory(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    points = data['points']
    trajectory = np.array(points)
    return trajectory

def create_reference_trajectories(data_dir):
    recognizer = Recognizer()  # Create an instance for preprocessing
    reference_trajectories = {}
    categories = ['left_turn', 'right_turn', 'straight']
    
    for category in categories:


        all_trajectories = []
        for filename in os.listdir(data_dir):
            if filename.startswith(category) and filename.endswith('.json'):
                file_path = os.path.join(data_dir, filename)
                try:
                    trajectory = load_trajectory(file_path)
                    if len(trajectory) > 1:
                        # Use the preprocessing method from the Recognizer class
                        preprocessed = recognizer.preprocess_trajectory(trajectory)
                        all_trajectories.append(preprocessed)
                except (json.JSONDecodeError, KeyError):
                    print(f"Skipping invalid file: {filename}")
                    continue
        
        if all_trajectories:
            formatted_trajectories = np.array(all_trajectories)
            print(f"Averaging {len(formatted_trajectories)} trajectories for '{category}'...")
            reference_trajectories[category] = dtw_barycenter_averaging(formatted_trajectories, max_iter=10)
            
    return reference_trajectories

if __name__ == '__main__':
    print("Creating reference trajectories...")
    reference_trajectories = create_reference_trajectories(DATA_DIR)
    print(f"Reference trajectories created for: {list(reference_trajectories.keys())}")

    # Save the reference trajectories to a file
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(reference_trajectories, f)
    print(f"Model saved to {MODEL_PATH}")

    # --- Validation Step ---
    print("\n--- Running Validation ---")
    try:
        recognizer = Recognizer()
        recognizer.load_model(MODEL_PATH)
        
        all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.json')]
        if not all_files:
            print("No data files found for validation.")
        else:
            # Select 5 random files for testing
            test_files = np.random.choice(all_files, size=min(5, len(all_files)), replace=False)

            turn_bias = 1.5
            print(f"Using turn bias: {turn_bias}")
            
            for filename in test_files:
                true_category = "_".join(filename.split('_')[:2])
                file_path = os.path.join(DATA_DIR, filename)
                try:
                    trajectory = load_trajectory(file_path)
                    predicted_category, distance, all_distances = recognizer.recognize_trajectory(trajectory, turn_bias=turn_bias)
                    distances_str = ", ".join([f"{cat}: {dist:.4f}" for cat, dist in sorted(all_distances.items())])
                    print(f"File: {filename}\n  - True: {true_category}\n  - Predicted: {predicted_category}\n  - Distances: {{{distances_str}}}")
                except Exception as e:
                    print(f"Could not test file {filename}: {e}")

    except FileNotFoundError:
        print(f"Could not run validation. Model file '{MODEL_PATH}' not found.")
    except Exception as e:
        print(f"An error occurred during validation: {e}")