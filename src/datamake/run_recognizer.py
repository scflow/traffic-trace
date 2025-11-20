import os
import json
import numpy as np
from recognizer import Recognizer

DATA_DIR = 'datamake/data/'

def load_trajectory(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    points = data['points']
    trajectory = np.array(points)
    return trajectory

if __name__ == '__main__':
    recognizer = Recognizer()
    recognizer.load_model()

    # Example usage with a test file
    test_file = os.path.join(DATA_DIR, 'left_turn_1753352813222.json') # Example file
    if os.path.exists(test_file):
        print(f"\nTesting with file: {test_file}")
        test_trajectory = load_trajectory(test_file)
        
        if len(test_trajectory) > 1:
            predicted_category, distance = recognizer.recognize_trajectory(test_trajectory)
            print(f"Predicted Category: {predicted_category} with distance {distance:.4f}")
        else:
            print("Test trajectory has insufficient points.")
    else:
        print(f"\nTest file not found: {test_file}")

    # Example with another type
    test_file_2 = os.path.join(DATA_DIR, 'right_turn_1753352851665.json') # Example file
    if os.path.exists(test_file_2):
        print(f"\nTesting with file: {test_file_2}")
        test_trajectory_2 = load_trajectory(test_file_2)
        
        if len(test_trajectory_2) > 1:
            predicted_category_2, distance_2 = recognizer.recognize_trajectory(test_trajectory_2)
            print(f"Predicted Category: {predicted_category_2} with distance {distance_2:.4f}")
        else:
            print("Test trajectory has insufficient points.")
    else:
        print(f"\nTest file not found: {test_file_2}")