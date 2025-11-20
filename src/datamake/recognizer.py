import numpy as np
import pickle
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.interpolate import interp1d

class Recognizer:
    def __init__(self):
        self.reference_trajectories = None

    def load_model(self, model_path='models/trace_recognize.pkl'):
        with open(model_path, 'rb') as f:
            self.reference_trajectories = pickle.load(f)

    def preprocess_trajectory(self, trajectory, num_points=100):
        if len(trajectory) < 2:
            return np.zeros((num_points, 2))

        distance = np.cumsum(np.sqrt(np.sum(np.diff(trajectory, axis=0)**2, axis=1)))
        if distance.size == 0:
            return np.zeros((num_points, 2))
        distance = np.insert(distance, 0, 0) / distance[-1]

        interpolator = interp1d(distance, trajectory, kind='linear', axis=0)
        alpha = np.linspace(0, 1, num_points)
        resampled_trajectory = interpolator(alpha)

        resampled_trajectory -= resampled_trajectory[0]

        if len(resampled_trajectory) > 1:
            end_point = resampled_trajectory[-1]
            angle = np.arctan2(end_point[1], end_point[0])
            rotation_matrix = np.array([[np.cos(-angle), -np.sin(-angle)],
                                        [np.sin(-angle), np.cos(-angle)]])
            resampled_trajectory = np.dot(resampled_trajectory, rotation_matrix.T)

        max_val = np.max(np.abs(resampled_trajectory))
        if max_val > 0:
            scaled_trajectory = resampled_trajectory / max_val
        else:
            scaled_trajectory = resampled_trajectory

        return scaled_trajectory

    def recognize_trajectory(self, new_trajectory, turn_bias=1.0):
        preprocessed_new = self.preprocess_trajectory(new_trajectory)
        
        distances = {}
        for category, ref_traj in self.reference_trajectories.items():
            distance, path = fastdtw(preprocessed_new, ref_traj, dist=euclidean)
            if category in ['left_turn', 'right_turn']:
                distance /= turn_bias
            distances[category] = distance
        
        if not distances:
            return None, float('inf'), {}

        best_match = min(distances, key=distances.get)
        min_distance = distances[best_match]
                
        return best_match, min_distance, distances