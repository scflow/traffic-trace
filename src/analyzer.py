import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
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

# --- Constants & Configuration ---
MIN_FRAMES = 15  # 至少需要15帧才被视为有效轨迹
MIN_DISPLACEMENT = 30  # 至少需要移动30个像素单位才被视为动态
SMOOTHING_WINDOW = 5  # 滑动平均的窗口大小

# --- Configuration for the Apex Analyzer ---
# “顶点曲率法”的参数
APEX_ANGLE_THRESH_LEFT = -45  # 角度变化小于-45度视为左转 (Y轴向下坐标系)
APEX_ANGLE_THRESH_RIGHT = 45   # 角度变化大于+45度视为右转 (Y轴向下坐标系)
APEX_ANGLE_THRESH_UTURN = 135  # 角度变化大于135度视为掉头
# 如果轨迹点到基准线的最大距离小于此值（像素），则认为轨迹是直的
# 这个值可以设为您场景中一个车道的宽度
APEX_STRAIGHT_THRESHOLD_PIXELS = 15.0 

def filter_static_objects(df):
    """过滤掉静态或帧数过少的对象"""
    grouped = df.groupby('id')
    dynamic_ids = []
    for object_id, group in tqdm(grouped, desc="1/3 Filtering Static Objects"):
        if len(group) < MIN_FRAMES:
            continue
        start_pos = group[['x_center', 'y_center']].iloc[0]
        end_pos = group[['x_center', 'y_center']].iloc[-1]
        displacement = np.linalg.norm(end_pos - start_pos)
        if displacement > MIN_DISPLACEMENT:
            dynamic_ids.append(object_id)
    return df[df['id'].isin(dynamic_ids)]

def smooth_trajectory(df):
    """使用移动平均平滑每个对象的轨迹"""
    df_copy = df.copy()
    def smoother(series):
        return series.rolling(SMOOTHING_WINDOW, min_periods=1).mean()
    df_copy['x_smooth'] = df_copy.groupby('id')['x_center'].transform(smoother)
    df_copy['y_smooth'] = df_copy.groupby('id')['y_center'].transform(smoother)
    return df_copy

def analyze_trajectories(df, method='DTW'):
    """
    分析轨迹的主函数。
    默认使用新的、基于几何分析的 'APEX' 方法。

    Args:
        df (pd.DataFrame): 包含轨迹数据的DataFrame。
        method (str): 要使用的分析方法。可用选项: 'APEX', 'ROBUST'.

    Returns:
        tuple: (平滑后的DataFrame, 包含最终方向的字典)
    """
    print("Step 1: Filtering out static or short-lived objects...")
    df_filtered = filter_static_objects(df)
    
    print("\nStep 2: Smoothing trajectories...")
    df_smoothed = smooth_trajectory(df_filtered.copy())

    print(f"\nStep 3: Analyzing trajectories using '{method}' method...")
    if method == 'APEX':
        final_directions = analyze_turns_apex(df_smoothed)
    elif method == 'ROBUST':
        final_directions = analyze_turns_robust(df_smoothed)
    elif method == 'DTW':
        final_directions = analyze_turns_dtw(df_smoothed)
    else:
        raise ValueError(f"Unknown analysis method: {method}")
    
    print("\nAnalysis complete.")
    return df_smoothed, final_directions

def analyze_turns_apex(df):
    """
    (推荐) 基于几何特征的“顶点曲率法”分析。
    1. 找到轨迹起点和终点构成的“基准线”。
    2. 找到距离该基准线最远的点，作为转弯的“顶点”(Apex)。
    3. 分析由“起点-顶点”和“顶点-终点”构成的两个向量的夹角。
    """
    grouped = df.groupby('id')
    final_directions = {}

    for obj_id, group in tqdm(grouped, desc="3/3 Analyzing Directions (Apex)"):
        points = group[['x_smooth', 'y_smooth']].values
        
        if len(points) < 5:  # 需要足够的点来定义一个有意义的顶点
            continue

        p_start, p_end = points[0], points[-1]

        # --- 核心数学逻辑 ---
        # 1. 寻找转弯顶点 (Apex)
        line_vec = p_end - p_start
        line_norm = np.linalg.norm(line_vec)
        
        # 如果起点和终点几乎重合，则无法定义基准线，跳过
        if line_norm < 1e-6:
            continue

        max_dist = -1
        apex_index = -1

        # 遍历中间点，计算它们到“起点-终点”基准线的垂直距离
        for i in range(1, len(points) - 1):
            point_vec = points[i] - p_start
            # 使用叉积的模来计算平行四边形面积，除以底边长即为高（垂直距离）
            dist = np.abs(np.cross(line_vec, point_vec)) / line_norm
            if dist > max_dist:
                max_dist = dist
                apex_index = i
        
        # 2. 基于顶点进行判断
        # 如果最大偏离距离非常小，说明轨迹就是一条直线
        if max_dist < APEX_STRAIGHT_THRESHOLD_PIXELS:
            final_directions[obj_id] = 'Straight'
            continue
            
        p_apex = points[apex_index]

        # 3. 构建进入向量和离开向量
        vec_in = p_apex - p_start
        vec_out = p_end - p_apex

        if np.linalg.norm(vec_in) < 1e-6 or np.linalg.norm(vec_out) < 1e-6:
            continue

        # 4. 计算并归一化角度差
        angle_in = np.arctan2(vec_in[1], vec_in[0])
        angle_out = np.arctan2(vec_out[1], vec_out[0])

        angle_diff = angle_out - angle_in
        if angle_diff > np.pi: angle_diff -= 2 * np.pi
        elif angle_diff < -np.pi: angle_diff += 2 * np.pi
        
        angle_diff_deg = np.degrees(angle_diff)

        # 5. 根据角度差做出最终判断 (针对Y轴向下坐标系)
        if abs(angle_diff_deg) > APEX_ANGLE_THRESH_UTURN:
            final_directions[obj_id] = 'U-Turn'
        elif angle_diff_deg > APEX_ANGLE_THRESH_RIGHT:
            final_directions[obj_id] = 'Right'
        elif angle_diff_deg < APEX_ANGLE_THRESH_LEFT:
            final_directions[obj_id] = 'Left'
        else:
            final_directions[obj_id] = 'Straight'

    return final_directions


def analyze_turns_dtw(df):
    """
    (New) 'DTW' method based on Dynamic Time Warping.
    1. Loads a pre-trained model of reference trajectories.
    2. Preprocesses the input trajectory (resample, normalize).
    3. Compares the trajectory to references using DTW to find the best match.
    """
    try:
        recognizer = Recognizer()
        recognizer.load_model('models/trace_recognize.pkl')
    except FileNotFoundError:
        print("\nError: DTW model 'models/trace_recognize.pkl' not found.")
        print("Please run 'python datamake/train_model.py' to create it first.")
        return {}

    grouped = df.groupby('id')
    final_directions = {}
    turn_bias = 2.5 # Bias to prefer turns, as 'straight' can be over-represented.

    for obj_id, group in tqdm(grouped, desc="3/3 Analyzing Directions (DTW)"):
        points = group[['x_smooth', 'y_smooth']].values
        
        if len(points) < 2:
            continue

        # The recognizer handles its own preprocessing. Pass the turn_bias.
        predicted_category, distance, all_distances = recognizer.recognize_trajectory(points, turn_bias=turn_bias)

        # If the best match is straight, check if a turn is a close second
        if 'straight' in predicted_category:
            turn_distances = {k: v for k, v in all_distances.items() if 'straight' not in k}
            if turn_distances:
                second_best_category = min(turn_distances, key=turn_distances.get)
                second_best_distance = turn_distances[second_best_category]
                # If the straight distance is not much better than the best turn, classify as turn
                if distance > 0 and second_best_distance / distance < 2.0:
                    predicted_category = second_best_category
        
        # Map the recognizer's output to our standard directions
        # This is flexible if the recognizer uses different category names
        if 'left' in predicted_category:
            final_directions[obj_id] = 'Left'
        elif 'right' in predicted_category:
            final_directions[obj_id] = 'Right'
        elif 'straight' in predicted_category:
            final_directions[obj_id] = 'Straight'
        else:
            final_directions[obj_id] = 'Unknown' # Or some other default

    return final_directions

def analyze_turns_robust(df):
    """
    (旧方法) 通过比较轨迹的入口和出口主向量来判断方向。
    """
    grouped = df.groupby('id')
    final_directions = {}

    for obj_id, group in tqdm(grouped, desc="3/3 Analyzing Directions (Robust)"):
        points = group[['x_smooth', 'y_smooth']].values
        if len(points) < MIN_FRAMES // 2: continue

        segment_len = max(3, len(points) // 3)
        entry_segment = points[:segment_len]
        exit_segment = points[-segment_len:]
        vec_in = entry_segment[-1] - entry_segment[0]
        vec_out = exit_segment[-1] - exit_segment[0]

        if np.linalg.norm(vec_in) < 1e-6 or np.linalg.norm(vec_out) < 1e-6: continue

        angle_in = np.arctan2(vec_in[1], vec_in[0])
        angle_out = np.arctan2(vec_out[1], vec_out[0])

        angle_diff = angle_out - angle_in
        if angle_diff > np.pi: angle_diff -= 2 * np.pi
        elif angle_diff < -np.pi: angle_diff += 2 * np.pi
        
        angle_diff_deg = np.degrees(angle_diff)

        ROBUST_ANGLE_THRESH_LEFT = -45
        ROBUST_ANGLE_THRESH_RIGHT = 45
        ROBUST_ANGLE_THRESH_UTURN = 135

        if abs(angle_diff_deg) > ROBUST_ANGLE_THRESH_UTURN:
            final_directions[obj_id] = 'U-Turn'
        elif angle_diff_deg > ROBUST_ANGLE_THRESH_RIGHT:
            final_directions[obj_id] = 'Right'
        elif angle_diff_deg < ROBUST_ANGLE_THRESH_LEFT:
            final_directions[obj_id] = 'Left'
        else:
            final_directions[obj_id] = 'Straight'

    return final_directions


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Analyze vehicle trajectories.')
    parser.add_argument('input_csv', type=str, help='Path to the input CSV file (e.g., trajectories.csv)')
    parser.add_argument('--method', type=str, default='DTW', choices=['APEX', 'ROBUST', 'DTW'],
                        help='The analysis method to use.')

    args = parser.parse_args()

    try:
        raw_df = pd.read_csv(args.input_csv)
        smoothed_df, final_directions = analyze_trajectories(raw_df, method=args.method)
        
        print(f"\n--- Final Object Directions (using {args.method}) ---")
        if not final_directions:
            print("No objects were analyzed or the analysis returned no results.")
        else:
            for obj_id, direction in sorted(final_directions.items()):
                print(f"Object ID: {obj_id}, Final Direction: {direction}")

    except FileNotFoundError:
        print(f"Error: Input file not found at '{args.input_csv}'")
    except Exception as e:
        print(f"An error occurred: {e}")
