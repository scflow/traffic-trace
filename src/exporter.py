import pandas as pd
import cv2
import numpy as np
import yaml
from collections import defaultdict
from tqdm import tqdm

def load_class_mapping(file_path='class_mapping.yaml'):
    """Load class mapping from a YAML file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)['class_map']
    except (FileNotFoundError, KeyError):
        print(f"Warning: Class mapping file '{file_path}' not found or invalid. Using raw class names.")
        return None

def write_statistics_to_csv(df, final_directions, class_mapping, template_path='1.csv', output_path='direction_statistics.csv'):
    """Writes the turn statistics to a CSV file, based on a template."""
    try:
        template_df = pd.read_csv(template_path)
    except FileNotFoundError:
        print(f"Error: Template file not found at {template_path}")
        return

    stats = defaultdict(lambda: defaultdict(int))
    yolo_name_to_chinese_name = {v['yolo_name']: v['chinese_name'] for k, v in class_mapping.items()} if class_mapping else {}

    object_classes = df.drop_duplicates('id').set_index('id')['class'].to_dict()

    for obj_id, direction in final_directions.items():
        raw_class_name = object_classes.get(obj_id)
        if not raw_class_name:
            continue

        chinese_name = yolo_name_to_chinese_name.get(raw_class_name, raw_class_name)
        
        stats[chinese_name]['总数'] += 1
        if direction == 'Straight':
            stats[chinese_name]['直行'] += 1
        elif direction == 'Left':
            stats[chinese_name]['左转'] += 1
        elif direction == 'Right':
            stats[chinese_name]['右转'] += 1
        else: # Complex
            stats[chinese_name]['复杂'] += 1

    # Fill the template with calculated stats
    for index, row in template_df.iterrows():
        class_name = row['类型'] # Changed from '类别' to '类型'
        if class_name in stats:
            template_df.loc[index, '总数'] = stats[class_name]['总数']
            template_df.loc[index, '直行'] = stats[class_name]['直行']
            template_df.loc[index, '左转'] = stats[class_name]['左转']
            template_df.loc[index, '右转'] = stats[class_name]['右转']
            template_df.loc[index, '复杂'] = stats[class_name]['复杂']
        else:
            template_df.loc[index, ['总数', '直行', '左转', '右转', '复杂']] = 0

    template_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Statistics successfully written to {output_path}")

def visualize_trajectories(df, final_directions, video_path, output_path='trajectory_visualization.mp4'):
    """Visualize trajectories on the source video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    colors = np.random.rand(df['id'].max() + 1, 3) * 255
    trajectories = defaultdict(list)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for frame_count in tqdm(range(total_frames), desc="Visualizing Trajectories"):
        ret, frame = cap.read()
        if not ret:
            break

        current_frame_data = df[df['frame'] == frame_count]

        for _, row in current_frame_data.iterrows():
            obj_id = int(row['id'])
            center = (int(row['x_center']), int(row['y_center']))
            trajectories[obj_id].append(center)

            # Draw trajectory
            if len(trajectories[obj_id]) > 1:
                for i in range(1, len(trajectories[obj_id])):
                    cv2.line(frame, trajectories[obj_id][i-1], trajectories[obj_id][i], colors[obj_id], 2)
            
            # Display ID and final direction
            direction = final_directions.get(obj_id, 'N/A')
            cv2.putText(frame, f"ID: {obj_id} Dir: {direction}", center, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    print(f"Visualization saved to {output_path}")

if __name__ == '__main__':
    # This part requires the analyzer to be run first to generate data,
    # or it needs to load pre-existing trajectory data.
    # For simplicity, we assume trajectories.csv exists and we re-run analysis here.
    from analyzer import analyze_trajectories # Import from the new module

    input_csv_path = 'trajectories.csv'
    video_path = '1.mp4' # Assuming the video is named 1.mp4

    try:
        raw_df = pd.read_csv(input_csv_path)
        class_mapping = load_class_mapping()
        
        # We need to run analysis to get the directions
        smoothed_df, final_directions = analyze_trajectories(raw_df)

        # Now we can use the exporter functions
        write_statistics_to_csv(smoothed_df, final_directions, class_mapping)
        visualize_trajectories(smoothed_df, final_directions, video_path)

    except FileNotFoundError:
        print(f"Error: Input file not found. Please run the tracker first.")
    except ImportError:
        print("Error: Could not import 'analyzer'. Make sure it's in the same directory.")