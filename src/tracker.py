import csv
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
import cv2

def track_video(video_path, model_path='best.pt'):
    """Tracks objects in a video and returns the trajectory data."""
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    results = model.track(source=video_path, tracker='bytetrack.yaml', stream=True, verbose=False)

    trajectory_data = []
    frame_number = 0
    for r in tqdm(results, total=total_frames, desc="Tracking Progress"): 
        frame_number += 1
        boxes = r.boxes
        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
            xyxys = boxes.xyxy.cpu().tolist()
            clss = boxes.cls.int().cpu().tolist()
            class_names = r.names

            for track_id, xyxy, cls_id in zip(track_ids, xyxys, clss):
                x_center = (xyxy[0] + xyxy[2]) / 2
                y_center = (xyxy[1] + xyxy[3]) / 2
                class_name = class_names[cls_id]
                trajectory_data.append([frame_number, track_id, class_name, xyxy[0], xyxy[1], xyxy[2], xyxy[3], x_center, y_center])

    columns = ['frame', 'id', 'class', 'x_min', 'y_min', 'x_max', 'y_max', 'x_center', 'y_center']
    df = pd.DataFrame(trajectory_data, columns=columns)
    return df

if __name__ == '__main__':
    video_path = '测试场景4-五车道路口-晴朗下午.mp4'
    output_csv_path = 'trajectories1.csv'
    
    print(f"Starting tracking for {video_path}...")
    trajectory_df = track_video(video_path)
    
    trajectory_df.to_csv(output_csv_path, index=False)
    print(f"Trajectory data saved to {output_csv_path}")