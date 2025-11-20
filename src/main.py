import argparse
import pandas as pd
import tracker
import analyzer
import exporter

def main():
    parser = argparse.ArgumentParser(description='Object Tracking, Analysis, and Exporting Pipeline.')
    parser.add_argument('--video', type=str, default="videos/test.mp4", help='Path to the input video file.')
    parser.add_argument('--model', type=str, default="models/track_11n.pt", help='Path to the YOLOv8 model file.')
    parser.add_argument('--output_traj_csv', type=str, default='output/trajectories.csv', help='Path to save the trajectory data.')
    parser.add_argument('--output_stats_csv', type=str, default='output/direction_statistics.csv', help='Path to save the statistics CSV.')
    parser.add_argument('--output_video', type=str, default='videos/trajectory_visualization.mp4', help='Path to save the output video.')
    parser.add_argument('--template_csv', type=str, default='config/template.csv', help='Path to the template CSV for statistics.')
    parser.add_argument('--class_map', type=str, default='config/class_mapping.yaml', help='Path to the class mapping YAML file.')
    parser.add_argument('--skip_tracking', action='store_true', help='Skip the tracking step and load trajectories from CSV.')
    parser.add_argument('--skip_analysis', action='store_true', help='Skip the analysis step.')
    parser.add_argument('--skip_export', action='store_true', help='Skip the export step.')

    args = parser.parse_args()

    trajectory_df = None

    # 1. Tracking Step
    if not args.skip_tracking:
        print("--- Running Tracking ---")
        trajectory_df = tracker.track_video(
            video_path=args.video,
            model_path=args.model
        )
        trajectory_df.to_csv(args.output_traj_csv, index=False)
        print(f"Tracking complete. Trajectories saved to {args.output_traj_csv}")
    elif not args.skip_analysis: # If skipping tracking, we need to load data for analysis
        print(f"--- Loading Trajectories from {args.output_traj_csv} ---")
        try:
            trajectory_df = pd.read_csv(args.output_traj_csv)
        except FileNotFoundError:
            print(f"Error: Trajectory file not found at {args.output_traj_csv}. Cannot proceed without tracking or a valid trajectory file.")
            return

    # 2. Analysis Step
    final_directions = None
    if not args.skip_analysis:
        if trajectory_df is not None:
            print("--- Running Analysis ---")
            # The analyzer returns the smoothed_df and directions, we'll pass the df to the exporter
            trajectory_df, final_directions = analyzer.analyze_trajectories(trajectory_df)
            print("Analysis complete.")
        else:
            print("Skipping analysis because no trajectory data is available.")

    # 3. Exporting Step
    if not args.skip_export:
        if trajectory_df is not None and final_directions is not None:
            print("--- Running Export ---")
            class_mapping = exporter.load_class_mapping(args.class_map)
            
            # Export statistics
            exporter.write_statistics_to_csv(
                df=trajectory_df,
                final_directions=final_directions,
                class_mapping=class_mapping,
                template_path=args.template_csv,
                output_path=args.output_stats_csv
            )
            
            # Export video
            exporter.visualize_trajectories(
                df=trajectory_df,
                final_directions=final_directions,
                video_path=args.video,
                output_path=args.output_video
            )
            print("Export complete.")
        else:
            print("Skipping export because no analysis data is available.")

    print("--- Pipeline Finished ---")

if __name__ == '__main__':
    main()