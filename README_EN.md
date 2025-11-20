# Video Object Motion Direction Detection System

[简体中文](README.md) | English

## Project Introduction

This project is a computer vision-based traffic scene analysis system that can track targets such as cars and pedestrians on the road in real-time and automatically determine their movement direction (left turn, right turn, straight).

## Demo

![Demo](docs/demo.gif)

## Features

- Multi-object detection: Supports detection of various traffic participants such as vehicles, pedestrians, and bicycles.
- Object tracking: Uses the ByteTrack algorithm to achieve stable multi-object tracking.
- Direction determination: Accurately determines the direction of movement based on trajectory matching with the DTW algorithm.
- Data export: Saves the recognition results classified by category in CSV format.

## Technology Stack

- Object Detection: YOLO
- Object Tracking: ByteTrack
- Trajectory Analysis: DTW (Dynamic Time Warping)
- Data Processing: NumPy, OpenCV
- Deep Learning Framework: PyTorch

## Dataset

This project uses a self-built dataset for training:

Dataset download link: [百度网盘](https://pan.baidu.com/s/1R6U5GLduPJsfSZv2Me6EPA?pwd=NEVC)  提取码：NEVC

The dataset includes the following categories:
- bike
- car
- motorcoach
- motorcycle
- person
- truck

## Installation

1. Clone the project
```bash
git clone [project_address]
cd trace
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage

1. Data Annotation
- Use DarkLabel to annotate videos.
- Convert annotation data to YOLO format.

2. Model Training
```bash
python src/train/train.py
```

3. Run Detection
```bash
python src/main.py --video [video_path] --output [output_path]
```

## Project Structure

```
├── `config/`: Configuration files
├── `dataset/`: Dataset for training and testing.
├── `models/`: Pre-trained models.
├── `src/`: Source code
    ├── `analyzer.py`: Trajectory analysis
    ├── `exporter.py`: Data export
    ├── `main.py`: Main program
    ├── `tracker.py`: Object tracking
    ├── `train/`: Training related
    ├── `datamake/`: Contains the front-end page and back-end service for manually annotating trajectories. This tool allows users to draw trajectories on videos and save them as JSON files for training the direction recognition model.
├── `videos/`: Test videos
```

## License

[License type to be added]

## Contribution Guidelines

Issues and Pull Requests are welcome.