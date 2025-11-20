import os
import cv2  # 导入 OpenCV
import imageio  # 导入 ImageIO

def create_gif_from_video(video_path, start_time, end_time, output_path, fps=10):
    """
    从视频中提取一个片段并将其保存为 GIF (使用 OpenCV 和 ImageIO)。

    :param video_path: 输入视频的路径。
    :param start_time: 剪辑的开始时间（秒）。
    :param end_time: 剪辑的结束时间（秒）。
    :param output_path: 输出 GIF 的路径。
    :param fps: 输出 GIF 的帧率。
    """
    if not os.path.exists(video_path):
        print(f"错误：找不到视频文件：{video_path}")
        return

    # 创建输出目录（如果不存在）
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("正在处理视频，请稍候...")
    
    # 用来存放 GIF 的帧
    frames = []

    # 使用 OpenCV 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件：{video_path}")
        return
        
    # 获取原视频的帧率
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    # 计算开始和结束的帧号
    start_frame = int(start_time * video_fps)
    end_frame = int(end_time * video_fps)

    # 将视频指针设置到开始帧
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame
    while current_frame < end_frame:
        ret, frame = cap.read()  # 读取一帧
        if not ret:
            print("警告：视频提前结束。")
            break
        
        # OpenCV 读取的颜色通道是 BGR，而 ImageIO 保存 GIF 需要 RGB
        # 所以需要进行颜色空间转换
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        current_frame += 1

    # 释放视频对象
    cap.release()

    if frames:
        # 使用 imageio 将所有收集到的帧写入一个 GIF 文件
        print(f"正在生成 GIF，共 {len(frames)} 帧，目标帧率 {fps}...")
        imageio.mimsave(output_path, frames, fps=fps)
        print(f"GIF 已成功保存到：{output_path}")
    else:
        print("错误：未能从视频中提取任何帧。")


if __name__ == '__main__':
    # 使用示例 (无需更改)
    video_file = 'videos/trajectory_visualization.mp4'
    start = 25
    end = 40
    output_gif = 'docs/demo.gif'

    create_gif_from_video(video_file, start, end, output_gif)