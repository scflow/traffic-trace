import cv2
import os
from tqdm import tqdm

# 定义视频文件和XML文件夹的映射关系
# 注意：路径中的反斜杠需要转义，或者使用原始字符串
video_xml_map = {
    '16': '16.mp4',
    '17': '17.mp4',
    '18': '18.mp4'
}

# 定义XML标签所在的根目录
xml_base_path = './'

# 定义输出图片的根目录
output_image_folder = './dataset/images'

# 创建输出目录（如果不存在）
os.makedirs(output_image_folder, exist_ok=True)

print(f"输出目录 '{output_image_folder}' 已创建或已存在。")

# 遍历映射关系
for scene_id, video_path in video_xml_map.items():
    xml_folder_path = os.path.join(xml_base_path, scene_id)

    # 检查视频文件和XML文件夹是否存在
    if not os.path.exists(video_path):
        print(f"错误：视频文件未找到 -> {video_path}")
        continue
    if not os.path.exists(xml_folder_path):
        print(f"错误：XML文件夹未找到 -> {xml_folder_path}")
        continue

    print(f"\n正在处理场景: {scene_id}，视频: {os.path.basename(video_path)}")

    # 获取XML文件列表
    xml_files = [f for f in os.listdir(xml_folder_path) if f.endswith('.xml')]

    if not xml_files:
        print(f"警告：在 {xml_folder_path} 中没有找到XML文件。")
        continue

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 -> {video_path}")
        continue

    # 使用tqdm显示进度条
    for xml_file in tqdm(xml_files, desc=f"提取帧 (场景 {scene_id})"):
        # 从XML文件名中解析帧号（去掉.xml后缀并转换为整数）
        try:
            frame_number = int(os.path.splitext(xml_file)[0])
        except ValueError:
            print(f"警告：无法从 '{xml_file}' 解析帧号，已跳过。")
            continue

        # 设置视频捕获到指定帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

        # 读取该帧
        ret, frame = cap.read()

        if ret:
            # 构建输出图片的文件名
            output_image_name = f"{scene_id}_{os.path.splitext(xml_file)[0]}.jpg"
            output_image_path = os.path.join(output_image_folder, output_image_name)

            # 保存图片
            cv2.imwrite(output_image_path, frame)
        else:
            print(f"警告：无法从视频 '{video_path}' 读取第 {frame_number} 帧。")

    # 释放视频捕获对象
    cap.release()

print("\n所有场景的图像帧提取完成！")