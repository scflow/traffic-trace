import os
import random

# --- 配置 ---
# 数据集图片目录
image_dir = './dataset/images'

# 输出的txt文件路径 (保存在数据集根目录)
dataset_root = './dataset'
train_txt_path = os.path.join(dataset_root, 'train.txt')
val_txt_path = os.path.join(dataset_root, 'val.txt')

# 训练集比例
train_split_ratio = 0.8

# --- 脚本开始 ---

if not os.path.exists(image_dir):
    print(f"错误: 图片目录 '{image_dir}' 不存在。请先运行 extract_frames.py。")
    exit()

# 获取所有图片文件的绝对路径
all_images = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.endswith('.jpg')]

if not all_images:
    print(f"错误: 在 '{image_dir}' 中没有找到图片文件。")
    exit()

# 随机打乱列表
random.shuffle(all_images)

# 计算分割点
split_index = int(len(all_images) * train_split_ratio)

# 分割数据集
train_files = all_images[:split_index]
val_files = all_images[split_index:]

print(f"数据集总数: {len(all_images)}")
print(f"训练集数量: {len(train_files)}")
print(f"验证集数量: {len(val_files)}")

# 写入 train.txt
with open(train_txt_path, 'w') as f:
    for file_path in train_files:
        # 写入相对于项目根目录的相对路径，这是YOLO的常见做法
        # 假设train.py与dataset文件夹同级
        relative_path = os.path.relpath(file_path, os.path.dirname(dataset_root))
        f.write(relative_path.replace('\\', '/') + '\n')

# 写入 val.txt
with open(val_txt_path, 'w') as f:
    for file_path in val_files:
        relative_path = os.path.relpath(file_path, os.path.dirname(dataset_root))
        f.write(relative_path.replace('\\', '/') + '\n')

print(f"\n成功创建 'train.txt' 和 'val.txt' 在目录: {dataset_root}")