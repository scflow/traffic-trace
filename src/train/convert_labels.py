import os
import xml.etree.ElementTree as ET
from tqdm import tqdm
import yaml

# --- 配置 ---
# 输入目录
image_dir = './dataset/images'
xml_base_dir = './'

# 输出目录
label_dir = './dataset/labels'

# 图像尺寸
IMG_WIDTH = 1920
IMG_HEIGHT = 1080

# 边界过滤阈值
BOUNDARY_THRESHOLD = 80

# 类别映射 (请根据你的XML中的实际类别进行修改)
# 脚本会自动从XML中发现所有类别，你可以在这里预定义顺序
CLASS_MAP = {}

# --- 脚本开始 ---

# 创建输出目录
os.makedirs(label_dir, exist_ok=True)

# 1. 发现所有类别
def find_all_classes(xml_root_path, image_files):
    print("正在从XML文件中发现所有类别...")
    classes = set()
    for image_filename in tqdm(image_files, desc="扫描类别"):
        scene_id, frame_num_str = os.path.splitext(image_filename)[0].split('_')
        xml_filename = f"{frame_num_str}.xml"
        xml_path = os.path.join(xml_root_path, scene_id, xml_filename)

        if not os.path.exists(xml_path):
            continue

        try:
            with open(xml_path, 'r', encoding='gbk') as f:
                xml_content = f.read()
            root = ET.fromstring(xml_content)
            for member in root.findall('object'):
                class_name = member.find('name').text
                classes.add(class_name)
        except (ET.ParseError, UnicodeDecodeError) as e:
            print(f"\n错误：解析XML文件时出错: {xml_path}")
            print(f"错误详情: {e}")
            continue
    print(f"发现的类别: {sorted(list(classes))}")
    return {name: i for i, name in enumerate(sorted(list(classes)))}

# 2. 转换函数
def convert_coordinates(size, box):
    # size: (width, height)
    # box: (xmin, xmax, ymin, ymax)
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

# 获取所有图片文件
image_filenames = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]

# 如果CLASS_MAP为空，则自动发现类别
if not CLASS_MAP:
    CLASS_MAP = find_all_classes(xml_base_dir, image_filenames)

# 3. 遍历所有图片并进行转换
print("\n正在转换标签...")

# 初始化统计计数器
total_objects = 0
kept_objects = 0
filtered_objects = 0

for image_filename in tqdm(image_filenames, desc="转换进度"):
    # 构建XML文件路径
    scene_id, frame_num_str = os.path.splitext(image_filename)[0].split('_')
    xml_filename = f"{frame_num_str}.xml"
    xml_path = os.path.join(xml_base_dir, scene_id, xml_filename)

    # 构建输出的label文件路径
    label_filename = os.path.splitext(image_filename)[0] + '.txt'
    label_path = os.path.join(label_dir, label_filename)

    if not os.path.exists(xml_path):
        print(f"警告: 找不到对应的XML文件 {xml_path}，已为空标签文件。")
        # 创建一个空的标签文件，以防万一
        open(label_path, 'w').close()
        continue

    # 解析XML
    try:
        with open(xml_path, 'r', encoding='gbk') as f:
            xml_content = f.read()
        root = ET.fromstring(xml_content)
    except (ET.ParseError, UnicodeDecodeError) as e:
        print(f"\n警告: 解析XML文件失败 {xml_path}，已跳过。错误: {e}")
        open(label_path, 'w').close() # 创建空文件
        continue

    yolo_labels = []
    for member in root.findall('object'):
        total_objects += 1
        class_name = member.find('name').text
        if class_name not in CLASS_MAP:
            print(f"警告: 在 {xml_filename} 中发现未知类别 '{class_name}'，已跳过。")
            continue

        class_id = CLASS_MAP[class_name]

        # 获取边界框坐标
        bndbox = member.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)

        # 应用边界过滤规则
        if (xmin < BOUNDARY_THRESHOLD or ymin < BOUNDARY_THRESHOLD or
            xmax > IMG_WIDTH - BOUNDARY_THRESHOLD or ymax > IMG_HEIGHT - BOUNDARY_THRESHOLD):
            filtered_objects += 1
            continue  # 跳过这个目标

        # 转换为YOLO格式
        yolo_box = convert_coordinates((IMG_WIDTH, IMG_HEIGHT), (xmin, xmax, ymin, ymax))
        yolo_labels.append(f"{class_id} {' '.join(map(str, yolo_box))}")
        kept_objects += 1

    # 写入YOLO标签文件
    with open(label_path, 'w') as f:
        f.write('\n'.join(yolo_labels))

print("标签转换完成！")

# 打印统计结果
print("\n--- 转换统计 ---")
print(f"总共处理的目标数: {total_objects}")
print(f"保留的目标数: {kept_objects}")
print(f"因边界规则被过滤的目标数: {filtered_objects}")
if total_objects > 0:
    filter_rate = (filtered_objects / total_objects) * 100
    print(f"过滤率: {filter_rate:.2f}%")


# 4. 创建 dataset.yaml 文件
dataset_yaml_content = {
    'path': '../dataset',  # 数据集根目录（相对于yolov5/yolov8项目目录）
    'train': 'train.txt',  # 训练集图片路径列表
    'val': 'val.txt',      # 验证集图片路径列表
    'nc': len(CLASS_MAP),
    'names': list(CLASS_MAP.keys())
}

dataset_yaml_path = os.path.join(r'e:\15\output\dataset', 'dataset.yaml')
with open(dataset_yaml_path, 'w', encoding='utf-8') as f:
    yaml.dump(dataset_yaml_content, f, allow_unicode=True, sort_keys=False)

print(f"\n'dataset.yaml' 已创建于 {dataset_yaml_path}")