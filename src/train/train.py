from ultralytics import YOLO
import os

MODEL_NAME = r'E:\trace\best.pt'

# 2. 数据集配置文件
# 这个文件由 convert_labels.py 生成
DATASET_YAML = './dataset/dataset.yaml'

# 3. 训练参数
EPOCHS = 100  # 训练轮次
BATCH_SIZE = 32 # 每批次处理的图片数量，根据你的显存大小调整
IMG_SIZE = 640 # 输入网络模型的图片尺寸

# --- 脚本开始 ---

def main():
    # 检查数据集配置文件是否存在
    if not os.path.exists(DATASET_YAML):
        print(f"错误: 数据集配置文件 '{DATASET_YAML}' 未找到。")
        print("请先运行 convert_labels.py 来生成该文件。")
        return

    # 加载预训练模型
    # 如果本地没有 'yolov8s.pt'，Ultralytics会自动下载
    print(f"正在加载预训练模型: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)

    print("\n开始模型训练...")
    print(f"  - 数据集: {DATASET_YAML}")
    print(f"  - 训练轮次 (Epochs): {EPOCHS}")
    print(f"  - 批次大小 (Batch Size): {BATCH_SIZE}")
    print(f"  - 图像尺寸 (Image Size): {IMG_SIZE}")
    print("\n训练日志和结果将保存在 'runs/train' 目录下。")

    # 启动训练
    try:
        model.train(
            data=DATASET_YAML,
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            imgsz=IMG_SIZE,
        )
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        print("请检查你的环境配置和文件路径是否正确。")

    print("\n训练完成！模型和结果已保存在 'runs/train' 目录下。")

if __name__ == '__main__':
    main()