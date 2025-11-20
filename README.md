# 视频目标运动方向判断系统 / Video Object Motion Direction Detection System

[English](README_EN.md) | 简体中文

## 项目简介

本项目是一个基于计算机视觉的交通场景分析系统，能够对道路上的汽车、行人等目标进行实时追踪，并自动判断其运动方向（左转、右转、直行）。

## 效果展示

![效果图](docs/demo.gif)

## 功能特点

- 多目标检测：支持车辆、行人、自行车等多种交通参与者的检测
- 目标追踪：采用 ByteTrack 算法实现稳定的多目标追踪
- 方向判断：基于 DTW 算法的轨迹匹配，准确判断运动方向
- 数据导出：将识别结果按类别分类保存为 CSV 格式

## 技术栈

- 目标检测：YOLO
- 目标追踪：ByteTrack
- 轨迹分析：DTW (Dynamic Time Warping)
- 数据处理：NumPy, OpenCV
- 深度学习框架：PyTorch

## 数据集

本项目使用自建数据集进行训练：

数据集下载地址：[百度网盘](https://pan.baidu.com/s/1R6U5GLduPJsfSZv2Me6EPA?pwd=NEVC)  提取码：NEVC

数据集包含以下类别：
- 自行车 (bike)
- 汽车 (car)
- 客车 (motorcoach)
- 摩托车 (motorcycle)
- 行人 (person)
- 卡车 (truck)

## 安装说明

1. 克隆项目
```bash
git clone [项目地址]
cd trace
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

## 使用说明

1. 数据标注
- 使用 DarkLabel 对视频进行标注
- 将标注数据转换为 YOLO 格式

2. 模型训练
```bash
python src/train/train.py
```

3. 运行检测
```bash
python src/main.py --video [视频路径] --output [输出路径]
```

## 项目结构

```
├── config/          # 配置文件
├── dataset/         # 数据集
├── models/          # 预训练模型
├── src/             # 源代码
│   ├── analyzer.py  # 轨迹分析
│   ├── exporter.py  # 数据导出
│   ├── main.py      # 主程序
│   ├── tracker.py   # 目标追踪
│   ├── train/       # 训练相关
│   └── datamake/    # 手动轨迹标注、训练
└── videos/          # 测试视频
```

## 许可证

[待添加许可证类型]

## 贡献指南

欢迎提交 Issue 和 Pull Request。