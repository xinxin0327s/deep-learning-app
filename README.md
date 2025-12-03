# 🧠 深度学习综合应用系统

基于 Streamlit 的多场景深度学习应用平台，集成了5个不同的AI应用场景。

## ✨ 功能特性

- 🌸 **花卉分类** - 5种花卉精准识别（MobileNetV2, ResNet50, VGG16）
- 🚢 **Titanic生存预测** - 深度神经网络预测旅客生存概率
- 👗 **时尚服饰分类** - 10种时尚服饰识别（EfficientNetV2B0, DenseNet121, MobileNetV2）
- 📊 **非线性系统回归预测** - Transformer回归模型
- 🚗 **自动驾驶目标检测** - YOLOv8 实时目标检测

## 🚀 快速开始

### 本地运行

```bash
# 安装依赖
pip install -r requirements.txt

# 运行应用
streamlit run src/app.py
```

### 在线部署

本项目支持部署到 Streamlit Cloud，详见 [部署指南](docs/Streamlit_Cloud_部署指南.md)

## 📁 项目结构

```
├── src/                    # 源代码
│   ├── app.py              # Streamlit 主应用
│   ├── config.py           # 配置文件
│   ├── database.py         # 数据库接口
│   └── modules/            # 各场景模块
├── models/                  # 训练好的模型
├── data/                    # 数据集
├── docs/                    # 文档
└── requirements.txt        # 依赖列表
```

## 🛠️ 技术栈

- **前端框架**: Streamlit
- **深度学习**: TensorFlow, Keras, Ultralytics YOLO
- **数据处理**: Pandas, NumPy, OpenCV
- **数据库**: MySQL
- **可视化**: Matplotlib, Seaborn

## 📝 使用说明

1. 选择左侧的应用场景
2. 上传数据或输入参数
3. 查看预测结果和历史记录

## 📄 许可证

本项目用于学习和教学目的。

## 👥 开发团队

- 项目经理 & 产品经理: 汪明鑫
- 系统工程师 & 软件工程师: 丁宇
- UCD工程师 & 测试工程师: 马洋

