# 场景5：YOLOv8 训练操作指南

> 适用环境：Windows 11，Python 虚拟环境，GPU RTX 3070 Laptop。  
> 当前 GPU 信息：Driver 560.81，CUDA 12.6（`nvidia-smi` 输出）。

---

## 1. CUDA / PyTorch 安装

1. **确认 CUDA 版本**  
   运行 `nvidia-smi`，记录 `CUDA Version`（此处为 12.6）。  
2. **安装匹配的 PyTorch**（示例为 CUDA 12.6）  
   ```powershell
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   ```
3. **安装项目依赖**（包含 Ultralytics YOLOv8）  
   ```powershell
   pip install -r requirements.txt
   ```
4. **验证 GPU 可用**  
   ```powershell
   python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
   ```
   输出应为 `True 12.6` 或 `True 12.1/12.4` 等。

---

## 2. 数据准备（已完成，可自检）

1. KITTI 原始数据路径  
   - 图像：`data/autodrive/raw/data_object_image_2/training/image_2`  
   - 标签：`data/autodrive/raw/data_object_label_2/training/label_2`
2. 运行标签转换脚本（已执行，可复用）  
   ```powershell
   python -m src.modules.autodrive.label_converter
   ```
3. 生成结果  
   - 图片/标签：`data/autodrive/processed/{images,labels}/{train,val,test}`  
   - 数据统计：`data/autodrive/processed/dataset_stats.json`  
   - YOLO 配置：`data/autodrive/processed/yolo_data.yaml`

---

## 3. YOLOv8 训练（明天执行）

> 默认训练 YOLOv8-n（nano），40 epoch 封顶，速度快。可通过参数切换 `n/s/m/l/x`。

1. 命令行入口  
   ```powershell
   python -m src.modules.autodrive.yolo_trainer --model_size n --epochs 30 --batch_size 16
   ```
   - `--model_size s` 可切换到 small 版本；若显存紧张可调小 `--batch_size 8`。
2. 训练输出  
   - Ultralytics log：`models/autodrive/runs/autodrive_yolo/<时间戳>/`
   - 最佳权重：`models/autodrive/saved_models/best_yolo_model.pt`
   - 指标文件：`models/autodrive/training_results.json`（供 UI 展示）
3. 主菜单手动入口（可选）  
   - `python main.py` → 选 `17` → 输入 `y` 确认，随后才会调用训练函数。
4. 训练耗时  
   - `yolov8n` 在 RTX 3070 Laptop 上约 10~20 分钟（30 epoch），视 batch 和 I/O 情况而定。

---

## 4. Streamlit 场景5 UI

1. 启动 Web：`streamlit run src/app.py`
2. 侧边栏选择“🚗 自动驾驶目标检测”后，可看到：  
   - 数据状态（`dataset_stats.json`）  
   - 训练状态（`training_results.json`）  
   - 训练指引（命令提示）  
   - 开发路线规划

---

## 5. 常见问题排查

| 现象 | 可能原因 | 解决方案 |
| --- | --- | --- |
| `ModuleNotFoundError: src` | 直接运行子模块 | 已在相关脚本插入 `sys.path` 修复；建议使用 `python -m ...` |
| `attempted relative import` | 脚本被直接执行 | 同上，已改为绝对导入 |
| `torch.cuda.is_available() == False` | 未装 CUDA 版 PyTorch / 驱动过旧 | 按第 1 节重新安装对应版本 |
| `OOM` | batch 过大 | 降低 `--batch_size` 或使用更小模型（如 `n`） |

---

## 6. 明天执行顺序建议

1. 等场景4训练结束 → 释放 GPU  
2. 激活虚拟环境：`& d:/python-learn/.venv/Scripts/Activate.ps1`  
3. 安装 CUDA 对应 PyTorch → `pip install torch ... cu126`  
4. `pip install -r requirements.txt`  
5. 运行 `python -m src.modules.autodrive.yolo_trainer --model_size n --epochs 30 --batch_size 16`  
6. 训练完成后，可测试场景5 UI 或调用 `AutodrivePredictor` 进行推理

> 若只想导入权重供 UI 演示，可先占位，不依赖训练结果；训练完成后再替换真实权重。

祝训练顺利，如需调整模型/参数再联系我即可。搬砖愉快 🚗💡

