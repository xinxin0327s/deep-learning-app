# 场景5 安装步骤详细指南

## 当前状态
- ✅ 数据集已准备完成（`data/autodrive/processed/`）
- ✅ CUDA 12.6 已检测到（驱动 560.81）
- ❌ PyTorch 当前为 CPU 版本，需要安装 CUDA 版本

---

## 安装步骤

### 步骤1：激活虚拟环境

在 PowerShell 中执行：

```powershell
& D:\python-learn\.venv\Scripts\Activate.ps1
```

激活后，命令提示符前会显示 `(.venv)`。

### 步骤2：检查当前 PyTorch 版本

```powershell
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available())"
```

预期输出：
- PyTorch版本: 2.6.0+cpu（或类似）
- CUDA可用: False

### 步骤3：卸载 CPU 版本的 PyTorch

```powershell
pip uninstall torch torchvision torchaudio -y
```

### 步骤4：安装 CUDA 12.6 版本的 PyTorch

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

**注意**：这个步骤可能需要 5-10 分钟，请耐心等待。下载大小约 2-3 GB。

### 步骤5：安装项目依赖

首先切换到项目目录（如果路径有中文字符问题，可以直接使用完整路径）：

```powershell
cd "D:\python-learn\深度学习综合应用系统"
pip install -r requirements.txt
```

或者如果路径切换有问题，直接使用完整路径：

```powershell
pip install -r "D:\python-learn\深度学习综合应用系统\requirements.txt"
```

### 步骤6：验证安装

```powershell
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print('CUDA版本:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('GPU设备:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

**预期输出**：
- PyTorch版本: 2.x.x+cu126（或类似，包含 cu126）
- CUDA可用: True
- CUDA版本: 12.6（或 12.1/12.4，都可以）
- GPU设备: NVIDIA GeForce RTX 3070 Laptop

---

## 验证 Ultralytics 安装

```powershell
python -c "from ultralytics import YOLO; print('Ultralytics版本:', YOLO.__version__ if hasattr(YOLO, '__version__') else '已安装')"
```

---

## 常见问题

### 问题1：路径包含中文字符无法切换

**解决方案**：使用完整路径直接执行命令，例如：
```powershell
pip install -r "D:\python-learn\深度学习综合应用系统\requirements.txt"
```

### 问题2：pip 安装速度慢

**解决方案**：使用国内镜像源
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 问题3：CUDA 版本不匹配

如果安装后 `torch.cuda.is_available()` 仍为 `False`：
1. 确认驱动版本：`nvidia-smi`
2. 确认 PyTorch 版本包含 `cu126`：`python -c "import torch; print(torch.__version__)"`
3. 重新安装：先卸载再安装

---

## 安装完成后

安装成功后，可以开始训练：

```powershell
cd "D:\python-learn\深度学习综合应用系统"
python -m src.modules.autodrive.yolo_trainer --model_size n --epochs 30 --batch_size 16
```

或者通过主菜单：
```powershell
python main.py
# 然后选择选项 17
```

---

## 下一步

安装完成后，参考 `docs/Scene5_YOLOv8_Training_Guide.md` 进行训练。

