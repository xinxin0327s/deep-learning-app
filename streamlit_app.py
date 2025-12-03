# Streamlit Cloud 入口文件
# 这个文件用于 Streamlit Cloud 部署
import sys
import os

# 添加项目根目录到 Python 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))

# 导入主应用
from src.app import main

# 运行主应用
if __name__ == "__main__":
    main()

