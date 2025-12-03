import os


def print_project_structure_simple(startpath, exclude_dirs=None, max_depth=4):
    """
    简洁版项目结构输出 - 只显示目录框架

    Args:
        startpath: 项目根路径
        exclude_dirs: 要排除的目录列表
        max_depth: 最大显示深度
    """
    if exclude_dirs is None:
        exclude_dirs = ['.git', '__pycache__', '.idea', '.vscode', 'venv', 'env', '.pytest_cache']

    print("📁 深度学习综合应用系统 - 项目结构")
    print("=" * 50)

    def print_tree(current_path, current_depth=0, is_last=True, prefix=""):
        if current_depth > max_depth:
            return

        # 获取目录名
        dir_name = os.path.basename(current_path)

        # 打印当前目录
        if current_depth == 0:
            print(f"{dir_name}/")
        else:
            connector = "└── " if is_last else "├── "
            print(f"{prefix}{connector}{dir_name}/")

        # 新的前缀
        new_prefix = prefix + ("    " if is_last else "│   ")

        try:
            # 获取所有子目录
            items = sorted([d for d in os.listdir(current_path)
                            if os.path.isdir(os.path.join(current_path, d))
                            and d not in exclude_dirs])

            # 递归打印子目录
            for i, item in enumerate(items):
                is_last_item = i == len(items) - 1
                item_path = os.path.join(current_path, item)
                print_tree(item_path, current_depth + 1, is_last_item, new_prefix)

        except PermissionError:
            pass

    print_tree(startpath)


def print_project_structure_with_files(startpath, exclude_dirs=None, max_depth=4):
    """
    带重要文件的详细项目结构输出

    Args:
        startpath: 项目根路径
        exclude_dirs: 要排除的目录列表
        max_depth: 最大显示深度
    """
    if exclude_dirs is None:
        exclude_dirs = ['.git', '__pycache__', '.idea', '.vscode', 'venv', 'env', '.pytest_cache']

    # 模型文件扩展名
    model_extensions = ['.keras', '.h5', '.pth', '.pt', '.pkl']
    # 图像文件扩展名（只统计结果图，不统计数据图）
    plot_extensions = ['.png', '.jpg', '.jpeg']
    # 数据文件扩展名
    data_extensions = ['.csv']

    print("\n📁 深度学习综合应用系统 - 详细项目结构（含重要文件）")
    print("=" * 60)

    def print_tree_with_files(current_path, current_depth=0, is_last=True, prefix=""):
        if current_depth > max_depth:
            return

        # 获取目录名
        dir_name = os.path.basename(current_path)

        # 打印当前目录
        if current_depth == 0:
            print(f"{dir_name}/")
        else:
            connector = "└── " if is_last else "├── "
            print(f"{prefix}{connector}{dir_name}/")

        # 新的前缀
        new_prefix = prefix + ("    " if is_last else "│   ")

        try:
            # 获取所有条目
            items = os.listdir(current_path)

            # 分离目录和文件
            dirs = []
            files = []

            for item in items:
                item_path = os.path.join(current_path, item)
                if os.path.isdir(item_path):
                    if item not in exclude_dirs:
                        dirs.append(item)
                else:
                    files.append(item)

            # 排序
            dirs.sort()
            files.sort()

            # 过滤重要文件
            important_files = []
            for file in files:
                _, ext = os.path.splitext(file)
                ext = ext.lower()

                # 始终显示Python文件
                if ext == '.py':
                    important_files.append(file)
                # 显示模型文件
                elif ext in model_extensions:
                    important_files.append(file)
                # 显示数据文件
                elif ext in data_extensions:
                    important_files.append(file)
                # 显示曲线图文件（但跳过data目录中的图像）
                elif ext in plot_extensions and 'data' not in current_path:
                    # 只显示results、output等目录中的图像
                    if any(result_dir in current_path for result_dir in
                           ['results', 'output', 'plots', 'figures', 'visualization']):
                        important_files.append(file)
                # 显示配置文件
                elif ext in ['.json', '.yaml', '.yml', '.txt', '.md'] and current_depth <= 2:
                    important_files.append(file)

            # 打印重要文件
            for i, file in enumerate(important_files):
                is_last_file = (i == len(important_files) - 1) and (len(dirs) == 0)
                connector = "└── " if is_last_file else "├── "

                _, ext = os.path.splitext(file)
                ext = ext.lower()

                # 文件图标
                if ext == '.py':
                    icon = "🐍"
                elif ext in model_extensions:
                    icon = "🤖"
                elif ext in data_extensions:
                    icon = "📊"  # 使用图表图标表示CSV文件
                elif ext in plot_extensions:
                    icon = "🖼️"  # 使用图片图标
                elif ext in ['.json', '.yaml', '.yml']:
                    icon = "⚙️"
                elif ext in ['.md', '.txt']:
                    icon = "📝"
                else:
                    icon = "📄"

                print(f"{new_prefix}{connector}{icon} {file}")

            # 递归打印子目录
            for i, dir_item in enumerate(dirs):
                is_last_dir = i == len(dirs) - 1
                item_path = os.path.join(current_path, dir_item)
                print_tree_with_files(item_path, current_depth + 1, is_last_dir, new_prefix)

        except PermissionError:
            pass

    print_tree_with_files(startpath)


def count_important_files(startpath):
    """统计重要文件数量"""
    file_types = {
        '.py': 0,
        '.keras': 0,
        '.h5': 0,
        '.pth': 0,
        '.pt': 0,
        '.pkl': 0,
        '.json': 0,
        '.csv': 0,  # 添加CSV文件统计
        '.png': 0,
        '.jpg': 0,
        '.md': 0,
        '.txt': 0
    }

    for root, dirs, files in os.walk(startpath):
        # 跳过data目录中的图像文件
        if 'data' in root and any(file.endswith(('.jpg', '.png', '.jpeg')) for file in files):
            continue

        dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', '.idea', '.vscode', 'venv', 'env']]

        for file in files:
            _, ext = os.path.splitext(file)
            ext = ext.lower()
            if ext in file_types:
                file_types[ext] += 1

    return file_types


if __name__ == "__main__":
    # 项目根目录 - 修改为你的实际路径
    project_path = "D:\\python-learn\\深度学习综合应用系统"

    if not os.path.exists(project_path):
        print(f"❌ 路径不存在: {project_path}")
        print("请修改 project_path 变量为正确的项目路径")
    else:
        # 打印简洁的项目结构
        print_project_structure_simple(project_path)

        print("\n" + "=" * 50)
        print("📊 重要文件统计:")
        file_stats = count_important_files(project_path)
        for file_type, count in file_stats.items():
            if count > 0:
                print(f"  {file_type}: {count}个文件")

        # 打印带重要文件的详细结构
        print_project_structure_with_files(project_path)

        print("\n" + "=" * 60)
        print("📋 文件类型说明:")
        print("  🐍 Python源代码文件")
        print("  🤖 模型保存文件")
        print("  📊 数据文件(CSV)")
        print("  🖼️  曲线图/结果图")
        print("  ⚙️  配置文件")
        print("  📝 文档文件")
        print("  📄 其他重要文件")