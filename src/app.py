import streamlit as st
import sys
import os
import json

# 添加模块路径
sys.path.append(os.path.join(os.path.dirname(__file__)))


def main():
    st.set_page_config(
        page_title="深度学习综合应用系统",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 页面标题
    st.title("🧠 深度学习综合应用系统")
    st.markdown("---")

    # 侧边栏场景选择
    st.sidebar.title("🎯 应用场景")
    st.sidebar.markdown("选择要使用的深度学习应用")

    scene = st.sidebar.selectbox(
        "选择应用场景",
        ["🏠 系统首页", "🌸 花卉分类", "🚢 Titanic生存预测", "👗 时尚服饰分类", "📊 非线性系统回归预测", "🚗 自动驾驶目标检测"]
    )

    # 场景路由
    if scene == "🏠 系统首页":
        show_homepage()
    elif scene == "🌸 花卉分类":
        from modules.flowers import show_flower_interface
        show_flower_interface()
    elif scene == "🚢 Titanic生存预测":
        from modules.titanic.titanic_ui import show_titanic_interface
        show_titanic_interface()
        # 在 scene 路由部分确保时尚服饰正确导入
    elif scene == "👗 时尚服饰分类":
        try:
            from modules.fashion import show_fashion_interface
            show_fashion_interface()
        except ImportError as e:
            st.error(f"❌ 无法加载时尚服饰分类模块: {e}")
            st.info("请确保时尚服饰分类模块已正确配置")
    elif scene == "📊 非线性系统回归预测":
        try:
            from modules.nonlinear import show_nonlinear_interface
            show_nonlinear_interface()
        except ImportError as e:
            st.error(f"❌ 无法加载非线性系统回归预测模块: {e}")
            st.info("请确保非线性系统回归预测模块已正确配置")
    elif scene == "🚗 自动驾驶目标检测":
        from modules.autodrive.autodrive_ui import show_autodrive_interface
        show_autodrive_interface()


def show_homepage():
    """显示系统首页"""
    st.header("🎯 欢迎使用深度学习综合应用系统")

    st.markdown("""
    ### 🌟 系统介绍

    本系统集成了多个深度学习应用场景，为用户提供统一的AI体验平台。
    基于模块化设计，每个场景都可以独立运行和维护。
    """)

    # 自动获取最新的模型准确率
    current_accuracy = get_current_accuracy()

    # 场景介绍卡片
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌸 花卉图像分类")
        if current_accuracy:
            accuracy_value = current_accuracy.get('accuracy', 'N/A')
            best_model = current_accuracy.get('model', 'MobileNetV2')
            st.markdown(f"""
            - **状态**: ✅ 已上线
            - **功能**: 5种花卉精准识别，支持多模型对比
            - **技术**: MobileNetV2 + ResNet50 + VGG16
            - **准确率**: {accuracy_value} (最佳模型: {best_model})
            - **特点**: 实时预测、历史记录、性能分析
            """)
        else:
            st.markdown("""
            - **状态**: ✅ 已上线
            - **功能**: 5种花卉精准识别，支持多模型对比
            - **技术**: MobileNetV2 + ResNet50 + VGG16
            - **准确率**: 请先训练模型
            - **特点**: 实时预测、历史记录、性能分析
            """)

        # 训练状态提示
        if not current_accuracy:
            st.warning("⚠️ 请先训练模型以获得准确率数据")

    with col2:
        st.subheader("🚢 Titanic生存预测")
        # 获取Titanic模型状态
        titanic_status = get_titanic_model_status()
        if titanic_status['trained']:
            st.markdown(f"""
            - **状态**: ✅ 已上线
            - **功能**: 旅客生存概率预测
            - **技术**: 深度神经网络 (3种架构)
            - **准确率**: {titanic_status['best_accuracy']} (最佳模型: {titanic_status['best_model']})
            - **特点**: 特征工程、概率预测、多模型对比
            """)
        else:
            st.markdown("""
            - **状态**: ✅ 已上线
            - **功能**: 旅客生存概率预测
            - **技术**: 深度神经网络 (3种架构)
            - **准确率**: 请先训练模型
            - **特点**: 特征工程、概率预测、多模型对比
            """)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("👗 时尚服饰分类")
        fashion_status = get_fashion_model_status()
        if fashion_status["trained"]:
            st.markdown(f"""
            - **状态**: ✅ 已上线
            - **功能**: 10种时尚服饰精准识别
            - **技术**: EfficientNetV2B0 + DenseNet121 + MobileNetV2
            - **准确率**: {fashion_status['best_accuracy']} (最佳模型: {fashion_status['best_model']})
            - **特点**: 多模型对比分析、批量识别与记录
            """)
        else:
            st.markdown("""
            - **状态**: ✅ 已上线
            - **功能**: 10种时尚服饰精准识别
            - **技术**: EfficientNetV2B0 + DenseNet121 + MobileNetV2
            - **准确率**: 请先训练模型
            - **特点**: 多模型对比分析、批量识别与记录
            """)

    with col4:
        st.subheader("📊 非线性系统回归预测")
        nonlinear_status = get_nonlinear_model_status()
        if nonlinear_status['trained']:
            st.markdown(f"""
            - **状态**: ✅ 已上线
            - **功能**: 多输入多输出非线性系统预测
            - **技术**: Transformer回归模型
            - **精度**: R² = {nonlinear_status['r2_score']:.4f}
            - **特点**: 支持正反向预测、误差可视化评估
            """)
        else:
            st.markdown("""
            - **状态**: ✅ 已上线
            - **功能**: 多输入多输出非线性系统预测
            - **技术**: Transformer回归模型
            - **精度**: 请先训练模型
            - **特点**: 支持正反向预测、误差可视化评估
            """)
    
    col5, _ = st.columns(2)
    
    with col5:
        st.subheader("🚗 自动驾驶目标检测")
        autodrive_status = get_autodrive_status()
        if autodrive_status["trained"]:
            metrics = autodrive_status["metrics"]
            # 处理可能为 None 的指标值，并转为百分比字符串
            def _fmt_pct(value):
                try:
                    if value is None:
                        return "N/A"
                    v = float(value)
                    return f"{v * 100:.2f}%"
                except (TypeError, ValueError):
                    return str(value)

            map50 = _fmt_pct(metrics.get("mAP50"))
            map5095 = _fmt_pct(metrics.get("mAP50-95"))
            st.markdown(
                f"""
                - **状态**: ✅ 已上线
                - **功能**: 道路车辆 / 行人 / 骑行人实时检测
                - **技术**: YOLOv8-n（Ultralytics）
                - **平均检测精度 (mAP50)**: {map50}
                - **综合检测精度 (mAP50-95)**: {map5095}
                - **特点**: 轻量级实时检测、课堂演示友好、支持多指标联动可视化
                """
            )
        else:
            st.markdown(
                """
                - **状态**: 🟡 开发中
                - **功能**: 车辆 / 行人 / 骑行人检测
                - **技术**: YOLOv8
                - **特点**: 完成训练后自动解锁推理体验与多指标监控
                """
            )

    # 系统状态信息
    st.markdown("---")
    st.subheader("📊 系统状态")

    status_col1, status_col2, status_col3, status_col4 = st.columns(4)

    with status_col1:
        if current_accuracy:
            st.success("✅ 花卉模型已训练")
        else:
            st.warning("⚠️ 花卉模型待训练")

    with status_col2:
        titanic_status = get_titanic_model_status()
        if titanic_status['trained']:
            st.success("✅ Titanic模型已训练")
        else:
            st.warning("⚠️ Titanic模型待训练")

    with status_col3:
        # 时尚服饰分类状态（基于训练结果 JSON）
        fashion_status = get_fashion_model_status()
        if fashion_status["trained"]:
            st.success("✅ 时尚服饰模型已训练")
        else:
            st.warning("⚠️ 时尚服饰模型待训练")

    with status_col4:
        autodrive_status = get_autodrive_status()
        if autodrive_status["trained"]:
            st.success("✅ 自动驾驶模型已训练")
        else:
            st.warning("⚠️ 自动驾驶模型待训练")

    st.info("🔧 系统运行正常")

    # 技术栈介绍
    st.markdown("---")
    st.subheader("🛠️ 技术栈")

    tech_col1, tech_col2, tech_col3, tech_col4 = st.columns(4)

    with tech_col1:
        st.markdown("**深度学习**")
        st.write("- TensorFlow")
        st.write("- Keras")
        st.write("- EfficientNetV2B0")
        st.write("- DenseNet121")
        st.write("- MobileNetV2")
        st.write("- ResNet50")
        st.write("- VGG16")
        st.write("- 深度神经网络")

    with tech_col2:
        st.markdown("**Web框架**")
        st.write("- Streamlit")
        st.write("- 响应式设计")

    with tech_col3:
        st.markdown("**数据处理**")
        st.write("- Pandas")
        st.write("- NumPy")
        st.write("- PIL")
        st.write("- Scikit-learn")

    with tech_col4:
        st.markdown("**数据库**")
        st.write("- MySQL")
        st.write("- 数据持久化")


    # 添加开发人员信息
    st.markdown("---")
    st.subheader("👥 开发团队")

    dev_col1, dev_col2 = st.columns(2)

    with dev_col1:
        st.markdown("""
        **🏢 小组信息**
        - **小组名称**: 先做你的再做你(第六组)
        - **指导老师**: [周颖]
        - **项目周期**: 3周综合实训
        """)

    with dev_col2:
        st.markdown("""
        **👨‍💻 团队成员**
        - **项目经理 & 产品经理**: 汪明鑫 (学号: 2405023128)
        - **系统工程师 & 软件工程师**: 丁宇 (学号: 2405023101) 
        - **UCD工程师 & 测试工程师**: 马洋 (学号: 2405023104)
        """)


def get_current_accuracy():
    """获取当前最佳模型准确率"""
    try:
        # 动态导入配置
        from src.config import FLOWER_CONFIG
        results_path = os.path.join(FLOWER_CONFIG['model_dir'], 'training_results.json')

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'best_model' in data:
                accuracy = data['best_model']['accuracy']
                model_name = data['best_model']['name']
                return {
                    'accuracy': f"{accuracy:.2%}",
                    'model': model_name
                }
    except Exception as e:
        # 静默处理错误，避免影响页面显示
        pass
    return None


def get_titanic_model_status():
    """获取Titanic模型状态"""
    try:
        from src.config import TITANIC_CONFIG
        results_path = os.path.join(TITANIC_CONFIG['model_dir'], 'training_results.json')

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'best_model' in data:
                accuracy = data['best_model']['accuracy']
                model_name = data['best_model']['name']
                return {
                    'trained': True,
                    'best_accuracy': f"{accuracy:.2%}",
                    'best_model': model_name
                }
    except Exception as e:
        pass

    return {
        'trained': False,
        'best_accuracy': 'N/A',
        'best_model': 'N/A'
    }


def get_fashion_model_status():
    """获取时尚服饰模型状态（读取 training_results.json 的最佳模型）"""
    try:
        from src.config import FASHION_CONFIG
        results_path = os.path.join(FASHION_CONFIG['model_dir'], 'training_results.json')

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            best = data.get('best_model') or {}
            if 'accuracy' in best and 'name' in best:
                acc = best['accuracy']
                return {
                    'trained': True,
                    'best_accuracy': f"{acc:.2%}",
                    'best_model': best['name'],
                }
    except Exception:
        pass

    return {
        'trained': False,
        'best_accuracy': 'N/A',
        'best_model': 'N/A',
    }


def get_nonlinear_model_status():
    """获取非线性系统回归模型状态"""
    try:
        from src.config import NONLINEAR_CONFIG
        results_path = os.path.join(NONLINEAR_CONFIG['model_dir'], 'training_results.json')

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'Transformer_Regression' in data:
                model_data = data['Transformer_Regression']
                r2_score = model_data.get('test_r2', 0)
                return {
                    'trained': True,
                    'r2_score': r2_score,
                    'mse': model_data.get('test_mse', 0),
                    'mae': model_data.get('test_mae', 0)
                }
    except Exception as e:
        pass

    return {
        'trained': False,
        'r2_score': 0.0,
        'mse': 0.0,
        'mae': 0.0
    }


def get_autodrive_status():
    """获取自动驾驶场景训练状态"""
    try:
        from src.modules.autodrive.training_utils import load_autodrive_training_results

        results = load_autodrive_training_results()
        if not results:
            return {
                'trained': False,
                'metrics': {},
                'best_weight': 'N/A',
            }

        best_model = results.get("best_model") or results.get("latest_run")
        if not best_model:
            return {
                'trained': False,
                'metrics': {},
                'best_weight': 'N/A',
            }

        return {
            'trained': True,
            'model': best_model.get('model', 'YOLOv8'),
            'metrics': best_model.get('metrics', {}),
            'best_weight': best_model.get('best_weight', 'N/A'),
            'save_dir': best_model.get('save_dir', ''),
        }
    except Exception:
        return {
            'trained': False,
            'metrics': {},
            'best_weight': 'N/A',
        }


def check_model_exists():
    """检查模型文件是否存在 - 修复版本"""
    try:
        from src.config import FLOWER_CONFIG
        # 检查多个可能的模型文件，而不仅仅是best_model.keras
        saved_models_dir = os.path.join(FLOWER_CONFIG['model_dir'], 'saved_models')
        if os.path.exists(saved_models_dir):
            model_files = [f for f in os.listdir(saved_models_dir) if f.endswith('.keras')]
            return len(model_files) > 0

        # 同时检查Titanic模型
        from src.config import TITANIC_CONFIG
        titanic_saved_models = os.path.join(TITANIC_CONFIG['model_dir'], 'saved_models')
        if os.path.exists(titanic_saved_models):
            titanic_files = [f for f in os.listdir(titanic_saved_models) if f.endswith('.keras')]
            return len(titanic_files) > 0

        return False
    except:
        return False


def show_coming_soon(scene_name):
    """显示开发中的场景"""
    st.header(f"🚧 {scene_name}")
    st.info("该功能正在紧张开发中，敬请期待！")

    st.markdown(f"""
    ### 📋 功能规划

    **{scene_name}** 场景正在开发中，预计将包含以下功能：

    - 数据预处理和特征工程
    - 深度学习模型训练
    - 实时预测和结果展示
    - 历史记录和统计分析

    ### ⏳ 开发进度

    - [ ] 需求分析和设计
    - [ ] 数据准备和清洗  
    - [ ] 模型开发和训练
    - [ ] 界面设计和集成
    - [ ] 测试和优化

    ### 💡 温馨提示

    目前您可以先体验 **🌸 花卉分类** 和 **🚢 Titanic生存预测** 功能！
    """)

    if st.button("🏠 返回首页"):
        # 使用会话状态来返回首页
        st.rerun()


if __name__ == "__main__":
    main()