import streamlit as st
import pandas as pd
from PIL import Image
import io
import os
import matplotlib.pyplot as plt
import numpy as np
import json
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from modules.flowers.predictor import flower_predictor
from src.database import FlowerDatabase
from src.config import FLOWER_CONFIG

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_training_results():
    """从JSON文件加载训练结果"""
    results_path = os.path.join(FLOWER_CONFIG['model_dir'], 'training_results.json')

    if not os.path.exists(results_path):
        return None

    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 返回完整数据，而不仅仅是准确率
        return data

    except Exception as e:
        st.error(f"❌ 加载训练结果失败: {e}")
        return None


def clear_flower_history():
    """清空花卉预测历史记录"""
    try:
        db = FlowerDatabase()
        success = db.clear_all_predictions()
        return success
    except Exception as e:
        st.error(f"清空历史记录失败: {e}")
        return False


def show_flower_interface():
    """显示花卉分类界面"""
    st.header("🌸 花卉图像分类系统")

    # 在使用指南下方显示四个标签页
    show_usage_guide()

    tab1, tab2, tab3, tab4 = st.tabs(["🔍 图像分类", "📋 历史记录", "📊 模型对比", "ℹ️ 系统信息"])

    with tab1:
        show_classification_tab()

    with tab2:
        show_history_tab()

    with tab3:
        show_comparison_tab()

    with tab4:
        show_info_tab()


def show_usage_guide():
    """显示使用指南"""
    st.markdown("""
    ### 📝 使用指南

    1. **图像分类**: 上传花卉图片进行实时识别
    2. **历史记录**: 查看所有预测记录和统计信息  
    3. **模型对比**: 分析三种模型的性能差异
    4. **系统信息**: 了解技术细节和系统特性
    """)
    st.markdown("---")


def show_classification_tab():
    """图像分类标签页"""
    st.subheader("上传花卉图像进行分类")

    uploaded_file = st.file_uploader(
        "选择花卉图片",
        type=['jpg', 'jpeg', 'png'],
        help="支持 JPG, JPEG, PNG 格式的图片"
    )

    if uploaded_file is not None:
        # 显示上传的图片
        col1, col2 = st.columns(2)

        with col1:
            st.image(uploaded_file, caption="上传的图片", use_container_width=True)

        with col2:
            if st.button("🎯 开始识别", type="primary", use_container_width=True):
                with st.spinner("AI正在识别花卉种类..."):
                    # 进行预测
                    result = flower_predictor.predict_and_save(
                        uploaded_file.getvalue(),
                        uploaded_file.name
                    )

                    if result:
                        st.success(f"**识别结果**: {result['class']}")
                        st.info(f"**置信度**: {result['confidence']:.2%}")

                        # 显示进度条
                        st.progress(float(result['confidence']))

                        # 显示所有类别概率
                        st.subheader("所有类别概率")
                        for class_name, prob in result['all_probabilities'].items():
                            col_prob1, col_prob2 = st.columns([1, 3])
                            with col_prob1:
                                st.write(f"**{class_name}**")
                            with col_prob2:
                                st.progress(float(prob))
                                st.write(f"{prob:.2%}")
                    else:
                        st.error("❌ 识别失败，请重试或更换图片")


def show_history_tab():
    """历史记录标签页"""
    st.subheader("预测历史记录")

    # 初始化session_state
    if 'clear_confirm_flowers' not in st.session_state:
        st.session_state.clear_confirm_flowers = False

    # 按钮布局
    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("🔄 刷新记录", use_container_width=True):
            st.rerun()

    with col2:
        # 清空历史数据按钮
        if st.button("🗑️ 清空历史数据", use_container_width=True, type="secondary"):
            st.session_state.clear_confirm_flowers = True

    # 确认对话框
    if st.session_state.clear_confirm_flowers:
        st.warning("⚠️ 即将清空所有花卉预测记录，此操作不可恢复！")
        confirm_col1, confirm_col2 = st.columns(2)
        with confirm_col1:
            if st.button("✅ 确认清空", use_container_width=True, type="primary"):
                clear_success = clear_flower_history()
                if clear_success:
                    st.success("✅ 花卉历史数据已清空")
                    st.session_state.clear_confirm_flowers = False
                    st.rerun()
                else:
                    st.error("❌ 清空历史数据失败")
        with confirm_col2:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.clear_confirm_flowers = False
                st.rerun()

    db = FlowerDatabase()
    predictions = db.get_all_predictions()

    if predictions:
        st.write(f"📈 共找到 **{len(predictions)}** 条预测记录")

        # 转换为DataFrame显示
        df_data = []
        for pred in predictions:
            df_data.append({
                '文件名': pred['filename'],
                '预测类别': pred['predicted_class'],
                '置信度': f"{pred['confidence']:.2%}",
                '上传时间': pred['created_at']
            })

        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)

        # 统计信息
        st.subheader("📊 统计信息")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("总预测次数", len(predictions))
        with col2:
            if len(df) > 0:
                most_common = df['预测类别'].mode()[0]
                st.metric("最常识别类别", most_common)
            else:
                st.metric("最常识别类别", "无")
        with col3:
            if len(df) > 0:
                avg_confidence = df['置信度'].str.rstrip('%').astype('float').mean()
                st.metric("平均置信度", f"{avg_confidence:.1f}%")
            else:
                st.metric("平均置信度", "0%")
    else:
        st.info("📝 暂无预测历史记录")


def show_comparison_tab():
    """模型对比标签页 - 自动更新版"""
    st.subheader("📊 模型对比分析")

    # 自动读取训练结果
    model_data = load_training_results()

    if not model_data:
        st.warning("📝 暂无训练结果，请先训练模型")
        if st.button("🚀 前往训练模型"):
            st.info("请在主菜单中选择选项4训练模型")
        return

    # 创建横向柱状图对比准确率 - 调整尺寸
    st.markdown("### 🎯 模型准确率对比")

    # 提取数据
    model_accuracies = {name: data['test_accuracy'] for name, data in model_data.items()
                        if name not in ['best_model', 'best_by_accuracy']}

    # 创建横向柱状图 - 减小尺寸
    fig, ax = plt.subplots(figsize=(10, 4))  # 减小尺寸

    models = list(model_accuracies.keys())
    accuracies = list(model_accuracies.values())

    # 创建横向柱状图
    y_pos = np.arange(len(models))
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    bars = ax.barh(y_pos, accuracies, color=colors, height=0.5)  # 减小柱子高度

    # 设置图表样式
    ax.set_xlabel('准确率', fontsize=10)
    ax.set_title('三种模型准确率对比', fontsize=12, fontweight='bold')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=10)
    ax.set_xlim(0, 1.05)

    # 在柱子上显示准确率数值
    for i, (bar, accuracy) in enumerate(zip(bars, accuracies)):
        width = bar.get_width()
        text_x = width + 0.005
        ax.text(text_x, bar.get_y() + bar.get_height() / 2.,
                f'{accuracy:.2%}', ha='left', va='center',
                fontweight='bold', fontsize=9)

    # 设置x轴为百分比格式
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))

    # 添加网格线
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout(pad=2.0)

    # 显示图表
    st.pyplot(fig)

    # 性能指标表格
    st.markdown("### 📈 详细性能指标")

    # 创建性能对比表格
    performance_data = []
    for model_name, data in model_data.items():
        if model_name not in ['best_model', 'best_by_accuracy']:
            performance_data.append({
                '模型': model_name,
                '准确率': f"{data['test_accuracy']:.2%}",
                '损失': f"{data['test_loss']:.4f}",
                '参数数量': f"{data['parameters']:,}",
                '模型大小': f"{data['parameters'] / 1e6:.1f}M"
            })

    # 显示表格
    performance_df = pd.DataFrame(performance_data)
    st.dataframe(performance_df, use_container_width=True)

    # 计算各模型相对性能 - 在函数开头定义
    model_performances = {}
    for model_name, data in model_data.items():
        if model_name not in ['best_model', 'best_by_accuracy']:
            model_performances[model_name] = data['test_accuracy']

    # 找到最佳模型
    best_model_name = model_data['best_model']['name']
    best_accuracy = model_data['best_model']['accuracy']

    # 模型性能总结 - 重新设计
    st.markdown("### 🎯 性能对比总结")

    # 创建三个信息卡片
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🥇 MobileNetV2",
            f"{model_performances['MobileNetV2_Finetune']:.2%}",
            "最佳性能"
        )

    with col2:
        st.metric(
            "🥈 VGG16",
            f"{model_performances['VGG16_Transfer']:.2%}",
            "稳定表现"
        )

    with col3:
        st.metric(
            "🥉 ResNet50",
            f"{model_performances['ResNet50_Transfer']:.2%}",
            "需要优化"
        )

    # 使用统一的markdown格式
    st.markdown("""
    ### 📈 模型选择分析

    **🏆 为什么选择 MobileNetV2？**

    | 优势 | 说明 |
    |------|------|
    | 🚀 **最佳准确率** | 99.20% 的测试准确率，显著优于其他模型 |
    | ⚡ **计算效率高** | 轻量级架构，参数量仅 2.4M，推理速度快 |
    | 🎯 **任务匹配度** | 专为移动端和中等复杂度任务优化 |

    **🤔 为什么不选择其他模型？**

    - **VGG16 (93.39%)**: 经典但参数量大(14.9M)，计算资源消耗高
    - **ResNet50 (52.68%)**: 深度残差网络对于相对简单的花卉分类可能"杀鸡用牛刀"，需要更多数据或精细调参

    **💡 核心洞察**

    不是所有先进模型都适合所有任务。模型选择需要结合实际任务特点：
    - MobileNetV2 的轻量设计在花卉分类场景下优势明显
    - 复杂的架构不一定带来更好的效果
    - 在准确率和效率之间需要找到最佳平衡点

    **🚀 部署状态**

    系统已自动配置 **MobileNetV2_Finetune** 作为默认预测模型，提供实时花卉识别服务。
    """)

    # 增加模型架构特性说明
    st.markdown("### 🏗️ 模型架构特性")
    architecture_notes = {
        "MobileNetV2_Finetune": {
            "title": "MobileNetV2 Finetune",
            "description": "轻量化倒残差结构结合深度可分离卷积，适合移动端与中小型数据集的快速迁移学习。",
        },
        "VGG16_Transfer": {
            "title": "VGG16 Transfer",
            "description": "经典的对称卷积堆叠架构，特征表达稳定但参数量大，适合高置信度基线对比。",
        },
        "ResNet50_Transfer": {
            "title": "ResNet50 Transfer",
            "description": "50层残差网络可缓解梯度消失，深层特征表达力强，但对花卉数据需更多正则与调参。",
        },
    }

    for key, meta in architecture_notes.items():
        with st.expander(f"🌼 {meta['title']} 架构说明", expanded=False):
            st.write(f"**架构描述**: {meta['description']}")
            metrics = model_data.get(key, {})
            if metrics:
                st.write(f"- 测试准确率: {metrics.get('test_accuracy', 0):.2%}")
                st.write(f"- 测试损失: {metrics.get('test_loss', 0):.4f}")
                st.write(f"- 参数量: {metrics.get('parameters', 0):,}")

    # 显示训练曲线（如果存在）- 改进布局
    plots_dir = os.path.join(FLOWER_CONFIG['model_dir'], 'training_plots')
    if os.path.exists(plots_dir):
        st.markdown("### 📉 训练过程曲线")

        # 为每个模型单独显示训练曲线，使用更大的尺寸
        models = ['VGG16_Transfer', 'ResNet50_Transfer', 'MobileNetV2_Finetune']

        for model_name in models:
            plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
            if os.path.exists(plot_path):
                st.subheader(f"{model_name} 训练过程")

                # 显示训练曲线
                st.image(plot_path, caption=f"{model_name}训练曲线", use_container_width=True)

                st.markdown("---")


def show_info_tab():
    """系统信息标签页 - 更新描述"""
    st.subheader("ℹ️ 系统信息")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🎯 应用场景

        **🌸 花卉图像分类**
        - **状态**: ✅ 已上线
        - **功能**: 5种花卉精准识别，支持多模型对比
        - **技术**: MobileNetV2 + ResNet50 + VGG16
        - **准确率**: >90% (最佳模型)
        - **特点**: 实时预测、历史记录、性能分析

        **支持的分类类别**
        - 🌼 雏菊 (Daisy)
        - 🌱 蒲公英 (Dandelion)
        - 🌹 玫瑰 (Roses) 
        - 🌻 向日葵 (Sunflowers)
        - 🌷 郁金香 (Tulips)
        """)

    with col2:
        st.markdown("""
        ### 🛠️ 技术栈

        **深度学习框架**
        - TensorFlow 2.x
        - Keras API

        **对比模型架构**
        - MobileNetV2 (现代高效架构)
        - ResNet50 (深度残差网络)
        - VGG16 (经典CNN架构)

        **Web界面框架**
        - Streamlit
        - 响应式设计
        - 实时交互
        """)

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("""
        ### 📊 系统规格

        **性能指标**
        - 输入尺寸: 224×224像素
        - 支持格式: JPG, JPEG, PNG  
        - 类别数量: 5种花卉
        - 最佳准确率: >90%
        - 模型数量: 3个对比模型

        **数据处理**
        - 数据增强技术
        - 图像预处理
        - 批量训练优化
        """)

    with col4:
        st.markdown("""
        ### 💾 数据存储

        **数据库系统**
        - MySQL数据库
        - 预测记录存储
        - 模型文件管理

        **文件管理**
        - 模型文件自动保存
        - 训练曲线可视化
        - 预测结果持久化
        """)

    st.markdown("---")

    st.markdown("""
    ### 🔧 核心特性

    - ✅ **多模型对比**: 三种迁移学习架构性能对比
    - ✅ **高精度识别**: MobileNetV2达到>90%准确率
    - ✅ **可视化分析**: 完整的训练曲线和性能图表
    - ✅ **数据持久化**: MySQL数据库存储预测记录
    - ✅ **实时预测**: 快速的图像分类响应速度
    - ✅ **用户友好**: 直观的交互界面设计
    """)