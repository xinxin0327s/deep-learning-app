"""Streamlit 界面：时尚服饰图像分类"""

import os

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from src.database import UnifiedDatabase
from src.config import FASHION_CONFIG
from .predictor import fashion_predictor
from .data_loader import get_dataset_statistics
from .training_utils import (
    FASHION_MODEL_NAMES,
    get_fashion_training_results,
    check_fashion_training_status,
)

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def show_fashion_interface():
    st.header("👗 时尚服饰图像分类系统")
    show_usage_guide()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🎯 单张识别", "📦 批量识别", "📋 历史记录", "📊 模型对比", "ℹ️ 系统信息"]
    )

    with tab1:
        show_single_prediction_tab()
    with tab2:
        show_batch_prediction_tab()
    with tab3:
        show_history_tab()
    with tab4:
        show_model_comparison_tab()
    with tab5:
        show_info_tab()


def show_usage_guide():
    """显示使用指南"""
    st.markdown("""
    ### 📝 使用指南

    1. **图像分类**: 上传时尚服饰图片进行实时识别
    2. **历史记录**: 查看所有预测记录和统计信息  
    3. **模型对比**: 分析三种深度学习模型的性能差异
    4. **系统信息**: 了解技术细节和系统特性
    """)
    st.markdown("---")


def show_single_prediction_tab():
    st.subheader("🎯 单张时尚服饰识别")
    st.caption("支持灰度/彩色图像，系统会自动变换到 224×224 的RGB输入。")
    uploaded = st.file_uploader(
        "上传服饰图像",
        type=["png", "jpg", "jpeg", "bmp"],
        key="fashion_single_uploader",
        help="建议文件大小 < 5MB，以便快速展示与识别",
    )

    if not uploaded:
        st.info("请上传一张需要识别的服饰图片。")
        return

    preview_col, control_col = st.columns([1.5, 1])
    with preview_col:
        st.image(
            uploaded,
            caption="输入图像预览 (缩放至 320px 宽)",
            width=320,
            use_container_width=False,
        )
        st.caption("若需查看大图，可点击图片在新标签页打开。")

    with control_col:
        st.markdown("#### 推理控制台")
        st.caption("点击下方按钮后，系统会保存结果并同步到历史记录。")
        start_infer = st.button("开始识别", type="primary", use_container_width=True)
        status_placeholder = st.empty()
        result_container = st.container()

    if start_infer:
        with st.spinner("模型推理中..."):
            result = fashion_predictor.predict_and_save(uploaded.getvalue(), uploaded.name)
        status_placeholder.success("推理完成 ✅")
        with control_col:
            if result:
                with result_container:
                    display_prediction_result(result)
            else:
                with result_container:
                    st.error("识别失败，请检查模型或重新上传图片。")


def show_batch_prediction_tab():
    st.subheader("📦 批量上传与识别")
    files = st.file_uploader(
        "可一次性选择多张图像，系统会逐张处理",
        type=["png", "jpg", "jpeg", "bmp"],
        accept_multiple_files=True,
    )
    if files and st.button("批量识别", type="primary"):
        batch_results = []
        with st.spinner("批量推理中，请稍候..."):
            for file in files:
                result = fashion_predictor.predict_and_save(file.getvalue(), file.name)
                if result:
                    batch_results.append(
                        {
                            "文件名": file.name,
                            "预测类别": result["class"],
                            "英文标签": result["class_en"],
                            "置信度": f"{result['confidence']:.2%}",
                        }
                    )
        if batch_results:
            st.success(f"完成 {len(batch_results)} 张图像的分类并入库。")
            st.dataframe(pd.DataFrame(batch_results), use_container_width=True)
        else:
            st.warning("未成功识别任何图像，请检查文件后重试。")


def show_history_tab():
    st.subheader("📋 预测历史与检索")
    db = UnifiedDatabase()
    records = db.get_fashion_predictions()

    if 'fashion_clear_confirm' not in st.session_state:
        st.session_state.fashion_clear_confirm = False

    class_options = ["全部类别"] + FASHION_CONFIG['class_names']
    selected_class = st.selectbox("按类别筛选", class_options)

    if selected_class != "全部类别":
        records = [r for r in records if r['predicted_class'] == selected_class]

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("🔄 刷新记录", use_container_width=True):
            st.rerun()
    with action_cols[1]:
        if st.button("🧹 清空全部", type="secondary", use_container_width=True, disabled=not records):
            st.session_state.fashion_clear_confirm = True

    if st.session_state.fashion_clear_confirm:
        st.warning("⚠️ 即将清空所有时尚服饰预测记录，该操作不可恢复。")
        confirm_col1, confirm_col2 = st.columns(2)
        with confirm_col1:
            if st.button("✅ 确认清空", type="primary", use_container_width=True):
                if db.clear_fashion_predictions():
                    st.success("已清空全部预测记录。")
                    st.session_state.fashion_clear_confirm = False
                    st.rerun()
                else:
                    st.error("清空失败，请检查数据库连接。")
        with confirm_col2:
            if st.button("❌ 取消操作", use_container_width=True):
                st.session_state.fashion_clear_confirm = False

    if records:
        st.write(f"共有 {len(records)} 条记录。")
        df = pd.DataFrame(
            [
                {
                    "文件名": r["filename"],
                    "类别": r["predicted_class"],
                    "置信度": f"{r['confidence']:.2%}",
                    "预测时间": r["created_at"],
                }
                for r in records
            ]
        )
        st.dataframe(df, use_container_width=True)

        delete_map = {
            f"{r['filename']} | {r['predicted_class']} | {r['created_at']}": r['id']
            for r in records
        }
        selected_labels = st.multiselect(
            "选择需要删除的记录",
            options=list(delete_map.keys()),
            placeholder="勾选后点击删除按钮，可多选",
            key="fashion_history_delete",
        )
        delete_disabled = len(selected_labels) == 0
        if st.button("🗑️ 删除选中记录", type="primary", disabled=delete_disabled):
            ids = [delete_map[label] for label in selected_labels]
            if db.delete_predictions_by_ids(ids):
                st.success(f"已删除 {len(ids)} 条记录。")
                st.rerun()
            else:
                st.error("删除失败，请稍后再试。")
    else:
        st.info("暂无记录，请先上传图像进行预测。")


def show_model_comparison_tab():
    """模型对比标签页 - 完整版"""
    st.subheader("📊 模型对比分析")

    # 自动读取训练结果
    model_data = get_fashion_training_results()
    status = check_fashion_training_status()

    if not model_data:
        st.warning("📝 暂无训练结果，请先训练模型")
        if st.button("🚀 前往训练模型"):
            st.info("请在主菜单中选择模型训练功能")
        return

    # 检查是否有有效的模型数据
    valid_models = {name: data for name, data in model_data.items() 
                    if name not in ('best_model', 'best_by_accuracy') and data and 'test_accuracy' in data}
    
    if not valid_models:
        st.info("尚未训练模型，请先在命令行运行对应训练脚本。")
        return

    # 创建横向柱状图对比准确率
    st.markdown("### 🎯 模型准确率对比")

    # 提取数据
    model_accuracies = {name: data['test_accuracy'] for name, data in valid_models.items()}

    # 创建横向柱状图
    fig, ax = plt.subplots(figsize=(10, 4))

    models = list(model_accuracies.keys())
    accuracies = list(model_accuracies.values())

    # 创建横向柱状图
    y_pos = np.arange(len(models))
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    bars = ax.barh(y_pos, accuracies, color=colors[:len(models)], height=0.5)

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
    for model_name, data in valid_models.items():
        performance_data.append({
            '模型': model_name,
            '准确率': f"{data['test_accuracy']:.2%}",
            '损失': f"{data.get('test_loss', 0):.4f}",
            '参数数量': f"{data.get('parameters', 0):,}",
            '模型大小': f"{data.get('parameters', 0) / 1e6:.1f}M"
        })

    # 显示表格
    performance_df = pd.DataFrame(performance_data)
    st.dataframe(performance_df, use_container_width=True)

    # 找到最佳模型
    best_model_name = model_data.get('best_model', {}).get('name', '')
    if not best_model_name and valid_models:
        best_model_name = max(valid_models.items(), key=lambda x: x[1].get('test_accuracy', 0))[0]
    
    best_accuracy = valid_models.get(best_model_name, {}).get('test_accuracy', 0) if best_model_name else 0

    # 模型性能总结
    st.markdown("### 🎯 性能对比总结")

    # 创建三个信息卡片
    sorted_models = sorted(valid_models.items(), key=lambda x: x[1].get('test_accuracy', 0), reverse=True)
    col1, col2, col3 = st.columns(3)

    medals = ['🥇', '🥈', '🥉']
    for i, (col, (model_name, data)) in enumerate(zip([col1, col2, col3], sorted_models[:3])):
        with col:
            medal = medals[i] if i < len(medals) else '📊'
            label = "最佳性能" if model_name == best_model_name else ("稳定表现" if i == 1 else "轻量级选择")
            st.metric(
                f"{medal} {model_name}",
                f"{data['test_accuracy']:.2%}",
                label
            )

    # 使用统一的markdown格式
    # 获取其他模型的参数量用于分析
    densenet_params = valid_models.get('DenseNet121_Transfer', {}).get('parameters', 0) / 1e6
    mobilenet_params = valid_models.get('MobileNetV2_Transfer', {}).get('parameters', 0) / 1e6
    densenet_acc = valid_models.get('DenseNet121_Transfer', {}).get('test_accuracy', 0)
    mobilenet_acc = valid_models.get('MobileNetV2_Transfer', {}).get('test_accuracy', 0)
    
    # 获取其他模型的参数量用于分析
    efficientnet_params = valid_models.get('EfficientNetV2B0_Finetune', {}).get('parameters', 0) / 1e6
    
    st.markdown(f"""
    ### 📈 模型选择分析

    **🏆 为什么选择 {best_model_name}？**

    | 优势 | 说明 |
    |------|------|
    | 🚀 **最佳准确率** | {best_accuracy:.2%} 的测试准确率，在三个新模型中表现最优 |
    | ⚡ **架构优势** | EfficientNetV2B0的复合缩放策略在时尚服饰分类任务中发挥出色 |
    | 🎯 **任务适配** | 内置Rescaling层和新的分类头设计，更适配灰度服饰数据特征 |

    **🔬 实验对比分析**

    本次实验对比了三个较新的深度学习模型架构，旨在验证在时尚服饰分类任务中哪个模型发挥最佳：
    
    - **EfficientNetV2B0_Finetune ({best_accuracy:.2%}, {efficientnet_params:.1f}M参数)**: 复合缩放策略使其在准确率和效率间取得最佳平衡，测试准确率略高于其他两个模型
    - **DenseNet121_Transfer ({densenet_acc:.2%}, {densenet_params:.1f}M参数)**: 密集连接结构特征复用能力强，准确率与最佳模型接近，但参数量较大
    - **MobileNetV2_Transfer ({mobilenet_acc:.2%}, {mobilenet_params:.1f}M参数)**: 轻量级设计参数量最少，准确率略低但仍达到91%以上，适合资源受限场景

    **💡 核心洞察**

    三个模型均为现代深度学习架构，在时尚服饰分类任务中表现接近（准确率差异<1.5%），说明：
    - 新架构模型在图像分类任务中都具有良好的泛化能力
    - 模型选择需要综合考虑准确率、参数量、推理速度和应用场景
    - EfficientNetV2B0在本实验中以微小优势胜出，证明了其复合缩放策略的有效性

    **🚀 部署状态**

    系统已自动配置 **{best_model_name}** 作为默认预测模型，提供实时时尚服饰识别服务。
    """)

    # 增加模型架构特性说明
    st.markdown("### 🏗️ 模型架构特性")
    architecture_notes = {
        "EfficientNetV2B0_Finetune": {
            "title": "EfficientNetV2B0 Finetune",
            "description": "内置复合缩放策略并自带Rescaling层，配合新的分类头更加适配灰度服饰数据，在准确率和效率之间取得最佳平衡。",
        },
        "DenseNet121_Transfer": {
            "title": "DenseNet121 Transfer",
            "description": "密集连接结构强化特征复用，相比ResNet50拥有更少参数与更快收敛速度，适合需要丰富特征表达的任务。",
        },
        "MobileNetV2_Transfer": {
            "title": "MobileNetV2 Transfer",
            "description": "轻量级倒残差结构结合深度可分离卷积，参数量最少，推理速度快，适合移动端和资源受限场景。",
        },
    }

    for key, meta in architecture_notes.items():
        if key in valid_models:
            with st.expander(f"👗 {meta['title']} 架构说明", expanded=False):
                st.write(f"**架构描述**: {meta['description']}")
                metrics = valid_models.get(key, {})
                if metrics:
                    st.write(f"- 测试准确率: {metrics.get('test_accuracy', 0):.2%}")
                    st.write(f"- 测试损失: {metrics.get('test_loss', 0):.4f}")
                    st.write(f"- 参数量: {metrics.get('parameters', 0):,}")

    # 显示训练曲线（如果存在）- 改进布局
    plots_dir = os.path.join(FASHION_CONFIG['model_dir'], 'training_plots')
    if os.path.exists(plots_dir):
        st.markdown("### 📉 训练过程曲线")

        # 为每个模型单独显示训练曲线，使用更大的尺寸
        models = ['EfficientNetV2B0_Finetune', 'DenseNet121_Transfer', 'MobileNetV2_Transfer']

        for model_name in models:
            if model_name not in valid_models:
                continue
                
            plot_path = os.path.join(plots_dir, f'{model_name}_training.png')
            if os.path.exists(plot_path):
                st.subheader(f"{model_name} 训练过程")

                # 显示训练曲线
                st.image(plot_path, caption=f"{model_name}训练曲线", use_container_width=True)

                st.markdown("---")


def show_info_tab():
    """系统信息标签页"""
    st.subheader("ℹ️ 系统信息")
    stats = get_dataset_statistics()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        ### 🎯 应用场景

        **👗 时尚服饰图像分类**
        - **状态**: ✅ 已上线
        - **功能**: 10种时尚服饰精准识别，支持多模型对比
        - **技术**: EfficientNetV2B0 + DenseNet121 + MobileNetV2
        - **准确率**: >90% (最佳模型)
        - **特点**: 实时预测、历史记录、性能分析

        **支持的分类类别**
        - 👕 T恤 (T-shirt)
        - 👖 裤子 (Trouser)
        - 🧥 套头衫 (Pullover)
        - 👗 连衣裙 (Dress)
        - 🧥 外套 (Coat)
        - 👡 凉鞋 (Sandal)
        - 👔 衬衫 (Shirt)
        - 👟 运动鞋 (Sneaker)
        - 👜 包 (Bag)
        - 👢 靴子 (Ankle boot)
        """)

    with col2:
        st.markdown("""
        ### 🛠️ 技术栈

        **深度学习框架**
        - TensorFlow 2.x
        - Keras API

        **对比模型架构**
        - EfficientNetV2B0 (现代高效架构)
        - DenseNet121 (密集连接网络)
        - MobileNetV2 (轻量级架构)

        **Web界面框架**
        - Streamlit
        - 响应式设计
        - 实时交互
        """)

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(f"""
        ### 📊 系统规格

        **性能指标**
        - 输入尺寸: {stats['image_size'][0]}×{stats['image_size'][1]}像素
        - 支持格式: PNG, JPG, JPEG, BMP  
        - 类别数量: {stats['num_classes']}种服饰
        - 最佳准确率: >90%
        - 模型数量: 3个对比模型

        **数据处理**
        - 灰度图像转RGB
        - 图像尺寸调整
        - 批量训练优化
        """)

    with col4:
        st.markdown(f"""
        ### 💾 数据存储

        **数据库系统**
        - MySQL数据库
        - 预测记录存储
        - 模型文件管理

        **数据集信息**
        - 训练样本: {stats['train_samples']:,}张
        - 验证样本: {stats['val_samples']:,}张
        - 测试样本: {stats['test_samples']:,}张
        - 原始格式: 28×28灰度图
        - 处理格式: {stats['image_size'][0]}×{stats['image_size'][1]} RGB图
        """)

    st.markdown("---")

    st.markdown("""
    ### 🔧 核心特性

    - ✅ **多模型对比**: 三种现代深度学习架构性能对比
    - ✅ **高精度识别**: EfficientNetV2B0达到>90%准确率
    - ✅ **可视化分析**: 完整的训练曲线和性能图表
    - ✅ **数据持久化**: MySQL数据库存储预测记录
    - ✅ **实时预测**: 快速的图像分类响应速度
    - ✅ **用户友好**: 直观的交互界面设计
    """)


def display_prediction_result(result):
    st.success(f"预测类别：{result['class']}（{result['class_en']}）")
    st.metric("置信度", f"{result['confidence']:.2%}")

    with st.expander("查看所有类别概率"):
        for cls, prob in result["all_probabilities"].items():
            st.write(f"{cls}: {prob:.2%}")

