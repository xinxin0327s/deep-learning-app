import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config import TITANIC_CONFIG
from src.database import UnifiedDatabase

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_training_results():
    """从JSON文件加载训练结果"""
    results_path = os.path.join(TITANIC_CONFIG['model_dir'], 'training_results.json')

    if not os.path.exists(results_path):
        return None

    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception as e:
        st.error(f"❌ 加载训练结果失败: {e}")
        return None


def clear_prediction_history():
    """清空Titanic预测历史记录"""
    try:
        db = UnifiedDatabase()
        success = db.clear_predictions_by_scene('titanic')
        return success
    except Exception as e:
        st.error(f"清空历史记录失败: {e}")
        return False


def show_titanic_interface():
    """显示Titanic生存预测界面"""
    st.header("🚢 Titanic生存预测系统")

    # 使用指南
    show_usage_guide()

    # 创建标签页
    tab1, tab2, tab3, tab4 = st.tabs(["🔮 生存预测", "📋 历史记录", "📊 模型对比", "ℹ️ 系统信息"])

    with tab1:
        show_prediction_tab()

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

    1. **生存预测**: 输入乘客信息预测生存概率
    2. **历史记录**: 查看所有预测记录和统计信息  
    3. **模型对比**: 分析三种深度学习模型的性能差异
    4. **系统信息**: 了解技术细节和系统特性
    """)
    st.markdown("---")


def show_prediction_tab():
    """生存预测标签页"""
    st.subheader("🔮 乘客生存概率预测")

    # 创建输入表单
    with st.form("prediction_form"):
        st.markdown("### 请输入乘客信息")

        col1, col2 = st.columns(2)

        with col1:
            pclass = st.selectbox(
                "客舱等级 *",
                [1, 2, 3],
                help="1=头等舱, 2=二等舱, 3=三等舱"
            )
            sex = st.selectbox(
                "性别 *",
                ["male", "female"],
                help="选择乘客性别"
            )
            age = st.slider(
                "年龄 *",
                min_value=0,
                max_value=100,
                value=30,
                help="乘客年龄"
            )
            sibsp = st.number_input(
                "兄弟姐妹/配偶数量",
                min_value=0,
                max_value=10,
                value=0,
                help="同行的兄弟姐妹或配偶数量"
            )

        with col2:
            parch = st.number_input(
                "父母/子女数量",
                min_value=0,
                max_value=10,
                value=0,
                help="同行的父母或子女数量"
            )
            fare = st.slider(
                "票价 *",
                min_value=0.0,
                max_value=600.0,
                value=50.0,
                step=1.0,
                help="船票价格（英镑）"
            )
            embarked = st.selectbox(
                "登船港口",
                ["S", "C", "Q"],
                help="S=南安普顿, C=瑟堡, Q=皇后镇"
            )
            title = st.selectbox(
                "头衔",
                ["Mr", "Miss", "Mrs", "Master", "Rare"],
                help="乘客头衔"
            )

        # 票价范围提示
        st.info("💡 **票价参考范围**: 头等舱 £30-£500, 二等舱 £10-£30, 三等舱 £0-£10")

        submitted = st.form_submit_button("🎯 预测生存概率", type="primary", use_container_width=True)

    if submitted:
        # 验证必填字段
        if not all([pclass, sex, age is not None, fare is not None]):
            st.error("❌ 请填写所有必填字段（带*号）")
            return

        # 准备乘客数据
        passenger_data = {
            'Pclass': pclass,
            'Sex': sex,
            'Age': age,
            'SibSp': sibsp,
            'Parch': parch,
            'Fare': fare,
            'Embarked': embarked,
            'Title': title,
            'FamilySize': sibsp + parch + 1,
            'IsAlone': 1 if (sibsp + parch) == 0 else 0
        }

        # 计算票价分组和年龄分组
        fare_group = 1 if fare < 10 else (2 if fare < 20 else (3 if fare < 50 else 4))
        age_group = 1 if age <= 12 else (2 if age <= 18 else (3 if age <= 35 else (4 if age <= 60 else 5)))

        passenger_data.update({
            'FareGroup': fare_group,
            'AgeGroup': age_group,
            'Deck': 'Unknown'
        })

        # 进行预测
        with st.spinner("AI正在分析生存概率..."):
            prediction_result = make_prediction(passenger_data)

        # 显示预测结果
        display_prediction_result(passenger_data, prediction_result)

        # 保存预测记录
        save_prediction_record(passenger_data, prediction_result)


def make_prediction(passenger_data):
    """进行生存预测"""
    try:
        from modules.titanic.predictor import TitanicPredictor
        predictor = TitanicPredictor()

        survival_prob = predictor.predict_survival(passenger_data)

        return {
            'survival_probability': survival_prob,
            'prediction': '生还' if survival_prob > 0.5 else '遇难',
            'confidence': abs(survival_prob - 0.5) * 2
        }
    except Exception as e:
        st.error(f"预测失败: {e}")
        # 返回模拟结果作为fallback
        return {
            'survival_probability': 0.5,
            'prediction': '待预测',
            'confidence': 0.5
        }


def display_prediction_result(passenger_data, result):
    """显示预测结果"""
    st.subheader("🎯 预测结果")

    col1, col2, col3 = st.columns(3)

    with col1:
        # 生存概率仪表盘
        prob = result['survival_probability']
        st.metric("生存概率", f"{prob:.2%}")

        # 概率可视化
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.barh([0], [prob], color='#51cf66' if prob > 0.5 else '#ff6b6b', height=0.5)
        ax.set_xlim(0, 1)
        ax.set_xlabel('生存概率')
        ax.set_yticks([])
        ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7)
        st.pyplot(fig)

    with col2:
        prediction_text = result['prediction']
        confidence = result['confidence']

        if prediction_text == '生还':
            st.success(f"## ✅ {prediction_text}")
            st.metric("置信度", f"{confidence:.2%}")
        else:
            st.error(f"## ❌ {prediction_text}")
            st.metric("置信度", f"{confidence:.2%}")

    with col3:
        st.info("**关键特征影响:**")
        factors = []

        # 分析特征影响
        if passenger_data['Sex'] == 'female':
            factors.append("👩 女性 (+)")
        if passenger_data['Pclass'] == 1:
            factors.append("💎 头等舱 (+)")
        if passenger_data['Age'] < 18:
            factors.append("👶 儿童 (+)")
        if passenger_data['Fare'] > 50:
            factors.append("💰 高票价 (+)")
        if passenger_data['IsAlone'] == 1:
            factors.append("👤 独自旅行 (-)")
        if passenger_data['Pclass'] == 3:
            factors.append("🎫 三等舱 (-)")

        for factor in factors[:4]:  # 只显示前4个因素
            st.write(f"- {factor}")


def save_prediction_record(passenger_data, prediction_result):
    """保存预测记录到数据库"""
    try:
        db = UnifiedDatabase()

        input_data = {
            'passenger_info': passenger_data,
            'timestamp': pd.Timestamp.now().isoformat()
        }

        output_data = {
            'prediction': prediction_result['prediction'],
            'survival_probability': prediction_result['survival_probability'],
            'confidence': prediction_result['confidence']
        }

        success = db.save_general_prediction(
            scene_name='titanic',
            input_data=input_data,
            output_result=output_data,
            confidence=prediction_result['confidence']
        )

        if success:
            st.success("💾 预测记录已保存")
    except Exception as e:
        st.error(f"保存记录失败: {e}")


def show_history_tab():
    """历史记录标签页"""
    st.subheader("📋 预测历史记录")

    # 初始化session_state
    if 'clear_confirm_titanic' not in st.session_state:
        st.session_state.clear_confirm_titanic = False

    # 按钮布局
    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("🔄 刷新记录", use_container_width=True):
            st.rerun()

    with col2:
        # 清空历史数据按钮
        if st.button("🗑️ 清空历史数据", use_container_width=True, type="secondary"):
            st.session_state.clear_confirm_titanic = True

    # 确认对话框
    if st.session_state.clear_confirm_titanic:
        st.warning("⚠️ 即将清空所有Titanic预测记录，此操作不可恢复！")
        confirm_col1, confirm_col2 = st.columns(2)
        with confirm_col1:
            if st.button("✅ 确认清空", use_container_width=True, type="primary"):
                clear_success = clear_prediction_history()
                if clear_success:
                    st.success("✅ Titanic历史数据已清空")
                    st.session_state.clear_confirm_titanic = False
                    st.rerun()
                else:
                    st.error("❌ 清空历史数据失败")
        with confirm_col2:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.clear_confirm_titanic = False
                st.rerun()

    try:
        db = UnifiedDatabase()
        history = db.get_predictions_by_scene('titanic')

        if not history:
            st.info("📝 暂无预测历史记录")
            return

        st.write(f"📈 共找到 **{len(history)}** 条预测记录")

        # 转换为DataFrame显示
        df_data = []
        for record in history:
            input_data = json.loads(record['input_data']) if record['input_data'] else {}
            output_data = json.loads(record['output_result']) if record['output_result'] else {}

            passenger_info = input_data.get('passenger_info', {})
            df_data.append({
                '时间': record['created_at'],
                '性别': passenger_info.get('Sex', ''),
                '年龄': passenger_info.get('Age', ''),
                '客舱等级': passenger_info.get('Pclass', ''),
                '票价': passenger_info.get('Fare', ''),
                '预测结果': output_data.get('prediction', ''),
                '生存概率': f"{output_data.get('survival_probability', 0):.2%}",
                '置信度': f"{output_data.get('confidence', 0):.2%}"
            })

        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)

        # 统计信息
        st.subheader("📊 统计信息")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("总预测次数", len(history))
        with col2:
            if len(df) > 0:
                survival_count = len(df[df['预测结果'] == '生还'])
                st.metric("预测生还", survival_count)
        with col3:
            if len(df) > 0:
                not_survived_count = len(df[df['预测结果'] == '遇难'])
                st.metric("预测遇难", not_survived_count)
        with col4:
            if len(df) > 0:
                avg_confidence = df['置信度'].str.rstrip('%').astype('float').mean()
                st.metric("平均置信度", f"{avg_confidence:.1f}%")

        # 优化的饼状图
        st.subheader("📈 预测结果分布")
        if len(df) > 0:
            # 创建更紧凑的饼状图
            fig, ax = plt.subplots(figsize=(5, 3))  # 进一步减小尺寸

            # 统计预测结果
            result_counts = df['预测结果'].value_counts()

            # 设置颜色
            colors = ['#51cf66', '#ff6b6b']  # 绿色-生还，红色-遇难
            explode = (0.03, 0.03)  # 更小的分离效果

            # 绘制饼图
            wedges, texts, autotexts = ax.pie(
                result_counts.values,
                labels=result_counts.index,
                autopct='%1.1f%%',
                startangle=90,
                colors=colors,
                explode=explode,
                shadow=False,  # 去掉阴影更简洁
                textprops={'fontsize': 9}  # 减小字体
            )

            # 美化文本
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(8)  # 进一步减小百分比字体

            for text in texts:
                text.set_fontsize(9)  # 减小标签字体
                text.set_fontweight('bold')

            ax.set_title('预测结果分布', fontsize=10, fontweight='bold', pad=15)  # 减小标题字体

            # 添加紧凑图例
            ax.legend(
                wedges,
                [f'{label}: {count}次' for label, count in zip(result_counts.index, result_counts.values)],
                title="预测结果",
                loc="center left",
                bbox_to_anchor=(1, 0, 0.5, 1),
                fontsize=8,  # 图例字体更小
                title_fontsize=9  # 图例标题字体
            )

            # 确保饼图是圆形
            ax.axis('equal')
            plt.tight_layout()

            st.pyplot(fig)

            # 添加详细统计信息
            st.markdown("#### 📋 详细统计")
            col1, col2 = st.columns(2)

            with col1:
                st.write("**生还分析**")
                if '生还' in result_counts:
                    survival_rate = result_counts['生还'] / len(df) * 100
                    st.metric("生还比例", f"{survival_rate:.1f}%")
                else:
                    st.write("暂无生还预测")

            with col2:
                st.write("**遇难分析**")
                if '遇难' in result_counts:
                    not_survived_rate = result_counts['遇难'] / len(df) * 100
                    st.metric("遇难比例", f"{not_survived_rate:.1f}%")
                else:
                    st.write("暂无遇难预测")

    except Exception as e:
        st.error(f"加载历史记录失败: {e}")


def show_comparison_tab():
    """模型对比标签页"""
    st.subheader("📊 模型对比分析")

    # 自动读取训练结果
    model_data = load_training_results()

    if not model_data:
        st.warning("📝 暂无训练结果，请先训练模型")
        if st.button("🚀 前往训练模型"):
            st.info("请在主界面选择模型训练功能")
        return

    # 创建横向柱状图对比准确率
    st.markdown("### 🎯 模型准确率对比")

    # 提取数据
    model_accuracies = {}
    for name, data in model_data.items():
        if name not in ['best_model', 'best_by_accuracy'] and 'test_accuracy' in data:
            model_accuracies[name] = data['test_accuracy']

    if not model_accuracies:
        st.error("❌ 训练结果数据格式不正确")
        return

    # 创建横向柱状图
    fig, ax = plt.subplots(figsize=(10, 4))

    models = list(model_accuracies.keys())
    accuracies = list(model_accuracies.values())

    # 创建横向柱状图
    y_pos = np.arange(len(models))
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    bars = ax.barh(y_pos, accuracies, color=colors, height=0.5)

    # 设置图表样式
    ax.set_xlabel('准确率', fontsize=10)
    ax.set_title('三种深度学习模型准确率对比', fontsize=12, fontweight='bold')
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
        if model_name not in ['best_model', 'best_by_accuracy'] and 'test_accuracy' in data:
            performance_data.append({
                '模型': model_name,
                '准确率': f"{data['test_accuracy']:.2%}",
                '损失': f"{data.get('test_loss', 0):.4f}",
                '参数数量': f"{data.get('parameters', 0):,}"
            })

    # 显示表格
    if performance_data:
        performance_df = pd.DataFrame(performance_data)
        st.dataframe(performance_df, use_container_width=True)

        # 找到最佳模型
        best_model_info = max(model_data.items(),
                              key=lambda x: x[1].get('test_accuracy', 0) if x[0] not in ['best_model',
                                                                                         'best_by_accuracy'] else 0)
        best_model_name = best_model_info[0]
        best_accuracy = best_model_info[1].get('test_accuracy', 0)

        # 模型性能总结
        st.markdown("### 🎯 性能对比总结")

        # 创建信息卡片
        cols = st.columns(len(performance_data))
        for i, (col, row) in enumerate(zip(cols, performance_data)):
            with col:
                medal = "🥇" if row['模型'] == best_model_name else "🥈" if i == 1 else "🥉"
                st.metric(
                    f"{medal} {row['模型']}",
                    row['准确率'],
                    "最佳模型" if row['模型'] == best_model_name else ""
                )

        # 模型特性描述
        model_descriptions = {
            'Pretrained_MLP': '基于预训练的多层感知机架构，具有残差连接和批量归一化',
            'Autoencoder_Pretrained': '使用自编码器进行预训练的特征提取器，适合复杂特征学习',
            'Transformer_Pretrained': '基于Transformer架构，具有多头注意力机制，适合序列特征建模'
        }

        st.markdown(f"""
        ### 📈 模型选择分析

        **🏆 为什么选择 {best_model_name}？**

        | 优势 | 说明 |
        |------|------|
        | 🚀 **最佳准确率** | {best_accuracy:.2%} 的测试准确率，优于其他模型 |
        | ⚡ **计算效率** | 适合生存预测任务的网络架构 |
        | 🎯 **任务匹配度** | 深度学习架构与Titanic数据特征匹配良好 |

        **💡 核心洞察**

        三种深度学习架构在Titanic生存预测任务中的表现：
        - {best_model_name} 在准确率和稳定性方面表现最佳
        - 不同的网络架构对特征的学习能力存在差异
        - 模型复杂度需要与数据特征复杂度相匹配

        **🚀 部署状态**

        系统已自动配置 **{best_model_name}** 作为默认预测模型，提供实时生存概率预测服务。
        """)

        # 显示模型特性
        st.markdown("### 🏗️ 模型架构特性")
        for model_name, description in model_descriptions.items():
            with st.expander(f"📋 {model_name} 模型特性"):
                st.write(f"**架构描述**: {description}")
                if model_name in model_accuracies:
                    st.write(f"**测试准确率**: {model_accuracies[model_name]:.2%}")

        # 展示训练曲线
        plots_dir = os.path.join(TITANIC_CONFIG['model_dir'], 'training_plots')
        plot_settings = {
            'Pretrained_MLP': {
                'title': 'Pretrained MLP',
                'path': 'Pretrained_MLP_training.png'
            },
            'Autoencoder_Pretrained': {
                'title': 'Autoencoder Pretrained',
                'path': 'Autoencoder_Pretrained_training.png'
            },
            'Transformer_Pretrained': {
                'title': 'Transformer Pretrained',
                'path': 'Transformer_Pretrained_training.png'
            }
        }

        st.markdown("### 📉 训练过程曲线")
        for key, meta in plot_settings.items():
            st.subheader(f"{meta['title']} 训练过程")

            plot_path = os.path.join(plots_dir, meta['path'])
            if os.path.exists(plot_path):
                st.image(plot_path, caption=f"{meta['title']} 训练曲线", use_container_width=True)
            else:
                st.info("暂未生成训练曲线，训练完成后自动展示。")

            st.markdown("---")
    else:
        st.error("❌ 无法加载性能对比数据")


def show_info_tab():
    """系统信息标签页"""
    st.subheader("ℹ️ 系统信息")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🎯 应用场景

        **🚢 Titanic生存预测**
        - **状态**: ✅ 已上线
        - **功能**: 乘客生存概率预测，支持多模型对比
        - **技术**: 三种深度学习神经网络架构
        - **准确率**: >80% (最佳模型)
        - **特点**: 实时预测、历史记录、性能分析

        **预测特征**
        - 客舱等级、性别、年龄
        - 票价、家庭关系
        - 登船港口、头衔等
        """)

    with col2:
        st.markdown("""
        ### 🛠️ 技术栈

        **深度学习框架**
        - TensorFlow 2.x
        - Keras API

        **神经网络架构**
        - 预训练多层感知机 (Pretrained MLP)
        - 自编码器预训练网络 (Autoencoder Pretrained)
        - Transformer预训练网络 (Transformer Pretrained)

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
        - 输入特征: 12个乘客特征
        - 输出结果: 生存概率 (0-1)
        - 最佳准确率: >80%
        - 模型数量: 3个对比模型

        **数据处理**
        - 自动化特征工程
        - 数据标准化
        - 缺失值处理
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
        - 训练结果持久化
        - 预测结果记录
        """)

    st.markdown("---")

    st.markdown("""
    ### 🔧 核心特性

    - ✅ **多模型对比**: 三种深度学习架构性能对比
    - ✅ **概率预测**: 输出0-1之间的生存概率
    - ✅ **可视化分析**: 完整的性能图表和对比分析
    - ✅ **数据持久化**: MySQL数据库存储预测记录
    - ✅ **实时预测**: 快速的生存概率计算
    - ✅ **用户友好**: 直观的参数输入界面
    """)