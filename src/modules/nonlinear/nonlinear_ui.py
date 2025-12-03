"""
非线性系统回归预测界面
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config import NONLINEAR_CONFIG
from src.database import UnifiedDatabase
from .predictor import NonlinearPredictor
from .transformer_trainer import train_transformer

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def show_nonlinear_interface():
    """显示非线性系统回归预测界面"""
    st.header("📊 非线性系统回归预测系统")
    
    # 使用指南
    show_usage_guide()
    
    # 创建标签页
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔮 正向预测", "🔄 反向预测", "📋 历史记录", 
        "📊 模型信息", "ℹ️ 系统信息"
    ])
    
    with tab1:
        show_forward_prediction_tab()
    
    with tab2:
        show_inverse_prediction_tab()
    
    with tab3:
        show_history_tab()
    
    with tab4:
        show_model_info_tab()
    
    with tab5:
        show_info_tab()


def show_usage_guide():
    """显示使用指南"""
    with st.expander("📖 使用指南和测试说明", expanded=True):
        st.markdown("""
        ### 🎯 场景4：非线性系统回归预测
        
        这是一个**多输入多输出的非线性系统**，用于模拟复杂的工程系统（如控制系统、信号处理系统等）。
        
        #### 🔮 正向预测（输入→输出）
        - **含义**：给定系统的5个输入参数，预测系统会产生哪3个输出值
        - **应用场景**：已知系统参数，想知道系统表现
        - **测试方法**：
          1. 在"正向预测"标签页输入5个数值（例如：0.1, 0.2, 0.0, 0.1, 0.0）
          2. 点击"开始预测"按钮
          3. 系统会显示预测的3个输出值
        - **示例**：输入温度、压力、流量等参数，预测系统的效率、能耗、稳定性
        
        #### 🔄 反向预测（输出→输入）
        - **含义**：给定期望的3个输出值，系统通过优化算法自动找到对应的5个输入参数
        - **应用场景**：已知目标输出，需要反推输入参数（逆向设计）
        - **测试方法**：
          1. 在"反向预测"标签页输入3个目标输出值（例如：1.5, 2.0, 0.8）
          2. 点击"开始反向预测"按钮
          3. 系统会通过梯度优化找到对应的5个输入值
          4. 显示实际预测输出、误差和迭代次数
        - **示例**：想要系统达到特定性能指标，反推需要设置哪些参数
        
        #### 💡 测试建议
        - **正向预测测试**：尝试不同的输入组合，观察输出变化规律
        - **反向预测测试**：设置合理的目标输出值（建议在-5到5之间），观察系统能否找到合适的输入
        - **对比测试**：先用正向预测得到输出，再用这个输出做反向预测，看能否还原原始输入
        
        #### 📊 系统特性
        - 输入维度：5个参数
        - 输出维度：3个指标
        - 非线性关系：使用三角函数、指数、对数等复杂函数组合
        - 模型架构：基于Transformer的回归模型
        """)
    st.markdown("---")


def show_forward_prediction_tab():
    """正向预测标签页"""
    st.subheader("🔮 正向预测：输入→输出")
    
    # 检查模型是否存在
    model_path = os.path.join(
        NONLINEAR_CONFIG['model_dir'],
        'saved_models',
        'transformer_regression_model.keras'
    )
    
    if not os.path.exists(model_path):
        st.warning("⚠️ 模型尚未训练，请先训练模型")
        if st.button("🚀 开始训练模型"):
            with st.spinner("正在训练模型，这可能需要几分钟..."):
                try:
                    train_transformer(force_retrain=True)
                    st.success("✅ 模型训练完成！请刷新页面")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 训练失败: {e}")
        return
    
    # 创建输入表单
    with st.form("forward_prediction_form"):
        st.markdown("### 请输入系统输入数据")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            input1 = st.number_input("输入 1", value=0.0, step=0.1, format="%.2f")
            input2 = st.number_input("输入 2", value=0.0, step=0.1, format="%.2f")
        
        with col2:
            input3 = st.number_input("输入 3", value=0.0, step=0.1, format="%.2f")
            input4 = st.number_input("输入 4", value=0.0, step=0.1, format="%.2f")
        
        with col3:
            input5 = st.number_input("输入 5", value=0.0, step=0.1, format="%.2f")
        
        submitted = st.form_submit_button("🔮 开始预测", use_container_width=True)
    
    if submitted:
        try:
            # 准备输入数据
            inputs = np.array([input1, input2, input3, input4, input5])
            
            # 加载预测器
            predictor = NonlinearPredictor()
            if not predictor.load_model():
                st.error("❌ 模型加载失败")
                return
            
            # 进行预测
            with st.spinner("正在预测..."):
                outputs, _ = predictor.predict(inputs)
            
            # 显示结果
            st.success("✅ 预测完成！")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 📥 输入数据")
                input_df = pd.DataFrame({
                    '输入': [f'输入 {i+1}' for i in range(5)],
                    '数值': inputs
                })
                st.dataframe(input_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("### 📤 预测输出")
                output_df = pd.DataFrame({
                    '输出': [f'输出 {i+1}' for i in range(3)],
                    '数值': outputs
                })
                st.dataframe(output_df, use_container_width=True, hide_index=True)
            
            # 可视化
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # 输入可视化
            ax1.bar(range(5), inputs, color='skyblue', alpha=0.7)
            ax1.set_xlabel('输入索引')
            ax1.set_ylabel('数值')
            ax1.set_title('输入数据')
            ax1.set_xticks(range(5))
            ax1.set_xticklabels([f'输入{i+1}' for i in range(5)])
            ax1.grid(True, alpha=0.3)
            
            # 输出可视化
            ax2.bar(range(3), outputs, color='lightcoral', alpha=0.7)
            ax2.set_xlabel('输出索引')
            ax2.set_ylabel('数值')
            ax2.set_title('预测输出')
            ax2.set_xticks(range(3))
            ax2.set_xticklabels([f'输出{i+1}' for i in range(3)])
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # 保存到数据库
            save_prediction_record(inputs, outputs, 'forward')
            
        except Exception as e:
            st.error(f"❌ 预测失败: {e}")
            import traceback
            st.code(traceback.format_exc())


def show_inverse_prediction_tab():
    """反向预测标签页"""
    st.subheader("🔄 反向预测：输出→输入")
    
    # 检查模型是否存在
    model_path = os.path.join(
        NONLINEAR_CONFIG['model_dir'],
        'saved_models',
        'transformer_regression_model.keras'
    )
    
    if not os.path.exists(model_path):
        st.warning("⚠️ 模型尚未训练，请先训练模型")
        return
    
    # 创建输入表单
    with st.form("inverse_prediction_form"):
        st.markdown("### 请输入目标输出数据")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            target_output1 = st.number_input("目标输出 1", value=0.0, step=0.1, format="%.2f")
        
        with col2:
            target_output2 = st.number_input("目标输出 2", value=0.0, step=0.1, format="%.2f")
        
        with col3:
            target_output3 = st.number_input("目标输出 3", value=0.0, step=0.1, format="%.2f")
        
        submitted = st.form_submit_button("🔄 开始反向预测", use_container_width=True)
    
    if submitted:
        try:
            # 准备目标输出数据
            target_outputs = np.array([target_output1, target_output2, target_output3])
            
            # 加载预测器
            predictor = NonlinearPredictor()
            if not predictor.load_model():
                st.error("❌ 模型加载失败")
                return
            
            # 进行反向预测
            with st.spinner("正在反向预测（可能需要几秒钟）..."):
                predicted_inputs, predicted_outputs, mse, iterations = predictor.inverse_predict(
                    target_outputs
                )
            
            # 显示结果
            st.success("✅ 反向预测完成！")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🎯 目标输出")
                target_df = pd.DataFrame({
                    '输出': [f'输出 {i+1}' for i in range(3)],
                    '目标值': target_outputs
                })
                st.dataframe(target_df, use_container_width=True, hide_index=True)
            
            with col2:
                st.markdown("### 📥 预测输入")
                input_df = pd.DataFrame({
                    '输入': [f'输入 {i+1}' for i in range(5)],
                    '预测值': predicted_inputs
                })
                st.dataframe(input_df, use_container_width=True, hide_index=True)
            
            # 显示预测输出和误差
            st.markdown("### 📊 预测结果")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("预测输出 1", f"{predicted_outputs[0]:.4f}")
            with col2:
                st.metric("预测输出 2", f"{predicted_outputs[1]:.4f}")
            with col3:
                st.metric("预测输出 3", f"{predicted_outputs[2]:.4f}")
            
            st.metric("均方误差 (MSE)", f"{mse:.6f}")
            st.metric("迭代次数", f"{iterations}")
            
            # 可视化
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            # 目标输出 vs 预测输出
            axes[0].bar(range(3), target_outputs, alpha=0.5, label='目标输出', color='blue')
            axes[0].bar(range(3), predicted_outputs, alpha=0.5, label='预测输出', color='red')
            axes[0].set_xlabel('输出索引')
            axes[0].set_ylabel('数值')
            axes[0].set_title('目标输出 vs 预测输出')
            axes[0].set_xticks(range(3))
            axes[0].set_xticklabels([f'输出{i+1}' for i in range(3)])
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # 预测输入
            axes[1].bar(range(5), predicted_inputs, color='green', alpha=0.7)
            axes[1].set_xlabel('输入索引')
            axes[1].set_ylabel('数值')
            axes[1].set_title('预测输入')
            axes[1].set_xticks(range(5))
            axes[1].set_xticklabels([f'输入{i+1}' for i in range(5)])
            axes[1].grid(True, alpha=0.3)
            
            # 误差分析
            errors = np.abs(target_outputs - predicted_outputs)
            axes[2].bar(range(3), errors, color='orange', alpha=0.7)
            axes[2].set_xlabel('输出索引')
            axes[2].set_ylabel('绝对误差')
            axes[2].set_title('预测误差')
            axes[2].set_xticks(range(3))
            axes[2].set_xticklabels([f'输出{i+1}' for i in range(3)])
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # 保存到数据库
            save_prediction_record(
                predicted_inputs, 
                {'target': target_outputs.tolist(), 'predicted': predicted_outputs.tolist(), 'mse': float(mse)},
                'inverse'
            )
            
        except Exception as e:
            st.error(f"❌ 反向预测失败: {e}")
            import traceback
            st.code(traceback.format_exc())


def show_history_tab():
    """历史记录标签页"""
    st.subheader("📋 预测历史记录")
    
    # 初始化session_state
    if 'clear_confirm_nonlinear' not in st.session_state:
        st.session_state.clear_confirm_nonlinear = False
    
    # 按钮布局
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("🔄 刷新记录", use_container_width=True):
            st.rerun()
    
    with col2:
        # 清空历史数据按钮
        if st.button("🗑️ 清空历史数据", use_container_width=True, type="secondary"):
            st.session_state.clear_confirm_nonlinear = True
    
    # 确认对话框
    if st.session_state.clear_confirm_nonlinear:
        st.warning("⚠️ 即将清空所有非线性系统预测记录，此操作不可恢复！")
        confirm_col1, confirm_col2 = st.columns(2)
        with confirm_col1:
            if st.button("✅ 确认清空", use_container_width=True, type="primary"):
                db = UnifiedDatabase()
                if db.clear_predictions_by_scene('nonlinear'):
                    st.success("✅ 历史数据已清空")
                    st.session_state.clear_confirm_nonlinear = False
                    st.rerun()
                else:
                    st.error("❌ 清空历史数据失败")
        with confirm_col2:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.clear_confirm_nonlinear = False
                st.rerun()
    
    try:
        db = UnifiedDatabase()
        predictions = db.get_predictions_by_scene('nonlinear')
        
        if not predictions:
            st.info("📝 暂无预测历史记录")
            return
        
        st.write(f"📈 共找到 **{len(predictions)}** 条预测记录")
        
        # 转换为DataFrame显示
        df_data = []
        for pred in predictions:
            try:
                # 数据库返回的是字典格式
                input_data = json.loads(pred.get('input_data', '{}')) if pred.get('input_data') else {}
                output_data = json.loads(pred.get('output_result', '{}')) if pred.get('output_result') else {}
                created_at = pred.get('created_at', '')
                confidence = pred.get('confidence', 0) if pred.get('confidence') else 0
                
                # 解析输入数据
                inputs = input_data.get('inputs', [])
                pred_type = input_data.get('type', 'forward')
                
                # 解析输出数据
                if pred_type == 'forward':
                    outputs = output_data.get('outputs', [])
                    # 格式化显示
                    input_str = ', '.join([f"{x:.3f}" for x in inputs]) if isinstance(inputs, list) else str(inputs)
                    output_str = ', '.join([f"{x:.3f}" for x in outputs]) if isinstance(outputs, list) else str(outputs)
                    
                    df_data.append({
                        '时间': created_at,
                        '预测类型': '🔮 正向预测',
                        '输入1': inputs[0] if len(inputs) > 0 else 'N/A',
                        '输入2': inputs[1] if len(inputs) > 1 else 'N/A',
                        '输入3': inputs[2] if len(inputs) > 2 else 'N/A',
                        '输入4': inputs[3] if len(inputs) > 3 else 'N/A',
                        '输入5': inputs[4] if len(inputs) > 4 else 'N/A',
                        '输出1': outputs[0] if len(outputs) > 0 else 'N/A',
                        '输出2': outputs[1] if len(outputs) > 1 else 'N/A',
                        '输出3': outputs[2] if len(outputs) > 2 else 'N/A',
                        '置信度': f"{confidence:.2%}" if confidence else 'N/A'
                    })
                else:
                    # 反向预测
                    target_outputs = output_data.get('target', [])
                    predicted_outputs = output_data.get('predicted', [])
                    predicted_inputs = inputs  # 反向预测时，inputs是预测的输入
                    mse = output_data.get('mse', 0)
                    
                    df_data.append({
                        '时间': created_at,
                        '预测类型': '🔄 反向预测',
                        '目标输出1': target_outputs[0] if len(target_outputs) > 0 else 'N/A',
                        '目标输出2': target_outputs[1] if len(target_outputs) > 1 else 'N/A',
                        '目标输出3': target_outputs[2] if len(target_outputs) > 2 else 'N/A',
                        '预测输入1': predicted_inputs[0] if len(predicted_inputs) > 0 else 'N/A',
                        '预测输入2': predicted_inputs[1] if len(predicted_inputs) > 1 else 'N/A',
                        '预测输入3': predicted_inputs[2] if len(predicted_inputs) > 2 else 'N/A',
                        '预测输入4': predicted_inputs[3] if len(predicted_inputs) > 3 else 'N/A',
                        '预测输入5': predicted_inputs[4] if len(predicted_inputs) > 4 else 'N/A',
                        '实际输出1': predicted_outputs[0] if len(predicted_outputs) > 0 else 'N/A',
                        '实际输出2': predicted_outputs[1] if len(predicted_outputs) > 1 else 'N/A',
                        '实际输出3': predicted_outputs[2] if len(predicted_outputs) > 2 else 'N/A',
                        'MSE误差': f"{mse:.6f}" if mse else 'N/A',
                        '置信度': f"{confidence:.2%}" if confidence else 'N/A'
                    })
            except Exception as e:
                st.warning(f"解析记录时出错: {e}")
                continue
        
        if df_data:
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # 统计信息
            st.subheader("📊 统计信息")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("总预测次数", len(df_data))
            
            with col2:
                forward_count = len([r for r in df_data if r.get('预测类型', '').startswith('🔮')])
                st.metric("正向预测", forward_count)
            
            with col3:
                inverse_count = len([r for r in df_data if r.get('预测类型', '').startswith('🔄')])
                st.metric("反向预测", inverse_count)
            
            with col4:
                if df_data:
                    confidences = [float(r.get('置信度', '0%').rstrip('%')) for r in df_data if r.get('置信度', 'N/A') != 'N/A']
                    if confidences:
                        avg_confidence = np.mean(confidences)
                        st.metric("平均置信度", f"{avg_confidence:.1f}%")
                    else:
                        st.metric("平均置信度", "N/A")
            
            # 预测类型分布
            if len(df_data) > 0:
                st.subheader("📈 预测类型分布")
                type_counts = {}
                for record in df_data:
                    pred_type = record.get('预测类型', '未知')
                    type_counts[pred_type] = type_counts.get(pred_type, 0) + 1
                
                col1, col2 = st.columns(2)
                with col1:
                    st.bar_chart(type_counts)
                with col2:
                    for pred_type, count in type_counts.items():
                        percentage = (count / len(df_data)) * 100
                        st.write(f"{pred_type}: {count} 次 ({percentage:.1f}%)")
        else:
            st.info("📭 暂无有效预测记录")
                
    except Exception as e:
        st.error(f"❌ 加载历史记录失败: {e}")
        import traceback
        st.code(traceback.format_exc())


def show_model_info_tab():
    """模型信息标签页"""
    st.subheader("📊 模型信息")
    
    results_path = os.path.join(NONLINEAR_CONFIG['model_dir'], 'training_results.json')
    
    if not os.path.exists(results_path):
        st.warning("⚠️ 模型尚未训练")
        return
    
    try:
        import json
        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        if 'Transformer_Regression' in results:
            model_data = results['Transformer_Regression']
            
            st.markdown("### 🎯 模型性能指标")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("测试损失 (MSE)", f"{model_data.get('test_mse', 'N/A'):.6f}")
            with col2:
                st.metric("测试 MAE", f"{model_data.get('test_mae', 'N/A'):.6f}")
            with col3:
                st.metric("测试 R²", f"{model_data.get('test_r2', 'N/A'):.4f}")
            with col4:
                st.metric("模型参数", f"{model_data.get('parameters', 0):,}")
            
            # 显示训练曲线
            if 'plot_path' in model_data and os.path.exists(model_data['plot_path']):
                st.markdown("### 📈 训练曲线")
                st.image(model_data['plot_path'], use_container_width=True)
            
            # 模型说明
            st.markdown("### 📝 模型说明")
            st.info("""
            **Transformer 回归模型**
            
            - 使用 Transformer 架构进行非线性系统回归预测
            - 支持多输入多输出映射
            - 模型精度: R² ≥ 0.70
            - 支持正向预测和反向预测
            """)
        else:
            st.warning("⚠️ 未找到模型训练结果")
            
    except Exception as e:
        st.error(f"❌ 加载模型信息失败: {e}")


def show_info_tab():
    """系统信息标签页"""
    st.subheader("ℹ️ 系统信息")
    
    st.markdown("""
    ### 📋 系统特性
    
    - **模型架构**: Transformer-based Regression
    - **输入维度**: 5
    - **输出维度**: 3
    - **预测精度**: R² ≥ 0.70
    
    ### 🔧 技术细节
    
    - 使用 Transformer 编码器提取特征
    - 多层注意力机制捕获非线性关系
    - 支持正向预测（输入→输出）
    - 支持反向预测（输出→输入，使用梯度优化）
    
    ### 💾 数据存储
    
    - 所有预测记录自动保存到数据库
    - 支持查看历史记录和统计分析
    """)
    
    st.markdown("---")
    st.markdown("### 📁 文件路径")
    st.code(f"""
    数据目录: {NONLINEAR_CONFIG['data_path']}
    模型目录: {NONLINEAR_CONFIG['model_dir']}
    """)


def save_prediction_record(inputs, outputs, prediction_type='forward'):
    """保存预测记录到数据库"""
    try:
        db = UnifiedDatabase()
        
        input_data = {
            'inputs': inputs.tolist() if isinstance(inputs, np.ndarray) else inputs,
            'type': prediction_type,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        if prediction_type == 'forward':
            output_data = {
                'outputs': outputs.tolist() if isinstance(outputs, np.ndarray) else outputs,
                'type': 'forward'
            }
            confidence = 0.95  # 正向预测置信度
        else:
            output_data = outputs  # 已经是字典
            confidence = 1.0 - min(outputs.get('mse', 1.0), 1.0)  # 基于MSE计算置信度
        
        success = db.save_general_prediction(
            scene_name='nonlinear',
            input_data=input_data,
            output_result=output_data,
            confidence=confidence
        )
        
        if success:
            st.success("💾 预测记录已保存")
    except Exception as e:
        st.warning(f"保存记录失败: {e}")

