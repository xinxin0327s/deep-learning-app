"""
Streamlit 界面占位：自动驾驶目标检测

后续会依赖训练完成的 YOLO 模型与数据库记录，此处先提供
统一的界面骨架，确保场景路由接入后不会报错。
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import AUTODRIVE_CONFIG
from src.database import UnifiedDatabase
from .predictor import AutodrivePredictor
from .training_utils import load_autodrive_training_results


def show_autodrive_interface() -> None:
    """场景5 UI 主入口"""
    st.header("🚗 自动驾驶目标检测系统")
    show_usage_guide()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🎯 目标检测", "📋 历史记录", "📊 模型信息", "ℹ️ 系统信息"]
    )

    with tab1:
        show_detection_tab()

    with tab2:
        show_history_tab()

    with tab3:
        show_model_info_tab()

    with tab4:
        show_system_info_tab()


def show_usage_guide() -> None:
    """统一的使用指南说明"""
    st.markdown(
        """
        ### 📝 使用指南

        1. **目标检测**：在"目标检测"页上传街景图片并点击"开始检测"获取实时结果  
        2. **历史记录**：在"历史记录"页查看检测列表、置信度统计并支持一键清空  
        3. **模型信息**：通过"模型信息"页了解最新 mAP、Precision/Recall 及训练曲线  
        4. **系统信息**：在"系统信息"页查阅开发路线、技术栈与部署提示
        """
    )
    st.markdown("---")


def show_detection_tab() -> None:
    """目标检测体验标签页"""
    st.subheader("🎯 目标检测")
    st.markdown(
        """
        - 上传街景图片即可体验车辆 / 行人 / 骑行人检测
        - 系统默认加载 `best_yolo_model.pt` 并优先使用 GPU 推理
        - 每次检测结果会自动进入历史记录，便于课堂演示或复盘
        """
    )
    prediction_demo()


def show_model_info_tab() -> None:
    """模型信息标签页"""
    st.subheader("📊 模型性能指标")
    best_model = training_status_card()
    if not best_model:
        return

    st.markdown("---")
    show_training_curves(best_model)
    st.markdown("---")
    show_model_notes(best_model)


def format_percentage(value: Any) -> str:
    """将数值统一转换成百分比字符串"""
    try:
        if value is None:
            return "N/A"
        numeric = float(value)
        if numeric > 1:
            # 已经是百分制
            return f"{numeric:.2f}%"
        return f"{numeric * 100:.2f}%"
    except (TypeError, ValueError):
        return str(value) if value is not None else "N/A"


def show_system_info_tab() -> None:
    """系统信息标签页"""
    st.subheader("ℹ️ 系统信息与规划")
    roadmap_card()
    st.markdown(
        """
        ### 🛠️ 技术特性

        - **检测模型**：Ultralytics YOLOv8-n（可切换 s/m/l/x）  
        - **类别覆盖**：Car / Pedestrian / Cyclist / Truck / Tram 等 8 类  
        - **推理封装**：统一 `AutodrivePredictor` 接口，支持 CPU & GPU  
        - **部署形态**：Streamlit 单页应用 + 模块化训练脚本
        """
    )
    st.markdown("---")
    st.markdown(
        """
        ### 🚦 使用提示

        - 训练完成后会自动同步 `best_yolo_model.pt` 到 `models/autodrive/saved_models`  
        - 若在无 GPU 环境训练，可通过 `--workers 0 --batch_size 4` 降低资源占用  
        - 所有曲线、混淆矩阵等可视化均保存在每次 run 的 `save_dir` 下
        """
    )


def show_history_tab() -> None:
    """历史记录标签页"""
    st.subheader("📋 检测历史记录")

    if "clear_confirm_autodrive" not in st.session_state:
        st.session_state.clear_confirm_autodrive = False

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        if st.button("🔄 刷新记录", use_container_width=True):
            st.rerun()
    with btn_col2:
        if st.button("🗑️ 清空历史数据", use_container_width=True, type="secondary"):
            st.session_state.clear_confirm_autodrive = True

    if st.session_state.clear_confirm_autodrive:
        st.info("⚠️ 即将清空所有自动驾驶检测记录，此操作不可恢复。")
        confirm_col1, confirm_col2 = st.columns(2)
        with confirm_col1:
            if st.button("✅ 确认清空", use_container_width=True, type="primary"):
                clear_history_records()
                st.session_state.clear_confirm_autodrive = False
                st.success("✅ 历史记录已清空")
                st.rerun()
        with confirm_col2:
            if st.button("❌ 取消", use_container_width=True):
                st.session_state.clear_confirm_autodrive = False
                st.rerun()

    records = load_history_records()
    if not records:
        st.info("暂无检测记录，先在“目标检测”标签页完成一次推理吧。")
        return

    rows: List[Dict[str, Any]] = []
    for record in records:
        try:
            inputs = json.loads(record.get("input_data") or "{}")
        except json.JSONDecodeError:
            inputs = {}

        try:
            outputs = json.loads(record.get("output_result") or "{}")
        except json.JSONDecodeError:
            outputs = {}

        detections = outputs.get("detections", [])
        best_conf = max((det.get("confidence", 0.0) for det in detections), default=0.0)
        labels = sorted({det.get("label", "未知") for det in detections})

        rows.append(
            {
                "图像文件": inputs.get("filename") or record.get("file_name", "未知"),
                "检测数量": len(detections),
                "最高置信度": f"{best_conf * 100:.1f}%",
                "涉及类别": " / ".join(labels) if labels else "—",
                "记录时间": str(record.get("created_at")),
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    total_records = len(df)
    avg_conf = df["最高置信度"].str.rstrip("%").astype(float).mean() if total_records else 0.0

    stats_col1, stats_col2 = st.columns(2)
    stats_col1.metric("累计检测次数", total_records)
    stats_col2.metric("平均最高置信度", f"{avg_conf:.1f}%")


def training_status_card() -> Dict[str, Any] | None:
    """展示训练结果"""
    st.markdown("### 🎯 核心指标（检测精度 & 损失）")
    results = load_autodrive_training_results()
    if not results:
        st.info("尚未检测到训练结果，完成一次 YOLO 训练后会自动展示指标。")
        return None

    best_model = results.get("best_model") or results.get("latest_run")
    if not best_model:
        st.info("训练记录文件存在，但尚未找到有效的模型摘要。")
        return None

    metrics = _resolve_model_metrics(best_model)
    best_model["metrics"] = metrics

    # 第一行：核心评估指标（统一百分比显示）
    metric_mapping = [
        ("IoU=0.5下的平均检测精度 mAP50", "mAP50"),                # IoU=0.5 下的平均检测精度
        ("IoU=0.5~0.95下的综合检测精度 mAP50-95", "mAP50-95"),     # IoU=0.5~0.95 下的综合检测精度
        ("精确率 Precision", "precision"),            # 模型预测为正中有多少是真的正样本
        ("召回率 Recall", "recall"),                 # 所有真实正样本中被模型找出的比例
    ]
    cols_top = st.columns(4)
    for col, (label, key) in zip(cols_top, metric_mapping):
        col.metric(label, format_percentage(metrics.get(key)))

    # 第二行：Loss 指标，与上面保持 4 列对齐，最后一列为空占位
    loss_mapping = [
        ("框回归损失 Box Loss", "box_loss"),          # 边界框位置误差
        ("分类损失 Cls Loss", "cls_loss"),            # 类别预测误差
        ("目标损失 Obj Loss", "obj_loss"),            # 目标存在性/分布误差（DFL）
        ("", None),
    ]
    cols_bottom = st.columns(4)
    for col, (label, key) in zip(cols_bottom, loss_mapping):
        if key is None:
            col.metric(label, "")
        else:
            col.metric(label, format_decimal(metrics.get(key)))

    return best_model


def show_training_curves(best_model: Dict[str, Any]) -> None:
    """展示最新训练曲线/混淆矩阵"""
    st.subheader("📉 训练曲线与可视化")
    save_dir = Path(best_model.get("save_dir")) if best_model.get("save_dir") else None

    plot_entries = _collect_training_plots(save_dir)

    if not plot_entries:
        st.info("尚未找到训练曲线，可完成一次 YOLO 训练后自动生成（训练完成会同步到 `training_plots` 目录）。")
        return

    for plot_path, caption in plot_entries:
        st.image(str(plot_path), caption=caption, use_container_width=True)


def show_model_notes(best_model: Dict[str, Any]) -> None:
    """显示模型说明与文件路径"""
    st.subheader("📝 模型说明")
    st.info(
        """
        - 单模型：YOLOv8-n，默认启用 GPU 训练 / 推理  
        - 训练数据：Scene5 自动驾驶数据（KITTI → YOLO 标注）  
        - 指标获取：自动解析 Ultralytics 导出的 results.csv，并在训练结束后同步到 `training_plots/latest_metrics.json`
        """
    )


def load_history_records() -> List[Dict[str, Any]]:
    """读取历史检测记录"""
    try:
        db = UnifiedDatabase()
        return db.get_predictions_by_scene("autodrive")
    except Exception:
        return []


def clear_history_records() -> None:
    """清空历史记录"""
    try:
        db = UnifiedDatabase()
        db.clear_predictions_by_scene("autodrive")
    except Exception as exc:
        st.error(f"清空历史记录失败：{exc}")


def save_detection_history(filename: str, image_bytes: bytes, detections: List[Dict[str, Any]]) -> None:
    """保存单次检测结果"""
    try:
        db = UnifiedDatabase()
        input_data = {"filename": filename}
        output_data = {"detections": detections}
        best_conf = max((det.get("confidence", 0.0) for det in detections), default=0.0)

        db.save_general_prediction(
            scene_name="autodrive",
            input_data=input_data,
            output_result=output_data,
            confidence=best_conf,
            file_data=image_bytes,
            file_name=filename,
        )
    except Exception:
        # 记录失败不影响推理体验
        pass


def prediction_demo() -> None:
    """推理体验"""
    st.subheader("🖼️ 推理与结果展示")
    predictor = load_predictor()
    if predictor is None:
        st.info("未检测到可用的 YOLO 权重，请先完成训练并确保权重位于下列路径：")
        st.code(AUTODRIVE_CONFIG["saved_model_path"])
        return

    with st.form("autodrive_detection_form"):
        uploaded_file = st.file_uploader(
            "上传一张街景图片（JPG/PNG）", type=["jpg", "jpeg", "png"], accept_multiple_files=False
        )
        submitted = st.form_submit_button("🚀 开始检测", use_container_width=True)

    if not submitted:
        st.caption("选择图片后点击“开始检测”即可得到推理结果。")
        return

    if uploaded_file is None:
        st.info("请先选择需要检测的图片。")
        return

    bytes_data = uploaded_file.read()
    try:
        with st.spinner("模型正在推理，请稍候..."):
            result = predictor.predict(bytes_data)
    except Exception as exc:  # pragma: no cover - UI 错误提示
        st.error(f"推理失败：{exc}")
        return

    detections = result.get("detections", [])
    st.success("检测完成，结果已同步到历史记录。")

    st.image(result["preview"], caption="检测结果", use_container_width=True)

    total_targets = len(detections)
    best_conf = max((det.get("confidence", 0.0) for det in detections), default=0.0)
    unique_labels = sorted({det.get("label", "未知") for det in detections})

    col1, col2, col3 = st.columns(3)
    col1.metric("检测目标数", total_targets)
    col2.metric("最高置信度", f"{best_conf * 100:.1f}%")
    col3.metric("涉及类别", " / ".join(unique_labels) if unique_labels else "暂无")

    if detections:
        df = pd.DataFrame(detections)
        if "confidence" in df.columns:
            df["confidence"] = df["confidence"].apply(lambda v: f"{float(v) * 100:.1f}%")
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("未检测到明显目标，可尝试更清晰的道路场景。")

    save_detection_history(uploaded_file.name, bytes_data, detections)


def roadmap_card() -> None:
    """开发路线提示"""
    st.subheader("🛣️ 场景5开发路线")
    st.markdown(
        """
        1. **数据准备**：KITTI 图像与标签 → YOLO txt（规范化坐标 + 划分 train/val/test）  
        2. **模型训练**：使用 Ultralytics YOLOv8/YOLOv5，输出 best.pt 与训练曲线  
        3. **推理封装**：统一 Predictor 接口，支持单图/批量/视频检测  
        4. **界面联动**：Streamlit 多标签页接入预测、历史、模型对比与说明  
        """
    )


@st.cache_resource(show_spinner=False)
def load_predictor() -> AutodrivePredictor | None:
    predictor = AutodrivePredictor()
    if predictor.load_model():
        return predictor
    return None


def _collect_training_plots(save_dir: Path | None) -> List[tuple[Path, str]]:
    """优先从 training_plots 目录读取可视化文件，缺失时回退到原始 run 目录。"""
    curated_dir = Path(AUTODRIVE_CONFIG["training_plots_dir"])
    curated_mapping: List[tuple[str, str]] = [
        # 优先支持英文文件名，避免在不同系统上出现乱码
        ("results.png", "训练损失与 mAP 曲线"),
        ("BoxPR_curve.png", "目标框精准率 / 召回率"),
        ("confusion_matrix_normalized.png", "归一化混淆矩阵"),
        # 保留对旧中文文件名的兼容，方便已有项目不必手动改名
        ("训练损失与mAP曲线.png", "训练损失与 mAP 曲线"),
        ("目标框精准率召回率曲线.png", "目标框精准率 / 召回率"),
        ("归一化混淆矩阵.png", "归一化混淆矩阵"),
    ]

    plot_entries: List[tuple[Path, str]] = []
    for filename, caption in curated_mapping:
        candidate = curated_dir / filename
        if candidate.exists():
            plot_entries.append((candidate, caption))

    if plot_entries:
        return plot_entries

    if not save_dir or not save_dir.exists():
        return []

    fallback_mapping: List[tuple[str, str]] = [
        ("results.png", "训练损失与 mAP 曲线"),
        ("BoxPR_curve.png", "目标框精准率 / 召回率"),
        ("confusion_matrix_normalized.png", "归一化混淆矩阵"),
    ]

    for filename, caption in fallback_mapping:
        candidate = save_dir / filename
        if candidate.exists():
            plot_entries.append((candidate, caption))

    return plot_entries


def _resolve_model_metrics(best_model: Dict[str, Any]) -> Dict[str, Any]:
    """优先使用存储指标，并对缺失项尝试从最新训练结果或曲线目录回填。"""
    resolved: Dict[str, Any] = {}
    metrics = best_model.get("metrics") or {}
    resolved.update({k: v for k, v in metrics.items() if v is not None})

    # 先尝试从 training_plots/latest_metrics.json 补齐缺失指标
    snapshot = _load_metrics_snapshot(best_model)
    for k, v in snapshot.items():
        if v is not None and resolved.get(k) is None:
            resolved[k] = v

    # 若仍有缺失，再尝试从当前 run 的 results.csv 解析补齐
    parsed = _parse_metrics_from_run(best_model.get("save_dir"))
    for k, v in parsed.items():
        if v is not None and resolved.get(k) is None:
            resolved[k] = v

    return resolved


def _load_metrics_snapshot(best_model: Dict[str, Any]) -> Dict[str, Any]:
    """读取 training_plots/latest_metrics.json 作为兜底。"""
    plots_dir = Path(AUTODRIVE_CONFIG["training_plots_dir"])
    snapshot_path = plots_dir / "latest_metrics.json"
    if not snapshot_path.exists():
        return {}

    try:
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

    source = payload.get("source")
    if source and best_model.get("save_dir") and Path(source) != Path(best_model["save_dir"]):
        return {}

    return payload.get("metrics", {})


def _parse_metrics_from_run(save_dir: str | None) -> Dict[str, Any]:
    if not save_dir:
        return {}
    run_dir = Path(save_dir)
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        return _parse_results_csv(csv_path)
    return {}


def _parse_results_csv(csv_path: Path) -> Dict[str, Any]:
    """解析 Ultralytics 的 results.csv 填充指标。"""
    best_row: Dict[str, Any] | None = None
    best_map = -1.0
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            try:
                current_map = float(row.get("metrics/mAP50(B)", row.get("metrics/mAP50", 0)) or 0)
            except (TypeError, ValueError):
                current_map = 0.0
            if current_map >= best_map:
                best_map = current_map
                best_row = row

    if not best_row:
        return {}

    def _extract(aliases: List[str]) -> Any:
        for key in aliases:
            if key in best_row and best_row[key] not in (None, ""):
                try:
                    return round(float(best_row[key]), 4)
                except (TypeError, ValueError):
                    continue
        return None

    obj_loss = _extract(["val/dfl_loss", "train/dfl_loss"])
    return {
        "precision": _extract(["metrics/precision(B)", "metrics/precision"]),
        "recall": _extract(["metrics/recall(B)", "metrics/recall"]),
        "mAP50": _extract(["metrics/mAP50(B)", "metrics/mAP50"]),
        "mAP50-95": _extract(["metrics/mAP50-95(B)", "metrics/mAP50-95"]),
        "box_loss": _extract(["val/box_loss", "train/box_loss"]),
        "cls_loss": _extract(["val/cls_loss", "train/cls_loss"]),
        "obj_loss": obj_loss,
    }


def format_decimal(value: Any, decimals: int = 4) -> str:
    try:
        if value is None:
            return "N/A"
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return "N/A"

