# main.py - 深度学习综合应用系统主程序
import os
import sys
import subprocess
from pathlib import Path

# 彻底修复路径问题
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))


def main():
    print("=" * 60)
    print("🧠 深度学习综合应用系统")
    print("=" * 60)
    print("基于深度学习的多场景AI应用平台")
    print("=" * 60)

    while True:
        print("\n请选择操作:")
        print("1. 🌐 启动统一Web界面")
        print("2. 🌸 花卉分类功能测试")
        print("3. 🚢 Titanic生存预测功能测试")
        print("4. 👗 时尚服饰分类功能测试")
        print("5. 🗄️ 初始化数据库")
        print("6. 🏋️ 训练VGG16模型")
        print("7. 🏋️ 训练ResNet50模型")
        print("8. 🏋️ 训练MobileNetV2模型")
        print("9. 🏋️ 训练Titanic预训练MLP模型")
        print("10. 🏋️ 训练Titanic自编码器预训练模型")
        print("11. 🏋️ 训练Titanic Transformer预训练模型")
        print("12. 👗 训练EfficientNetV2B0时尚模型")
        print("13. 👗 训练DenseNet121时尚模型")
        print("14. 👗 训练MobileNetV2时尚模型")
        print("15. 📈 非线性系统回归预测功能测试")
        print("16. 🏋️ 训练Transformer非线性系统回归模型")
        print("17. 🚗 训练自动驾驶YOLO模型")
        print("18. 🚗 自动驾驶YOLO推理测试")
        print("19. 🚪 退出系统")

        try:
            choice = input("\n请输入选择 (1-19): ").strip()

            if choice == "1":
                start_web_interface()
            elif choice == "2":
                test_flower_predictor()
            elif choice == "3":
                test_titanic_predictor()
            elif choice == "4":
                test_fashion_predictor()
            elif choice == "5":
                init_database()
            elif choice == "6":
                train_vgg16_model()
            elif choice == "7":
                train_resnet50_model()
            elif choice == "8":
                train_mobilenetv2_model()
            elif choice == "9":
                train_pretrained_mlp()
            elif choice == "10":
                train_autoencoder_pretrained()
            elif choice == "11":
                train_transformer_pretrained()
            elif choice == "12":
                train_efficientnet_fashion_model()
            elif choice == "13":
                train_densenet121_fashion_model()
            elif choice == "14":
                train_mobilenetv2_fashion_model()
            elif choice == "15":
                test_nonlinear_predictor()
            elif choice == "16":
                train_transformer_nonlinear_model()
            elif choice == "17":
                train_autodrive_yolo_model()
            elif choice == "18":
                test_autodrive_predictor()
            elif choice == "19":
                exit_system()
            else:
                print("❌ 无效选择，请重新输入")
        except KeyboardInterrupt:
            print("\n\n感谢使用！再见！👋")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")


def start_web_interface():
    """启动Web界面"""
    print("\n启动统一Web界面...")
    print("在浏览器中打开: http://localhost:8501")
    print("按 Ctrl+C 停止服务器")
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run",
            os.path.join("src", "app.py"),
            "--server.address", "localhost",
            "--server.port", "8501"
        ], cwd=BASE_DIR)
    except KeyboardInterrupt:
        print("\nWeb服务器已停止")


def test_flower_predictor():
    """测试花卉预测器"""
    print("\n测试花卉分类功能...")
    try:
        from src.modules.flowers.predictor import flower_predictor
        if flower_predictor.model is not None:
            print("✅ 花卉预测器工作正常")
            print("🔍 模型已加载，可以正常进行预测")
        else:
            print("❌ 花卉预测器未就绪，请先训练模型")
    except Exception as e:
        print(f"❌ 测试失败: {e}")


def test_titanic_predictor():
    """测试Titanic预测器"""
    print("\n测试Titanic生存预测功能...")
    try:
        from src.modules.titanic.predictor import titanic_predictor
        if titanic_predictor.model is not None:
            print("✅ Titanic预测器工作正常")
            print("🔍 模型已加载，可以正常进行预测")

            # 测试一个示例预测
            test_passenger = {
                'Pclass': 1,
                'Sex': 'female',
                'Age': 25,
                'SibSp': 0,
                'Parch': 0,
                'Fare': 100.0,
                'Embarked': 'S',
                'Title': 'Miss',
                'FamilySize': 1,
                'IsAlone': 1,
                'FareGroup': 4,
                'AgeGroup': 3,
                'Deck': 'Unknown'
            }

            probability = titanic_predictor.predict_survival(test_passenger)
            print(f"📊 测试预测结果: 生存概率 {probability:.2%}")

        else:
            print("❌ Titanic预测器未就绪，请先训练模型")
    except Exception as e:
        print(f"❌ 测试失败: {e}")


def test_fashion_predictor():
    """测试时尚服饰预测器"""
    print("\n测试时尚服饰分类功能...")
    try:
        from src.modules.fashion.predictor import fashion_predictor
        if fashion_predictor.model is not None:
            print("✅ 时尚服饰预测器工作正常")
            print("🔍 模型已加载，可以正常进行预测")

            # 测试示例预测
            print("📊 时尚服饰分类器已就绪，支持10种服饰类型识别")
        else:
            print("❌ 时尚服饰预测器未就绪，请先训练模型")
    except Exception as e:
        print(f"❌ 时尚服饰测试失败: {e}")


def init_database():
    """初始化数据库"""
    print("\n初始化数据库...")
    try:
        from src.database import init_database
        init_database()
    except Exception as e:
        print(f"❌ 数据库初始化失败: {e}")


def train_vgg16_model():
    """训练VGG16模型"""
    print("\n🎯 开始训练VGG16迁移学习模型...")
    try:
        from src.modules.flowers.vgg16_trainer import train_vgg16
        result = train_vgg16()
        if result:
            print(f"✅ VGG16训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ VGG16已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ VGG16训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_resnet50_model():
    """训练ResNet50模型"""
    print("\n🎯 开始训练ResNet50迁移学习模型...")
    try:
        from src.modules.flowers.resnet50_trainer import train_resnet50
        result = train_resnet50()
        if result:
            print(f"✅ ResNet50训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ ResNet50已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ ResNet50训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_mobilenetv2_model():
    """训练MobileNetV2模型"""
    print("\n🎯 开始训练MobileNetV2微调模型...")
    try:
        from src.modules.flowers.mobilenetv2_trainer import train_mobilenetv2
        result = train_mobilenetv2()
        if result:
            print(f"✅ MobileNetV2训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ MobileNetV2已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ MobileNetV2训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_pretrained_mlp():
    """训练Titanic预训练MLP模型"""
    print("\n🎯 开始训练Titanic预训练MLP模型...")
    try:
        # 先检查是否需要预处理
        from src.config import TITANIC_CONFIG
        processed_path = TITANIC_CONFIG['processed_data_path']

        if not os.path.exists(os.path.join(processed_path, 'X_train.csv')):
            print("⚠️ 检测到未进行数据预处理，先进行预处理...")
            preprocess_titanic_data()

        from src.modules.titanic.Pretrained_MLP_trainer import train_pretrained_mlp as train_mlp_model
        from src.modules.titanic.data_loader import load_titanic_data

        data = load_titanic_data()
        if data:
            X_train, X_val, X_test, y_train, y_val, y_test = data
            result = train_mlp_model(X_train, y_train, X_val, y_val, X_test, y_test)
            if result:
                print(f"✅ 预训练MLP模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("❌ 数据加载失败，请先进行数据预处理")

    except Exception as e:
        print(f"❌ 预训练MLP模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_autoencoder_pretrained():
    """训练Titanic自编码器预训练模型"""
    print("\n🎯 开始训练Titanic自编码器预训练模型...")
    try:
        # 先检查是否需要预处理
        from src.config import TITANIC_CONFIG
        processed_path = TITANIC_CONFIG['processed_data_path']

        if not os.path.exists(os.path.join(processed_path, 'X_train.csv')):
            print("⚠️ 检测到未进行数据预处理，先进行预处理...")
            preprocess_titanic_data()

        from src.modules.titanic.Autoencoder_Pretrained_trainer import \
            train_autoencoder_pretrained as train_autoencoder_model
        from src.modules.titanic.data_loader import load_titanic_data

        data = load_titanic_data()
        if data:
            X_train, X_val, X_test, y_train, y_val, y_test = data
            result = train_autoencoder_model(X_train, y_train, X_val, y_val, X_test, y_test)
            if result:
                print(f"✅ 自编码器预训练模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("❌ 数据加载失败，请先进行数据预处理")

    except Exception as e:
        print(f"❌ 自编码器预训练模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_transformer_pretrained():
    """训练Titanic Transformer预训练模型"""
    print("\n🎯 开始训练Titanic Transformer预训练模型...")
    try:
        # 先检查是否需要预处理
        from src.config import TITANIC_CONFIG
        processed_path = TITANIC_CONFIG['processed_data_path']

        if not os.path.exists(os.path.join(processed_path, 'X_train.csv')):
            print("⚠️ 检测到未进行数据预处理，先进行预处理...")
            preprocess_titanic_data()

        from src.modules.titanic.Transformer_Pretrained_trainer import \
            train_transformer_pretrained as train_transformer_model
        from src.modules.titanic.data_loader import load_titanic_data

        data = load_titanic_data()
        if data:
            X_train, X_val, X_test, y_train, y_val, y_test = data
            result = train_transformer_model(X_train, y_train, X_val, y_val, X_test, y_test)
            if result:
                print(f"✅ Transformer预训练模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("❌ 数据加载失败，请先进行数据预处理")

    except Exception as e:
        print(f"❌ Transformer预训练模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_efficientnet_fashion_model():
    """训练EfficientNetV2B0时尚模型"""
    print("\n🎯 开始训练EfficientNetV2B0时尚分类模型...")
    try:
        from src.modules.fashion.efficientnet_trainer import train_efficientnet
        result = train_efficientnet()
        if result:
            print(f"✅ EfficientNetV2B0时尚模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ EfficientNetV2B0时尚模型已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ EfficientNetV2B0时尚模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_densenet121_fashion_model():
    """训练DenseNet121时尚模型"""
    print("\n🎯 开始训练DenseNet121时尚分类模型...")
    try:
        from src.modules.fashion.densenet_trainer import train_densenet121
        result = train_densenet121()
        if result:
            print(f"✅ DenseNet121时尚模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ DenseNet121时尚模型已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ DenseNet121时尚模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_mobilenetv2_fashion_model():
    """训练MobileNetV2时尚模型"""
    print("\n🎯 开始训练MobileNetV2时尚分类模型...")
    try:
        from src.modules.fashion.mobilenetv2_trainer import train_mobilenetv2
        result = train_mobilenetv2()
        if result:
            print(f"✅ MobileNetV2时尚模型训练完成！测试准确率: {result['test_accuracy']:.4f}")
        else:
            print("ℹ️ MobileNetV2时尚模型已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ MobileNetV2时尚模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def preprocess_titanic_data():
    """预处理Titanic数据"""
    print("\n🔄 开始Titanic数据预处理...")
    try:
        from src.modules.titanic.preprocessor import TitanicPreprocessor
        preprocessor = TitanicPreprocessor()
        results = preprocessor.run_preprocessing()

        if results:
            X_train, X_val, X_test, y_train, y_val, y_test, X_original_test = results
            print("✅ Titanic数据预处理完成！")
            print(f"   训练集: {len(X_train)} 样本")
            print(f"   验证集: {len(X_val)} 样本")
            print(f"   测试集: {len(X_test)} 样本")
            print(f"   特征数: {X_train.shape[1]}")
            return True
        else:
            print("❌ 数据预处理失败")
            return False

    except Exception as e:
        print(f"❌ 数据预处理失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_nonlinear_predictor():
    """测试非线性系统预测器"""
    print("\n测试非线性系统回归预测功能...")
    try:
        from src.modules.nonlinear.predictor import NonlinearPredictor
        predictor = NonlinearPredictor()
        if predictor.load_model():
            print("✅ 非线性系统预测器工作正常")
            print("🔍 模型已加载，可以正常进行预测")
            
            # 测试一个示例预测
            import numpy as np
            test_input = np.random.uniform(-3, 3, predictor.n_inputs)
            output, _ = predictor.predict(test_input)
            print(f"📊 测试预测结果:")
            print(f"   输入: {test_input}")
            print(f"   预测输出: {output}")
        else:
            print("❌ 非线性系统预测器未就绪，请先训练模型")
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def train_transformer_nonlinear_model():
    """训练Transformer非线性系统回归模型"""
    print("\n🎯 开始训练Transformer非线性系统回归模型...")
    try:
        from src.modules.nonlinear.transformer_trainer import train_transformer
        result = train_transformer()
        if result:
            print(f"✅ Transformer非线性系统回归模型训练完成！")
            print(f"   📊 测试损失 (MSE): {result['test_loss']:.6f}")
            print(f"   📊 测试 MAE: {result['test_mae']:.6f}")
            print(f"   📊 测试 R²: {result['test_r2']:.4f}")
        else:
            print("ℹ️ Transformer非线性系统回归模型已训练完成，跳过训练")
    except Exception as e:
        print(f"❌ Transformer非线性系统回归模型训练失败: {e}")
        import traceback
        traceback.print_exc()


def train_autodrive_yolo_model():
    """训练自动驾驶YOLO模型（需确认后才会运行）"""
    print("\n🚗 自动驾驶YOLO训练")
    print("请确保已执行标签转换，且已安装 PyTorch + Ultralytics（GPU 环境更佳）。")
    print("示例安装命令：pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("然后执行: pip install -r requirements.txt")

    confirm = input("确认开始训练 YOLOv8? (y/N): ").strip().lower()
    if confirm != "y":
        print("ℹ️ 已取消YOLO训练。")
        return

    try:
        from src.modules.autodrive.yolo_trainer import train_yolov8

        summary = train_yolov8()
        print("✅ YOLO训练完成！")
        print(f"最佳模型: {summary['best_weight']}")
        metrics = summary.get("metrics", {})
        if metrics:
            print(f"mAP50: {metrics.get('mAP50')}, mAP50-95: {metrics.get('mAP50-95')}")
        print(f"完整日志目录: {summary['save_dir']}")
    except ImportError as e:
        print("❌ 未找到训练依赖，请先安装 PyTorch 与 Ultralytics。")
        print(f"错误信息: {e}")
    except Exception as e:
        print(f"❌ YOLO训练失败: {e}")
        import traceback
        traceback.print_exc()


def test_autodrive_predictor():
    """测试自动驾驶YOLO推理"""
    print("\n检测训练好的 YOLO 模型加载情况...")
    try:
        from src.config import AUTODRIVE_CONFIG
        from src.modules.autodrive.predictor import AutodrivePredictor

        predictor = AutodrivePredictor()
        if not predictor.load_model():
            print("❌ 未找到已训练的 YOLO 权重，请先完成训练。")
            return

        print(f"✅ 模型已加载：{predictor.model_path}")

        images_root = Path(AUTODRIVE_CONFIG["processed_image_path"])
        sample_dirs = [
            images_root / "val",
            images_root / "test",
            images_root / "train",
        ]

        sample_file = None
        for folder in sample_dirs:
            if folder.exists():
                for ext in ("*.png", "*.jpg", "*.jpeg"):
                    matches = list(folder.rglob(ext))
                    if matches:
                        sample_file = matches[0]
                        break
            if sample_file:
                break

        if not sample_file:
            print("ℹ️ 未找到示例图片，推理流程已通过加载测试。")
            return

        with sample_file.open("rb") as f:
            result = predictor.predict(f.read())

        detections = result.get("detections", [])
        print(f"📸 示例图片: {sample_file}")
        if detections:
            print("🔍 检测结果 (前5个):")
            for det in detections[:5]:
                print(
                    f" - {det['label']} | 置信度 {det['confidence']:.2f} | "
                    f"bbox {det['bbox']}"
                )
        else:
            print("⚠️ 未检测到目标，但模型加载正常，可在 UI 中进一步测试。")
    except Exception as e:
        print(f"❌ 自动驾驶推理测试失败: {e}")
        import traceback

        traceback.print_exc()

def exit_system():
    """退出系统"""
    print("\n谢谢使用深度学习综合应用系统！再见！👋")
    sys.exit(0)


if __name__ == "__main__":
    main()