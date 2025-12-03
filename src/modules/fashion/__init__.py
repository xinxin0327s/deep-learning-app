"""时尚服饰分类场景模块入口"""

from .fashion_ui import show_fashion_interface
from .predictor import fashion_predictor, FashionPredictor
from .data_loader import load_fashion_data, get_fashion_class_names
from .efficientnet_trainer import train_efficientnet, EfficientNetV2Trainer
from .mobilenetv2_trainer import train_mobilenetv2, MobileNetV2Trainer
from .densenet_trainer import train_densenet121, DenseNet121Trainer

__all__ = [
    'show_fashion_interface',
    'fashion_predictor',
    'FashionPredictor',
    'load_fashion_data',
    'get_fashion_class_names',
    'train_efficientnet',
    'EfficientNetV2Trainer',
    'train_mobilenetv2',
    'MobileNetV2Trainer',
    'train_densenet121',
    'DenseNet121Trainer',
]

