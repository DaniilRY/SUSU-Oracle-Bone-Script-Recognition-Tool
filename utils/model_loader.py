import torch
import torch.nn as nn
import torchvision.models as models

_loaded_models = {}

# функции загрузки моделей для различных архитектур, таких как ResNet50, DenseNet121, EfficientNet-B0, EfficientNet-B4 и MobileNet-V2
# принимают путь к файлу с весами и количество классов, для которых была обучена модель
# возвращают модель, заменяют последний слой на новый, который соответствует количеству классов, и загружают веса из файла

# функция загрузки модели ResNet50
def load_resnet50(path, num_classes):
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели ResNet101
def load_resnet101(path, num_classes):
    model = models.resnet101()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели DenseNet121
def load_densenet121(path, num_classes):
    model = models.densenet121()
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели EfficientNet-B0
def load_efficientnet_b0(path, num_classes):
    model = models.efficientnet_b0()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели EfficientNet-B4
def load_efficientnet_b4(path, num_classes):
    model = models.efficientnet_b4()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели EfficientNet-B6
def load_efficientnet_b6(path, num_classes):
    model = models.efficientnet_b6()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели MobileNet-V2
def load_mobilenet_v2(path, num_classes):
    model = models.mobilenet_v2()
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

# функция загрузки модели по ключу модели, конфигурации и количеству классов
# загружает модель с помощью соответствующего загрузчика и сохраняет ее в словаре _loaded_models
# возвращает загруженную модель
def get_model(model_name, config, num_classes):
    if model_name in _loaded_models:
        return _loaded_models[model_name]

    loader_name = config["loader"]
    path = config["path"]

    loader = globals()[loader_name]
    model = loader(path, num_classes)

    _loaded_models[model_name] = model
    return model