import torch
from torchvision import transforms
from PIL import Image, ImageEnhance, ImageFilter

# легкое улучшение изображения для повышения качества распознавания
class LightEnhance:
    def __call__(self, img):

        # увеличение контраста для выделения иероглифов
        img = ImageEnhance.Contrast(img).enhance(1.1)

        # повышение резкости для улучшения четкости линий иероглифов
        img = ImageEnhance.Sharpness(img).enhance(1.05)

        # подавление шума для уменьшения помех при распознавании с фона
        img = img.filter(ImageFilter.MedianFilter(size=3))

        return img

def get_image_size(img):
    w, h = img.size
    return w, h

# класс для форматирования изображения в квадрат
class PadToSquare:
    def __call__(self, img):
        w, h = img.size
        if w == h:
            return img
        if w > h:
            pad = w - h
            return transforms.functional.pad(img, (0, pad//2, 0, pad - pad//2), fill=255)
        else:
            pad = h - w
            return transforms.functional.pad(img, (pad//2, 0, pad - pad//2, 0), fill=255)

# подготовка изображений к распознаванию
# принимает размер, к которому нужно привести изображение
# возвращает трансформацию, которая включает в себя легкое улучшение, форматирование в квадрат, изменение размера, центрирование, преобразование в оттенки серого, преобразование в тензор и нормализацию
def get_transform(size):
    return transforms.Compose([
        LightEnhance(),
        PadToSquare(),
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

# извлечение кода и символа из строки формата "code_character"
# принимает строку, разделяет ее на код и символ и возвращает их в виде кортежа
def getCodeCharacter(code: str) -> str:
    code, character = code.split("_")
    return code, character

# инициализация распознавания иероглифа на изображении
# принимает на вход модель, путь к изображению, конфигурацию модели, список меток классов, устройство для вычислений и количество топ-классов для вывода
# возвращает список словарей с результатами распознавания, включая путь к изображению, код, символ и вероятность для каждого из топ-классов
def recognize_image(model, image_path, config, labels, device, topk=3):
    image = Image.open(image_path).convert("RGB")

    transform = get_transform(config["size"])
    image = transform(image)

    image = image.unsqueeze(0).to(device)

    model.to(device)
    model.eval()

    with torch.inference_mode():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)[0]

    # топ-K
    top_probs, top_idxs = torch.topk(probs, topk)

    results = []
    for prob, idx in zip(top_probs, top_idxs):
        class_name = labels[idx.item()]
        code, character = getCodeCharacter(class_name)
        results.append({
            "image_path": image_path,
            "code": code,
            "character": character,
            "probability": float(prob.item())
        })

    return results