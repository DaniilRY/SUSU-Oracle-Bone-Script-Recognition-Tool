from ast import mod

from numpy import character
import torch
from flask import Flask, render_template, request, send_from_directory
import cv2
import os
from datetime import datetime
from PIL import Image

# пользовательские модули
from utils.model_loader import get_model
from utils.tools import recognize_image, get_image_size
from utils.segmentation import crop_from_file, do_presegmentation

# инициализация Flask приложения
app = Flask(__name__)

# функция загрузки классов из файла classes.txt
def load_labels():
    with open("dataset/classes.txt", encoding="utf-8") as f:
        return [line.strip() for line in f]

# глобальные переменные для хранения классов, количества классов, папок для загрузки и результатов
LABELS = load_labels()
CLASSES = len(LABELS)
UPLOADS = 'uploads'
SEGMENTATION_RESULTS = 'results/segmentation'
RESULTS = []

model_name = "resnet50"  # модель по умолчанию
segmentation = True  # сегментация по умолчанию включена
file = None  # переменная для хранения загруженного файла
date = None  # переменная для хранения даты и времени загрузки файла
folder_name = None  # переменная для хранения имени папки, в которую будет сохранен загруженный файл и результаты сегментации

# словарь с конфигурацией моделей, включая путь к весам, функцию загрузки и размер входного изображения
MODELS = {
    "resnet50": {
        "path": "models/resnet50.pth",
        "loader": "load_resnet50",
        "size": 224
    },
    "resnet101": {
        "path": "models/resnet101.pth",
        "loader": "load_resnet101",
        "size": 224
    },
    "densenet121": {
        "path": "models/densenet121.pth",
        "loader": "load_densenet121",
        "size": 224
    },
    "efficientnet_b0": {
        "path": "models/efficientnet_b0.pth",
        "loader": "load_efficientnet_b0",
        "size": 224
    },
    "efficientnet_b4": {
        "path": "models/efficientnet_b4.pth",
        "loader": "load_efficientnet_b4",
        "size": 224
    },
    "efficientnet_b6": {
        "path": "models/efficientnet_b6.pth",
        "loader": "load_efficientnet_b6",
        "size": 224
    },
    "mobilenet_v2": {
        "path": "models/mobilenet_v2.pth",
        "loader": "load_mobilenet_v2",
        "size": 224
    }
}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# маршрут для главной страницы, который обрабатывает как GET, так и POST запросы
@app.route('/', methods=["GET", "POST"])
def index():
    global RESULTS
    global model_name, segmentation, file

    if request.method == 'POST':
        model_name = request.form.get('model')
        segmentation = request.form.get('segmentation') == 'on'
        file = request.files.get('image')

        if file and allowed_file(file.filename):
            global date, folder_name
            date=datetime.now().strftime("%d.%m.%Y %H:%M")
            folder_name = f"{datetime.now().strftime('%Y%m%d%H%M%S')}"
            os.makedirs(os.path.join(UPLOADS, folder_name), exist_ok=True)

            filepath = os.path.join(f"{UPLOADS}/{folder_name}/", file.filename)
            file.save(filepath)
            
            # загрузка конфигурации модели из словаря MODELS по выбранному имени модели
            config = MODELS[model_name]

            # отключение сегментации для изображений с маленьким размером
            file_w, file_h = get_image_size(Image.open(filepath))
            if file_w < 150 or file_h < 150:
                segmentation = False

            # если сегментация включена, выполняем предварительную сегментацию и отображаем ее на странице segmentation_preview.html,
            # иначе загружаем модель и выполняем распознавание изображения, отображая результат на странице result.html
            if segmentation:
                # выполнение предварительной сегментации с помощью функции do_presegmentation
                raw_file = do_presegmentation(f"{UPLOADS}/{folder_name}", file.filename)
                return render_template('segmentation_preview.html', image_path=f"{folder_name}/{raw_file}", folder=folder_name, filename=file.filename)
            
            if model_name in MODELS:
                # загрузка модели с помощью функции get_model
                model = get_model(model_name, config, num_classes=CLASSES)
                # определение устройства для выполнения модели (GPU, если доступно, иначе CPU)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                
                result = recognize_image(
                    model=model,
                    config=config,
                    image_path=filepath,
                    labels=LABELS,
                    device=device
                )

                RESULTS.append(result)

                return render_template('result.html', results=RESULTS, date=date, model_name=model_name, file_name=file.filename, segmentation=False)

        # логирование информации о загруженной модели, сегментации и файле для отладки
        print(f'Model: {model_name}, Segmentation: {segmentation}, File: {file.filename if file and allowed_file(file.filename) else "No file uploaded"}')
    
    else:
        RESULTS = [] # очистка результатов при загрузке страницы, чтобы не сохранять результаты между сессиями

    return render_template('index.html')

# маршрут для доступа к загруженным файлам, который принимает имя файла в URL и возвращает его из папки uploads
@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOADS, filename)

# маршрут для предварительного просмотра сегментации, который обрабатывает как GET, так и POST запросы
@app.route('/segmentation_preview', methods=['GET', 'POST'])
def segmentation_preview():
    folder = request.form.get('folder') or request.args.get('folder')
    filename = request.form.get('filename') or request.args.get('filename')

    img_path = os.path.join(UPLOADS, folder, filename)
    info_txt = os.path.join(UPLOADS, folder, "characters-info.txt")

    if not os.path.exists(img_path):
        return f"Файл изображения не найден: {img_path}"
    if not os.path.exists(info_txt):
        return f"Файл координат не найден: {info_txt}"

    # чтение изображения
    img = cv2.imread(img_path)
    if img is None:
        return f"Не удалось прочитать изображение: {img_path}"

    if request.method == 'POST':        
        # нажата кнопка "Далее"
        config = MODELS[model_name]
        model = get_model(model_name, config, num_classes=CLASSES)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # нарезка иероглифов
        img = cv2.imread(img_path)
        crop_path = f"{UPLOADS}/{folder}"
        crops = crop_from_file(img, filename=info_txt, crop_dir=crop_path)

        characters_coords = []
        file_path = f"{UPLOADS}/{folder}"
        if os.path.exists(f"{file_path}/characters-info.txt"):
            with open(f"{UPLOADS}/{folder}/characters-info.txt", 'r', encoding='utf-8') as f:
                for line in f:
                    idx, x, y, w, h = map(int, line.split())
                    characters_coords.append({'idx': idx, 'x': x, 'y': y, 'w': w, 'h': h})

        # распознавание каждого иероглифа
        global RESULTS
        for i, crop in enumerate(crops):
            crop_file = os.path.join(crop_path, f'character_{i+1}.png')
            result = recognize_image(
                model=model,
                config=config,
                image_path=crop_file,
                labels=LABELS,
                device=device
            )
            RESULTS.append(result)
        
        # если таблица координат пустая, то распознаем изображение целиком
        if len(characters_coords) == 0:
                crop_file = img_path
                result = recognize_image(
                    model=model,
                    config=config,
                    image_path=crop_file,
                    labels=LABELS,
                    device=device
                )
                RESULTS.append(result)

        return render_template('result.html', results=RESULTS, date=date, model_name=model_name, file_name=filename, segmentation=True, file_path = file_path, characters_coords=characters_coords)

    return render_template('segmentation_preview.html', image_path=os.path.join(folder, filename), folder=folder, filename=filename)

if __name__ == '__main__':
    app.run(debug=True)
