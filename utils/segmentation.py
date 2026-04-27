import os
import cv2
import numpy as np

# cохранение координат иероглифов в текстовый файл
def save_info_txt(rects, filename="characters-info.txt"):
    with open(filename, "w", encoding="utf-8") as f:
        for i, (x, y, w, h) in enumerate(rects):
            num = i + 1
            line = f"{num} {x} {y} {w} {h}\n" # формат: номер иероглифа, x, y, ширина, высота
            f.write(line)

# сохранение координат иероглифов в CSV файл (резервная функция)
def save_info_csv(rects, filename="characters-info.csv"):
    with open(filename, "w", encoding="utf-8") as f:
        f.write("num,x,y,w,h\n")  # заголовок
        for i, (x, y, w, h) in enumerate(rects):
            num = i + 1
            f.write(f"{num},{x},{y},{w},{h}\n")

# функция нарезки (сегментации) иероглифов из изображения на основе координат, сохраненных файле characters-info
def crop_from_file(img, filename="characters-info.txt", crop_dir="crops"):
    crops = []
    os.makedirs(f"{crop_dir}", exist_ok=True)

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            num, x, y, w, h = map(int, line.strip().split())
            crop = img[y:y+h, x:x+w]
            crops.append(crop)
            cv2.imwrite(f'{crop_dir}/character_{num}.png', crop)

    return crops # возвращает список нарезанных иероглифов в виде изображений (numpy массивов)

# функция предпросмотра сегментации, которая выполняет предобработку изображения для дальнейшей сегментации
def do_presegmentation(filepath, file_name):
    # загрузка изображения
    img = cv2.imread(f"{filepath}/{file_name}")
    h, w = img.shape[:2]

    # приведение изображения к фиксированной высоте с сохранением пропорций
    new_height = 712
    scale = new_height / h
    new_width = int(w * scale)
    img = cv2.resize(img, (new_width, new_height))

    cv2.imwrite(f"{filepath}/{file_name}", img)

    # бинаризация изображения для выделения иероглифов
    # бинаризация - преобразование изображения в черно-белое, где иероглифы будут белыми, а фон - черным
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # морфологическая обработка (объединение частей иероглифа)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        sizes = [cv2.boundingRect(c)[2:] for c in contours]
        avg_width = int(np.mean([w for w, h in sizes]))
        avg_height = int(np.mean([h for w, h in sizes]))
        ksize = (max(3, avg_width // 5), max(3, avg_height // 5))
    else:
        ksize = (5, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
    thresh_dilated = cv2.dilate(thresh, kernel, iterations=1)

    # контуры и фильтрация по площади
    contours, _ = cv2.findContours(thresh_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rects = [cv2.boundingRect(cnt) for cnt in contours]
    h_img, w_img = img.shape[:2]
    min_area = (h_img * w_img) * 0.0005
    max_area = (h_img * w_img) * 0.1
    rects_filtered = [r for r in rects if min_area <= r[2]*r[3] <= max_area]

    # объединение близких прямоугольников
    # необходимо для случаев, когда иероглиф состоит из нескольких частей, которые были выделены как отдельные объекты
    centers = [(x + w//2, y + h//2) for x, y, w, h in rects_filtered]

    def merge_rects_by_centers(rects, centers):
        import math
        if not rects:
            return [], []
        rects = [list(r) for r in rects]
        merged_rects = []
        merged_centers = []
        used = [False] * len(rects)
        max_len = max(max(r[2], r[3]) for r in rects)
        threshold = round(max_len/2.5)
        for i in range(len(rects)):
            if used[i]: continue
            group_rects = [rects[i]]
            group_centers = [centers[i]]
            used[i] = True
            merged_any = True
            while merged_any:
                merged_any = False
                for j in range(len(rects)):
                    if used[j]: continue
                    dist = math.dist(group_centers[-1], centers[j])
                    if dist <= threshold:
                        group_rects.append(rects[j])
                        group_centers.append(centers[j])
                        used[j] = True
                        merged_any = True
            xs = [r[0] for r in group_rects]
            ys = [r[1] for r in group_rects]
            x2s = [r[0]+r[2] for r in group_rects]
            y2s = [r[1]+r[3] for r in group_rects]
            merged_rects.append([min(xs), min(ys), max(x2s)-min(xs), max(y2s)-min(ys)])
            merged_centers.append((min(xs)+(max(x2s)-min(xs))/2, min(ys)+(max(y2s)-min(ys))/2))
        return merged_rects, merged_centers

    merged_rects, _ = merge_rects_by_centers(rects_filtered, centers)
    merged_rects = sorted(merged_rects, key=lambda r: (r[1] // 50, r[0]))

    # сохраняем результат сегментации для предпросмотра
    img_preview = img.copy()
    for i, (x, y, w, h) in enumerate(merged_rects):
        cv2.rectangle(img_preview, (x, y), (x+w, y+h), (0, 255, 0), 2)

    preview_name = f"segmentation_preview_{file_name}"
    preview_path = os.path.join(filepath, preview_name)
    cv2.imwrite(preview_path, img_preview)

    # сохраняем информацию о координатах в characters-info
    info_txt_path = os.path.join(filepath, "characters-info.txt")
    with open(info_txt_path, "w", encoding="utf-8") as f:
        for i, (x, y, w, h) in enumerate(merged_rects):
            f.write(f"{i+1} {x} {y} {w} {h}\n")

    return preview_name # возвращает имя файла предпросмотра сегментации, который будет загружаться в браузере