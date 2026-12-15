# День 7 · Computer Vision, часть 1. Выполнено: Липская Е.Ю., Абдуллаев Р.И.

Классификация (transfer learning), детекция + IoU, сегментация, OCR.

## Структура

```
day7-cv/
├── data/
│   ├── train/val/test/          # ImageFolder (class_a, class_b)
│   ├── detection_examples/
│   ├── segmentation/
│   └── ocr/
├── src/train_classifier.py      # полный пайплайн
├── weights/                     # сюда положить best.pt для YOLO
├── reports/
│   ├── confusion_matrix.png
│   └── segmentation_overlay.png
├── classifier.pt
├── notes.md
├── requirements.txt
└── README.md
```

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> PyTorch: при необходимости подберите команду с официального сайта под свою CUDA.  
> Для OCR на Windows установите Tesseract и укажите путь при необходимости.

## Запуск

```powershell
python src\train_classifier.py
```

Опции:
- `--epochs 5` — больше эпох
- `--skip-train` — только детекция/сегментация/OCR

## Что делает скрипт

1. **Классификация** — ResNet-18 (замороженный backbone + новый fc), train 3 эпохи, classification_report + confusion matrix.
2. **Детекция** — пример IoU; если есть `weights/best.pt` и ultralytics — inference YOLO.
3. **Сегментация** — наложение эталонной маски.
4. **OCR** — распознавание учебной картинки (если Tesseract доступен).
5. **notes.md** — ограничения и источники.

## Данные

В проекте уже лежат **синтетические изображения** (круги vs квадраты, простые сцены).  
Для настоящей работы замените папки `data/train|val|test` своим набором в формате ImageFolder и положите веса детекции в `weights/best.pt`.