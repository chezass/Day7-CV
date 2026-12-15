"""
День 7 · Computer Vision, часть 1
Классификация (ResNet-18 transfer learning), детекция + IoU, сегментация, OCR.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

SEED = 42
torch.manual_seed(SEED)


def get_transforms(size: int = 224):
    train_tf = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def load_datasets():
    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(DATA / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATA / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(DATA / "test", transform=eval_tf)
    assert train_ds.class_to_idx == val_ds.class_to_idx == test_ds.class_to_idx
    return train_ds, val_ds, test_ds


def train_classifier(epochs: int = 3, batch_size: int = 16):
    train_ds, val_ds, test_ds = load_datasets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Classes: {train_ds.classes}")
    print(f"Train/Val/Test: {len(train_ds)} / {len(val_ds)} / {len(test_ds)}")

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Baseline majority
    from collections import Counter

    labels = [y for _, y in train_ds]
    majority = Counter(labels).most_common(1)[0][0]
    print(f"Baseline majority class index: {majority} ({train_ds.classes[majority]})")

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(train_ds.classes))
    model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        total_loss, seen = 0.0, 0
        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
        print(f"epoch {epoch + 1} train_loss {total_loss / seen:.4f}")

    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_dl:
            logits = model(images.to(device))
            y_pred.extend(logits.argmax(1).cpu().tolist())
            y_true.extend(labels.tolist())

    print("\n=== Test report ===")
    report = classification_report(
        y_true, y_pred, target_names=test_ds.classes, zero_division=0
    )
    print(report)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=test_ds.classes, xticks_rotation=45, cmap="Blues", ax=ax
    )
    plt.tight_layout()
    cm_path = REPORTS / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=160)
    plt.close()
    print(f"Confusion matrix: {cm_path}")

    ckpt = {
        "state_dict": model.state_dict(),
        "classes": train_ds.classes,
        "class_to_idx": train_ds.class_to_idx,
    }
    torch.save(ckpt, ROOT / "classifier.pt")
    print("Model saved: classifier.pt")
    return report


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def demo_detection_and_iou():
    print("\n=== Detection / IoU demo ===")
    # Example from the instruction
    truth = [40, 35, 180, 160]
    prediction = [50, 30, 190, 155]
    print(f"IoU example: {round(iou_xyxy(truth, prediction), 3)}")

    # Try ultralytics if available
    try:
        from ultralytics import YOLO

        weights = ROOT / "weights" / "best.pt"
        if weights.exists():
            detector = YOLO(str(weights))
            results = detector.predict(
                source=str(DATA / "detection_examples"),
                conf=0.25,
                save=True,
                project=str(ROOT / "runs"),
                name="day7",
                exist_ok=True,
            )
            for result in results:
                print(result.path, result.names)
                if result.boxes is not None:
                    for box in result.boxes:
                        print(
                            "class",
                            int(box.cls[0]),
                            "confidence",
                            float(box.conf[0]),
                            "xyxy",
                            box.xyxy[0].tolist(),
                        )
        else:
            print("weights/best.pt не найден — пропуск inference YOLO.")
            print("Положите веса преподавателя в weights/best.pt и перезапустите.")
    except ImportError:
        print("ultralytics не установлен. Для детекции: pip install ultralytics")


def demo_segmentation():
    print("\n=== Segmentation overlay ===")
    from PIL import Image
    import numpy as np

    image = np.asarray(Image.open(DATA / "segmentation" / "image.png").convert("RGB"))
    mask = np.asarray(Image.open(DATA / "segmentation" / "mask.png"))
    print(f"image: {image.shape} mask: {mask.shape} labels: {np.unique(mask)}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Изображение")
    plt.subplot(1, 2, 2)
    plt.imshow(image)
    plt.imshow(mask, alpha=0.45, cmap="jet")
    plt.title("Наложение эталонной маски")
    plt.tight_layout()
    out = REPORTS / "segmentation_overlay.png"
    plt.savefig(out, dpi=160)
    plt.close()
    print(f"Overlay saved: {out}")


def demo_ocr():
    print("\n=== OCR ===")
    try:
        import cv2
        import pytesseract
    except ImportError:
        print("Для OCR нужны: pip install pytesseract opencv-python и установленный Tesseract.")
        return

    image = cv2.imread(str(DATA / "ocr" / "sample.png"))
    if image is None:
        raise FileNotFoundError("Не найден data/ocr/sample.png")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    try:
        text = pytesseract.image_to_string(gray, lang="rus+eng")
    except pytesseract.TesseractError:
        text = pytesseract.image_to_string(gray)
    print("OCR result:")
    print(text.strip())
    expected = "Привет, Computer Vision!"
    print(f"Expected: {expected}")


def write_notes():
    notes = ROOT / "notes.md"
    notes.write_text(
        """# День 7 · Computer Vision — заметки

## Источники
- Учебный синтетический набор (сгенерирован в проекте) для демонстрации пайплайна.
- Для реальной работы замените `data/train|val|test` на свой ImageFolder и положите веса детекции в `weights/best.pt`.

## Классификация
- ResNet-18 (ImageNet weights), backbone заморожен, дообучен только fc.
- 3 эпохи — стартовый прототип.
- Метрики и confusion matrix в `reports/`.

## Детекция
- Пример IoU в коде.
- Для YOLO: `pip install ultralytics` + локальные веса.

## Сегментация
- Наложение эталонной маски (`reports/segmentation_overlay.png`).
- Не путать эталон и предсказание.

## OCR
- Пример на учебной картинке. Требует Tesseract + языковые данные.

## Ограничения
- Синтетические данные, маленький объём.
- Нет полной mAP / Dice.
- Не использовать частные/биометрические изображения.
""",
        encoding="utf-8",
    )
    print(f"Notes: {notes}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    if not args.skip_train:
        train_classifier(epochs=args.epochs)
    demo_detection_and_iou()
    demo_segmentation()
    demo_ocr()
    write_notes()
    print("\nГотово.")


if __name__ == "__main__":
    main()
