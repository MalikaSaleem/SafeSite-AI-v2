
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont

MODEL_REPO = "killuminati1/construction-ppe-yolov8"
MODEL_FILE = "best.pt"


def load_glove_model():
    weights = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE
    )
    return YOLO(weights)


def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2-x1) * max(0, y2-y1)

    area1 = max(0, box1[2]-box1[0]) * max(0, box1[3]-box1[1])
    area2 = max(0, box2[2]-box2[0]) * max(0, box2[3]-box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def detect_gloves(image, model, conf_threshold=0.30):

    results = model.predict(
        source=image,
        imgsz=1280,
        conf=conf_threshold,
        verbose=False
    )

    gloves = []
    no_gloves = []

    for result in results:
        for box in result.boxes:
            label = result.names[int(box.cls[0])]
            confidence = round(float(box.conf[0]), 3)
            coordinates = box.xyxy[0].tolist()

            if label == "Glove":
                gloves.append((coordinates, confidence))

            elif label == "No-Glove":
                no_gloves.append((coordinates, confidence))

    # Remove No-Glove boxes overlapping positive Glove boxes
    filtered = []

    for no_box, confidence in no_gloves:
        overlap = any(
            box_iou(no_box, glove_box) >= 0.30
            for glove_box, _ in gloves
        )

        if not overlap:
            filtered.append((no_box, confidence))

    # Remove duplicate No-Glove boxes
    filtered.sort(key=lambda item: item[1], reverse=True)

    unique_no_gloves = []

    for candidate in filtered:
        if not any(
            box_iou(candidate[0], kept[0]) >= 0.40
            for kept in unique_no_gloves
        ):
            unique_no_gloves.append(candidate)

    # Determine status
    glove_count = len(gloves)
    no_glove_count = len(unique_no_gloves)

    if glove_count > 0 and no_glove_count > 0:
        status = "Partially Missing"
    elif glove_count > 0:
        status = "Detected"
    elif no_glove_count > 0:
        status = "Potentially Missing"
    else:
        status = "Uncertain"

    # Draw only filtered glove detections
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except:
        font = ImageFont.load_default()

    for coordinates, confidence in gloves:
        x1, y1, x2, y2 = map(int, coordinates)
        label = f"Glove {confidence:.2f}"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="lime",
            width=3
        )
        draw.text((x1, max(0, y1-22)), label, fill="lime", font=font)

    for coordinates, confidence in unique_no_gloves:
        x1, y1, x2, y2 = map(int, coordinates)
        label = f"No-Glove {confidence:.2f}"

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="red",
            width=3
        )
        draw.text((x1, max(0, y1-22)), label, fill="red", font=font)

    return {
        "status": status,
        "glove_count": glove_count,
        "no_glove_count": no_glove_count,
        "glove_confidences": [c for _, c in gloves],
        "no_glove_confidences": [c for _, c in unique_no_gloves],
        "annotated_image": annotated
    }


print("Filtered glove visualization updated!")
