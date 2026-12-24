
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from huggingface_hub import hf_hub_download

DEFAULT_MODEL_REPO = "constructelligence/construction-site-safety-hazards"
DEFAULT_MODEL_WEIGHTS = "buildvision-hazards-v0.3.pt"
DETECTED_LABELS = {
    "gloves": "Safety Gloves",
    "safety shoes": "Safety Shoes",
    "goggles": "Safety Goggles",
    "safety vest": "Safety Vest",
}

MISSING_LABELS = {
    "no-gloves": "Safety Gloves",
    "no-goggles": "Safety Goggles",
    "no-mask": "Safety Mask",
    "no-safety vest": "Safety Vest",
}

TARGET_PPE = [
    "Safety Gloves",
    "Safety Shoes",
    "Safety Goggles",
    "Safety Mask",
    "Ear Protection",
    "Safety Harness",
]


def load_additional_ppe_model(weights_path=None):
    if weights_path and Path(weights_path).exists():
        return YOLO(str(weights_path))

    downloaded = hf_hub_download(
        repo_id=DEFAULT_MODEL_REPO,
        filename=DEFAULT_MODEL_WEIGHTS
    )
    return YOLO(downloaded)


def analyze_additional_ppe(
    image_input,
    model=None,
    conf_threshold=0.15,
    imgsz=640
):
    active_model = model if model is not None else load_additional_ppe_model()

    if isinstance(image_input, Image.Image):
        image = image_input.convert("RGB")
        source_name = "pil_image"
    else:
        path = Path(image_input)
        image = Image.open(path).convert("RGB")
        source_name = path.name

    results = active_model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf_threshold,
        verbose=False
    )

    detected = set()
    missing = set()
    detections = []

    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            raw_label = str(result.names[class_id]).lower().strip()
            confidence = round(float(box.conf[0]), 3)
            bbox = [round(float(x), 1) for x in box.xyxy[0].tolist()]

            detections.append({
                "label": raw_label,
                "confidence": confidence,
                "bbox": bbox
            })

            if raw_label in DETECTED_LABELS:
                detected.add(DETECTED_LABELS[raw_label])
            elif raw_label in MISSING_LABELS:
                missing.add(MISSING_LABELS[raw_label])

    uncertain = [
        item for item in TARGET_PPE
        if item not in detected and item not in missing
    ]

    annotated = results[0].plot()[:, :, ::-1]
    annotated_image = Image.fromarray(annotated)

    return {
        "image": source_name,
        "detected": sorted(detected),
        "missing": sorted(missing),
        "uncertain": uncertain,
        "detections": detections,
        "annotated_image": annotated_image
    }


def detect_additional_ppe(
    image_input,
    model=None,
    conf_threshold=0.15,
    imgsz=640
):
    return analyze_additional_ppe(
        image_input=image_input,
        model=model,
        conf_threshold=conf_threshold,
        imgsz=imgsz
    )
