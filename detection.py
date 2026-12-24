
from huggingface_hub import hf_hub_download
from PIL import Image
from ultralytics import YOLO


REPO_ID = "lowlevelmalik/ppe-yolo11n"
WEIGHTS_FILENAME = "best.pt"

CORE_LABELS = {
    "Person", "helmet", "vest", "no_helmet", "no_vest"
}


def load_detection_model(
    repo_id=REPO_ID,
    filename=WEIGHTS_FILENAME
):
    weights_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename
    )
    return YOLO(weights_path)


def detect_ppe_core(
    image: Image.Image,
    model: YOLO,
    conf_threshold=0.35
):
    rgb_image = image.convert("RGB")

    results = model.predict(
        source=rgb_image,
        conf=conf_threshold,
        verbose=False
    )

    result = results[0]

    counts = {
        "Person": 0,
        "helmet": 0,
        "vest": 0,
        "no_helmet": 0,
        "no_vest": 0
    }

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        label = model.names[class_id]
        confidence = round(float(box.conf[0]), 2)

        if label in CORE_LABELS:
            counts[label] += 1

            coords = [
                round(float(x), 1)
                for x in box.xyxy[0].tolist()
            ]

            detections.append({
                "label": label,
                "confidence": confidence,
                "bbox": coords
            })

    annotated_rgb = result.plot()[..., ::-1]
    annotated_image = Image.fromarray(annotated_rgb)

    helmet_result = match_worker_helmets(detections)

    return {
        "annotated_image": annotated_image,
        "counts": counts,
        "detections": detections,
        "helmet_status": helmet_result["helmet_status"],
        "matched_helmets": helmet_result["matched_helmets"],
    }


def match_worker_helmets(detections):

    persons = [
        d for d in detections
        if d["label"] == "Person"
    ]

    helmets = [
        d for d in detections
        if d["label"] == "helmet"
    ]

    no_helmets = [
        d for d in detections
        if d["label"] == "no_helmet"
    ]

    matched = {}
    status = {}

    used_helmets = set()
    used_no_helmets = set()

    # Initially every worker is Uncertain
    for i in range(len(persons)):
        status[f"Person {i+1}"] = "Uncertain"

    # Match positive helmet detections
    for i, person in enumerate(persons):

        px1, py1, px2, py2 = person["bbox"]
        head_bottom = py1 + (py2 - py1) * 0.35

        candidates = []

        for h_index, helmet in enumerate(helmets):

            if h_index in used_helmets:
                continue

            hx1, hy1, hx2, hy2 = helmet["bbox"]

            cx = (hx1 + hx2) / 2
            cy = (hy1 + hy2) / 2

            if px1 <= cx <= px2 and py1 <= cy <= head_bottom:

                area = (hx2 - hx1) * (hy2 - hy1)

                candidates.append((area, h_index, helmet))

        if candidates:

            best = max(candidates, key=lambda x: x[0])

            _, h_index, helmet = best

            matched[f"Person {i+1}"] = helmet
            status[f"Person {i+1}"] = "Detected"

            used_helmets.add(h_index)

    # Match negative helmet detections
    for n_index, item in enumerate(no_helmets):

        nx = (item["bbox"][0] + item["bbox"][2]) / 2
        ny = (item["bbox"][1] + item["bbox"][3]) / 2

        candidates = []

        for i, person in enumerate(persons):

            if status[f"Person {i+1}"] == "Detected":
                continue

            px1, py1, px2, py2 = person["bbox"]
            head_bottom = py1 + (py2 - py1) * 0.35

            if px1 <= nx <= px2 and py1 <= ny <= head_bottom:

                person_area = max(
                    1, (px2 - px1) * (py2 - py1)
                )

                candidates.append((person_area, i))

        if candidates:

            _, best_person = min(candidates)

            status[f"Person {best_person+1}"] = "Missing"
            used_no_helmets.add(n_index)

    return {
        "matched_helmets": matched,
        "helmet_status": status
    }
