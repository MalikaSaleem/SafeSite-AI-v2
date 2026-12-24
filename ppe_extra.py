"""Face shield and footwear check using YOLO-World (text-prompt detection)."""
from PIL import ImageDraw
from ultralytics import YOLOWorld

CLASSES = ["face shield", "boots", "shoes", "safety helmet", "glove"]
SHIELD_CONF = 0.25


def load_extra_model():
    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(CLASSES)
    return model


def _is_helmet(shield, helmets):
    """True if a 'face shield' box is really a helmet: it overlaps a helmet
    and does not reach well below it, down over the face."""
    sx1, sy1, sx2, sy2 = shield
    for hx1, hy1, hx2, hy2 in helmets:
        overlaps = sx1 < hx2 and sx2 > hx1 and sy1 < hy2 and sy2 > hy1
        if overlaps and sy2 < hy2 + 0.5 * (hy2 - hy1):
            return True
    return False


def _is_hand(shoe, gloves):
    """True if the centre of a 'shoe' box lies inside a glove box."""
    cx, cy = (shoe[0] + shoe[2]) / 2, (shoe[1] + shoe[3]) / 2
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in gloves)


def _summary(flags):
    if not flags:
        return "Uncertain", "no worker found"
    if all(f is None for f in flags):
        return "Uncertain", "feet not visible"
    found = sum(1 for f in flags if f)
    detail = f"seen on {found} of {len(flags)} workers"
    return ("Detected" if found == len(flags) else "Uncertain"), detail


def detect_extra(image, model, person_boxes, conf=0.10):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    width, height = image.size
    shields, shoes = [], []

    for x1, y1, x2, y2 in person_boxes:
        pad = int(0.05 * (x2 - x1))
        left, top = max(0, int(x1) - pad), max(0, int(y1) - pad)
        crop = image.crop((left, top,
                           min(width, int(x2) + pad),
                           min(height, int(y2) + pad)))
        result = model.predict(crop, conf=conf, imgsz=960, verbose=False)[0]
        has_shield = has_shoes = False
        helmets = [
            b.xyxy[0].tolist() for b in result.boxes
            if result.names[int(b.cls[0])] == "safety helmet"
        ]

        gloves = [
            b.xyxy[0].tolist() for b in result.boxes
            if result.names[int(b.cls[0])] == "glove"
        ]

        for box in result.boxes:
            name = result.names[int(box.cls[0])]
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            centre = (by1 + by2) / 2 / crop.height
            if (name == "face shield" and centre < 0.40
                    and float(box.conf[0]) >= SHIELD_CONF
                    and not _is_helmet((bx1, by1, bx2, by2), helmets)):
                has_shield = True
            elif (name in ("boots", "shoes") and centre > 0.70
                    and not _is_hand((bx1, by1, bx2, by2), gloves)):
                has_shoes = True
            else:
                continue
            draw.rectangle([bx1 + left, by1 + top, bx2 + left, by2 + top],
                           outline="yellow", width=3)
            draw.text((bx1 + left, by1 + top), name, fill="yellow")

        shields.append(has_shield)
        # A person box touching the bottom edge means the feet may be cut off
        cut_off = y2 >= height - 3
        shoes.append(None if cut_off and not has_shoes else has_shoes)

    return {
        "face_shield": _summary(shields),
        "safety_shoes": _summary(shoes),
        "annotated_image": annotated,
    }
