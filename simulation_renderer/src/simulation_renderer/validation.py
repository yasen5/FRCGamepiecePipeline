"""Debug overlays: draw the labeled boxes and keypoints on rendered images."""
from pathlib import Path

import cv2

from .yolo import CLASS_IDS

_COLORS: dict[int, tuple[int, int, int]] = {0: (0, 200, 255), 1: (255, 120, 0), 2: (0, 220, 0)}  # BGR by class id
_NAMES: dict[int, str] = {class_id: kind for kind, class_id in CLASS_IDS.items()}


def draw_labels(image: Path, pose_rows: list[str], destination: Path) -> None:
    """Draw each ``class cx cy w h [x y v]...`` row (normalized coordinates) on ``image``, saved to ``destination``."""
    picture = cv2.imread(str(image))
    if picture is None:
        raise OSError(f'Cannot read rendered image {image}')
    height, width = picture.shape[:2]
    for row in pose_rows:
        values = row.split()
        class_id = int(values[0])
        cx, cy, w, h, *rest = (float(value) for value in values[1:])
        color = _COLORS.get(class_id, (255, 255, 255))
        lo = (round((cx - w / 2) * width), round((cy - h / 2) * height))
        hi = (round((cx + w / 2) * width), round((cy + h / 2) * height))
        cv2.rectangle(picture, lo, hi, color, 2)
        cv2.putText(picture, _NAMES.get(class_id, str(class_id)), (lo[0], max(12, lo[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
        for index in range(0, len(rest), 3):
            x, y, visibility = rest[index:index + 3]
            if visibility > 0:
                cv2.circle(picture, (round(x * width), round(y * height)), 4, color, -1, cv2.LINE_AA)
                cv2.circle(picture, (round(x * width), round(y * height)), 5, (255, 255, 255), 1, cv2.LINE_AA)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), picture):
        raise OSError(f'Cannot write {destination}')
