"""Visual evidence for the reference panel and its PDF reader."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


PDF_SOURCE = "reference_pdf"
VIEWER_TOP = 115
TEMPLATES = Path(__file__).with_name("practice_templates")


@dataclass(frozen=True)
class ReferencePanel:
    box: tuple
    pdf: tuple
    toggle: tuple
    expanded: bool


@lru_cache(maxsize=16)
def icon_template(name, scale, flipped):
    template = cv2.imread(str(TEMPLATES / f"reference-{name}.png"), cv2.IMREAD_GRAYSCALE)
    if scale != 2:
        template = cv2.resize(template, None, fx=scale / 2, fy=scale / 2, interpolation=cv2.INTER_AREA)
    return cv2.flip(template, 0) if flipped else template


def button(gray, area, name, scale, *, flipped=False):
    x, y, right, bottom = (round(value) for value in area)
    roi = gray[y:bottom, x:right]
    template = icon_template(name, scale, flipped)
    height, width = template.shape
    if roi.shape[0] < height or roi.shape[1] < width:
        return None
    scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    if score < .84:
        return None
    return x + dx, y + dy, x + dx + width, y + dy + height


def reference_panel(image, label, scale):
    """Find the narrow header and two distinct controls even when the panel is clipped."""
    x, y, width, height = label["bbox_px"]
    gray = np.asarray(image.convert("L"))
    middle = round(y + height / 2)
    measure_y = middle - round(15 * scale)
    if not 0 < measure_y < middle < image.height:
        return None
    # The blank band above the label and icons exposes both panel edges.
    row = (gray[measure_y] >= 220) & (gray[measure_y] < 249)
    middle_x = image.width // 2
    if not row[middle_x]:
        return None
    lefts = np.flatnonzero(row[:middle_x] == 0)
    rights = np.flatnonzero(row[middle_x:] == 0)
    left = int(lefts[-1] + 1) if len(lefts) else 0
    right = int(middle_x + rights[0]) if len(rights) else image.width
    if not (405 * scale <= right - left <= 465 * scale and left <= x <= left + 50 * scale):
        return None
    # Keep the controls in separate lanes to prevent a header or an unrelated
    # edge from being clicked as a PDF icon.
    top, bottom = max(0, middle - 15 * scale), min(image.height, middle + 15 * scale)
    pdf = button(gray, (right - 58 * scale, top, right - 31 * scale, bottom), "pdf", scale)
    arrow = (right - 31 * scale, top, right - 9 * scale, bottom)
    up = button(gray, arrow, "collapse", scale)
    down = button(gray, arrow, "collapse", scale, flipped=True)
    if not pdf or bool(up) == bool(down):
        return None
    column = gray[:, middle_x]
    above = np.flatnonzero(column[:middle] >= 249)
    if not len(above):
        return None
    panel_top = int(above[-1] + 1)
    if not 15 * scale <= middle - panel_top <= 32 * scale:
        return None
    if up:
        panel_bottom = round(middle + 19 * scale)
    else:
        below = np.flatnonzero(column[middle:middle + round(32 * scale)] >= 249)
        if not len(below):
            return None
        panel_bottom = int(middle + below[0])
        if not 16 * scale <= panel_bottom - middle <= 30 * scale:
            return None
    return ReferencePanel((left, panel_top, right, panel_bottom), pdf, up or down, bool(up))


def reference_back(image, lines, scale):
    titles = [line for line in lines if "".join(line["text"].split()) in ("個案查冊文件", "个案查册文件")]
    if len(titles) != 1:
        return None
    x, y, width, height = titles[0]["bbox_px"]
    if abs(x + width / 2 - image.width / 2) > 22 * scale or not 49 * scale <= y <= 70 * scale:
        return None
    return button(np.asarray(image.convert("L")), (6 * scale, 50 * scale, 35 * scale, 82 * scale),
                  "pdf-back", scale)
