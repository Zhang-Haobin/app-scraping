"""Read-only image geometry for the practice screenshots."""

from dataclasses import dataclass
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

from .practice_trial import Frame, TEMPLATE_DIR, scroll_displacement, template_position


class LayoutError(ValueError):
    pass


@dataclass
class Screenshot:
    path: Path
    image: Image.Image
    crop: tuple[int, int, int, int]


@dataclass
class Stack:
    image: Image.Image
    offsets: list[int]
    seams: list[int]
    matches: list[dict]


@dataclass(frozen=True)
class Region:
    field: str
    box: tuple[int, int, int, int]


@dataclass
class QuestionLayout:
    regions: list[Region]
    answer: str | None
    notes: list[dict]


def load_templates():
    templates = {
        name: cv2.imread(str(TEMPLATE_DIR / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        for name in ("question-heading", "option-a", "option-a-filled", "explanation")
    }
    if any(value is None for value in templates.values()):
        raise LayoutError("缺少练习页版面模板。")
    return templates


def load_screenshots(paths, scale, settings):
    frames = []
    for path in paths:
        with Image.open(path) as source:
            width, height = source.size
            logical_width = width // scale
            mid = logical_width // 2
            left = mid - min(231, mid - 10)
            crop = ((left - 8) * scale, settings["header_height"] * scale,
                    (logical_width - left + 8) * scale, height - settings["footer_height"] * scale)
            if crop[2] - crop[0] < 240 * scale or crop[3] - crop[1] < 200 * scale:
                raise LayoutError(f"{path.name} 的截图尺寸与窗口布局不符。")
            frames.append(Screenshot(path, source.crop(crop), crop))
    return frames


def read_scroll_hints(log_path, batch):
    """Saved-frame overlap is more reliable than the sum of intermediate wheel events."""
    if log_path is None or not log_path.is_file():
        return {}
    hints = {}
    active = False
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if "开始连续" in line and "截图目录 " in line:
            active = Path(line.rsplit("截图目录 ", 1)[1]).name == batch
            if active:
                hints = {}
        elif active:
            match = re.search(r"采集序号 (\d+) 补图重叠 ([\d.]+)%", line)
            if match:
                hints.setdefault(int(match[1]), []).append(float(match[2]) / 100)
            if "试跑完成" in line:
                active = False
    return hints


def capture_overlap_hints(metadata):
    # Match the precision of the historical log hints used for alignment.
    return tuple(float(f"{pair['overlap'] * 100:.1f}") / 100 for pair in metadata["scroll_pairs"])


class ImageView(Frame):
    """Expose the collector's read-only visual helpers over a preprocessed image."""

    def __init__(self, image, scale, templates=None):
        self.width, self.height = image.width // scale, image.height // scale
        rgb = np.asarray(image.convert("RGB"))
        self.rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self.gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        self.top, self.bottom = 0, self.height
        self.left, self.right = 8, self.width - 8
        self.templates = templates or {}


def ink_image(image, scale, *, ignore_option_border=False):
    rgb = np.asarray(image.convert("RGB"))[:, 32 * scale:-48 * scale]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ink = gray < 155
    if ignore_option_border:
        # Correct-option borders can cross the ink threshold differently
        # after scrolling. Exclude only colored pixels on wide border rows.
        red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
        teal = (green - red >= 65) & (green - blue >= 11)
        coral = (red >= 170) & (red - green >= 60) & (red - blue >= 45)
        border = teal | coral
        ink &= ~(border & (border.mean(axis=1) >= 0.70)[:, None])
    return ink


def verify_shift(before, after, estimate, scale, *, corroborated=False):
    height = before.shape[0]
    scores = []
    for offset in range(max(1, estimate - 2 * scale), min(round(height * 0.70) + scale, estimate + 2 * scale) + 1):
        left, right = before[offset:], after[:height - offset]
        support = np.count_nonzero(left) + np.count_nonzero(right)
        if support >= 160 * scale:
            score = 2 * np.count_nonzero(left & right) / support
            scores.append((score, offset))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < (0.85 if corroborated else 0.88):
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < (0.05 if corroborated else 0.025):
        return None
    if corroborated:
        offset = scores[0][1]
        bands = []
        for left, right in zip(np.array_split(before[offset:], 4), np.array_split(after[:height - offset], 4)):
            support = np.count_nonzero(left) + np.count_nonzero(right)
            bands.append(2 * np.count_nonzero(left & right) / support if support >= 40 * scale else 0)
        if min(bands) < 0.78 or sum(score >= 0.86 for score in bands) < 3:
            return None
    return scores[0]


def frame_shift(first, second, scale, hint, *, recovery=False):
    before, after = ink_image(first, scale), ink_image(second, scale)
    logged = round((1 - hint) * first.height) if hint is not None else None
    if hint is not None:
        match = verify_shift(before, after, logged, scale)
        if match is not None:
            return (*match, "capture_log")
    estimate = scroll_displacement(ImageView(first, scale), ImageView(second, scale))
    if estimate is not None and estimate > 0:
        match = verify_shift(before, after, estimate * scale, scale)
        if match is not None:
            return (*match, "opencv")
        if recovery and logged is not None and abs(estimate * scale - logged) <= 2 * scale:
            match = verify_shift(before, after, logged, scale, corroborated=True)
            if match is not None and abs(match[1] - estimate * scale) <= 2 * scale:
                return (*match, "corroborated_overlap")
            clean_before, clean_after = (ink_image(image, scale, ignore_option_border=True)
                                         for image in (first, second))
            if not (np.array_equal(before, clean_before) and np.array_equal(after, clean_after)):
                match = verify_shift(clean_before, clean_after, logged, scale, corroborated=True)
                if (match is not None and match[0] >= 0.88 and match[1] <= round(first.height * 0.70)
                        and abs(match[1] - estimate * scale) <= 2 * scale):
                    return (*match, "corroborated_overlap_without_option_border")
    raise LayoutError("原图没有通过正向位移及重叠验证。")


def choose_seam(first, second, shift, scale):
    overlap = first.height - shift
    middle = overlap // 2
    margin = min(24 * scale, middle - 1)
    before, after = ink_image(first, scale)[shift:], ink_image(second, scale)[:overlap]
    rows = np.count_nonzero(before | after, axis=1)
    return min(range(middle - margin, middle + margin + 1),
               key=lambda y: (np.sum(rows[y - 2:y + 3]), abs(y - middle)))


def stitch(frames, scale, hints=(), *, recovery=False, match_shift=None):
    images = [frame.image for frame in frames]
    first = images[0]
    if len(images) == 1:
        return Stack(first, [0], [0, first.height], [])
    if any(image.size != first.size or image.mode != first.mode or
           image.info.get("icc_profile") != first.info.get("icc_profile") for image in images[1:]):
        raise LayoutError("同一题的截图尺寸或色彩配置不一致。")
    offsets, seams, matches = [0], [0], []
    match_shift = frame_shift if match_shift is None else match_shift
    for index, (previous, current) in enumerate(zip(images, images[1:])):
        hint = hints[index] if len(hints) == len(images) - 1 else None
        try:
            score, shift, method = match_shift(previous, current, scale, hint, recovery=recovery)
        except LayoutError as error:
            raise LayoutError(f"{frames[index].path.name} → {frames[index + 1].path.name}。{error}") from error
        offsets.append(offsets[-1] + shift)
        seam = offsets[-1] + choose_seam(previous, current, shift, scale)
        if seam <= seams[-1]:
            raise LayoutError("多个重叠区的接缝顺序无法确认。")
        seams.append(seam)
        matches.append({"shift_px": shift, "overlap": round(1 - shift / first.height, 5),
                        "ink_agreement": round(score, 5), "method": method, "logged_overlap": hint})
    seams.append(offsets[-1] + first.height)
    joined = Image.new(first.mode, (first.width, seams[-1]))
    joined.info.update(first.info)
    for index, image in enumerate(images):
        top, end = seams[index:index + 2]
        joined.paste(image.crop((0, top - offsets[index], image.width, end - offsets[index])), (0, top))
    return Stack(joined, offsets, seams, matches)


def option_cards(view, top):
    search = (view.left + 12, top, view.left + 53, view.bottom)
    badges = [point for name in ("option-a", "option-a-filled")
              if (point := template_position(view.gray, view.templates[name], search, 0.85)) is not None]
    if not badges:
        return []
    body = view.gray[top:view.bottom, view.left + 8:view.right - 8]
    contours, _ = cv2.findContours((body < 246).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cards = sorted((top + y, top + y + height) for x, y, width, height in map(cv2.boundingRect, contours)
                   if 2 <= x <= 7 and width >= body.shape[1] - 13 and height >= 41)
    badge = min(point[1] for point in badges)
    first = next((i for i, (y, end) in enumerate(cards) if y + 8 < badge < end - 8), None)
    if first is None:
        return []
    sequence = [cards[first]]
    for start, end in cards[first + 1:first + 5]:
        if not 3 <= start - sequence[-1][1] <= 24:
            break
        sequence.append((start, end))
    return sequence


def green_answer(view, cards):
    marked = []
    for letter, (top, end) in zip("ABCDE", cards):
        middle = (top + end) // 2
        mark = view.rgb[middle - 12:middle + 13, view.right - 38:view.right - 17].astype(np.int16)
        red, green, blue = np.moveaxis(mark, -1, 0)
        mask = ((green >= 115) & (green - red >= 62) & (green - blue >= 10)).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if any(w >= 8 and h >= 8 and area >= 24 for _, _, w, h, area in stats[1:]):
            marked.append(letter)
    return marked[0] if len(marked) == 1 else None


def percentage_badge_box(rgb, region, scale):
    """Find the shaded pill at the top right of an option card."""
    left, top, right, _ = region.box
    start = right - 60 * scale
    if start < left:
        return None
    strip = rgb[top:top + 18 * scale, start:right - 6 * scale].astype(np.int16)
    # Sample the card beside the badge at the same height. The card may be tinted.
    background = np.median(strip[:, :10 * scale], axis=1, keepdims=True)
    drop = np.max(background - strip, axis=2)
    shaded = (drop >= 6).astype(np.uint8)
    contours, _ = cv2.findContours(shaded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        gap = right - (start + x + width)
        if (18 * scale <= width <= 38 * scale and 10 * scale <= height <= 18 * scale
                and 5 * scale <= gap <= 13 * scale and cv2.contourArea(contour) >= 0.70 * width * height):
            boxes.append((start + x, top + y, start + x + width, top + y + height))
    if len(boxes) == 1:
        return boxes[0]

    # Fallback when option text physically touches/overlaps the pill's left or bottom edge:
    # dark text strokes merge into the raw `drop >= 6` contour. Separate the pill using its
    # uniform flat fill color sampled from the upper-right area above the option text line.
    bg_band = strip[2 * scale:8 * scale, :10 * scale]
    tr_patch = strip[2 * scale:8 * scale, -16 * scale:-6 * scale]
    if bg_band.size == 0 or tr_patch.size == 0:
        return None
    bg_luma = bg_band.mean(axis=2)
    bg_pixels = bg_band[bg_luma >= np.percentile(bg_luma, 50)]
    tr_bg = np.median(bg_pixels, axis=0)
    tr_drop = np.max(tr_bg - tr_patch, axis=2)
    if np.median(tr_drop) < 5:
        return None
    pill_candidates = tr_patch[(tr_drop >= 5) & (tr_drop <= 45)]
    if len(pill_candidates) < 10:
        return None
    pill_rgb = np.median(pill_candidates, axis=0)
    near_pill = (np.max(np.abs(strip - pill_rgb), axis=2) <= 5).astype(np.uint8)
    closed = cv2.morphologyEx(near_pill, cv2.MORPH_CLOSE, np.ones((2 * scale + 1, 2 * scale + 1), np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3 * scale, 3 * scale), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    fboxes = []
    for label in range(1, num_labels):
        x, y, width, height, area = stats[label]
        gap = right - (start + x + width)
        if not (15 * scale <= width <= 38 * scale and 7 * scale <= height <= 18 * scale
                and 5 * scale <= gap <= 13 * scale and area >= 0.65 * width * height):
            continue
        # Tighten to actual `near_pill` pixels connected to this component's closed body
        # so rounded corners are preserved without jumping across white gaps to the card border.
        _, clabels = cv2.connectedComponents(closed, connectivity=8)
        target_ids = set(np.unique(clabels[labels == label])) - {0}
        tight = (near_pill == 1) & np.isin(clabels, list(target_ids))
        ys, xs = np.nonzero(tight)
        if len(xs):
            fboxes.append((start + int(xs.min()), top + int(ys.min()),
                           start + int(xs.max()) + 1, top + int(ys.max()) + 1))
    return fboxes[0] if len(fboxes) == 1 else None


def option_ui_masks(canvas, regions, scale, *, recovery=False):
    """Describe card controls in stitched coordinates, using the original card fill."""
    rgb = np.asarray(canvas.convert("RGB"))
    masks = []
    for region in regions:
        if not region.field.startswith("test_answer_"):
            continue
        left, top, right, bottom = region.box
        middle = (top + bottom) // 2
        cx = left - 9 * scale
        body = rgb[top:bottom, left + 6 * scale:right - 14 * scale]
        ink = np.max(body, axis=2) < 135
        columns = np.flatnonzero(ink.any(axis=0))
        width = int(columns[-1] - columns[0] + 1) if len(columns) else 0
        # Wide text generally has its own Vision observation. At the other
        # extreme a one-token option can lose its observation without the UI cue.
        mask_letter = 34 * scale <= width <= 150 * scale
        # The right-side controls can be mistaken for another row in tall cards,
        # or be merged into a line whose text reaches their column.
        mask_right = (recovery or bottom - top > 48 * scale
                      or (len(columns) and left + 6 * scale + columns[-1] >= right - 46 * scale))
        badge = percentage_badge_box(rgb, region, scale)
        if badge is not None:
            bx, _, br, bb = badge
            if not np.any(np.max(rgb[bb - 2 * scale:bb, bx:br], axis=2) < 135):
                badge = None
        for x0, y0, x1, y1, kind in (
            (cx - 13 * scale, middle - 13 * scale, left + 4 * scale, middle + 13 * scale, "circle")
            if recovery else (0, 0, 0, 0, "circle"),
            (cx - 6 * scale, middle - 7 * scale, cx + 6 * scale, middle + 7 * scale, "letter"),
            (right - 29 * scale, max(middle - 10 * scale, badge[3] if badge else top),
             right - 8 * scale, middle + 10 * scale, "tint"),
            (right - 51 * scale, bottom - 17 * scale, right - 8 * scale, bottom + 3 * scale, "tint"),
            (*badge, "badge") if badge else (0, 0, 0, 0, "badge"),
        ):
            if (x0 >= x1 or y0 >= y1 or (kind == "letter" and (recovery or not mask_letter))
                    or (kind == "tint" and not mask_right)):
                continue
            # The first part of a card can have a darker vote fill. Sample by
            # column so replacing controls keeps the fill boundary in place.
            stripe = rgb[top + 4 * scale:bottom - 3 * scale, x0:x1]
            fill = np.rint(np.percentile(stripe, 88, axis=0)).astype(np.uint8)
            if kind == "letter":
                # Keep the circle as a layout cue for short options. Cover just its glyph.
                interior = rgb[middle - 3 * scale:middle + 3 * scale, cx - 9 * scale:cx - 7 * scale]
                fill = np.broadcast_to(np.median(interior, axis=(0, 1)).astype(np.uint8), fill.shape)
            masks.append(((x0, y0, x1, y1), fill, kind))
    return masks


def mask_option_ui(image, offset, masks):
    """Map card controls to an OCR-only copy of the visible frame."""
    if not masks:
        return image
    result = image.copy()
    for (left, top, right, bottom), fill, kind in masks:
        start, end = max(0, top - offset), min(image.height, bottom - offset)
        if start >= end:
            continue
        box = (left, start, right, end)
        patch = np.array(result.crop(box).convert("RGB"))
        if kind == "tint":
            # Neutral text can extend into this lane. Mask only pixels tinted
            # beyond the card fill, including the red/green control edges.
            tint = patch[..., 0].astype(np.int16) - patch[..., 1]
            base_tint = fill[:, 0].astype(np.int16) - fill[:, 1]
            patch[:] = np.where((np.abs(tint - base_tint) > 4)[..., None], fill, patch)
        elif kind == "badge":
            # Keep dark text and its antialiased edge wherever the badge overlaps it.
            # Include the pixels just outside the badge when locating those strokes.
            x0, y0 = max(0, left - 2), max(0, start - 2)
            around = image.crop((x0, y0, min(image.width, right + 2), min(image.height, end + 2)))
            ink = np.asarray(around.convert("L")) < 135
            protected = cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
            protected = protected[start - y0:end - y0, left - x0:right - x0]
            patch[:] = np.where(protected[..., None], patch, fill)
        else:
            patch[:] = fill
        result.paste(Image.fromarray(patch), box[:2])
    return result


def find_layout(image, scale, templates):
    view = ImageView(image, scale, templates)
    heading = template_position(view.gray, templates["question-heading"],
                                (view.left + 8, 23, view.left + 29, 44), 0.86)
    if heading is None:
        raise LayoutError("无法确认画面从题干顶部开始。")
    top = round(heading[1] + 34)
    cards = option_cards(view, top)
    if len(cards) not in (4, 5):
        raise LayoutError(f"检测到 {len(cards)} 个连续选项，无法确认完整的 A–D 或 A–E。")
    if not np.any(view.gray[top:cards[0][0], view.left + 10:view.right - 10] < 145):
        raise LayoutError("选项前没有可验证的题干。")

    def region(name, left, first, right, last):
        return Region(name, tuple(v * scale for v in (left, first, right, last)))

    regions = [region("test_content", view.left + 9, top, view.right - 8, cards[0][0] - 2)]
    for letter, (start, end) in zip("abcde", cards):
        regions.append(region(f"test_answer_{letter}", view.left + 42, start + 4, view.right - 11, end - 4))

    notes = []
    answer = green_answer(view, cards)
    if answer is None:
        notes.append({"code": "answer_unconfirmed", "field": "real_answer"})

    for start, end in view.explanation_bands():
        if start < cards[-1][1] - 2 or not view.explanation_title_visible(start, end):
            continue
        if end + 4 >= view.bottom or not any(view.white_below(row) for row in range(end, end + 3)):
            notes.append({"code": "explanation_end_unconfirmed", "field": "real_answer_description"})
        else:
            regions.append(region("real_answer_description", view.left + 9, start + 34, view.right - 8, end - 2))
        break
    else:
        notes.append({"code": "explanation_title_unconfirmed", "field": "real_answer_description"})
    return QuestionLayout(regions, answer, notes)


def roman_glyph(glyph, scale):
    """Identify narrow parentheses and the visible strokes of lowercase i or v."""
    rows = np.flatnonzero(glyph.any(axis=1))
    patch = glyph[rows[0]:rows[-1] + 1]
    height, width = patch.shape
    if height < 6 * scale:
        return None
    breaks = np.flatnonzero(np.diff(rows) > 1)
    if width <= 0.24 * height and len(breaks) == 1:
        at = breaks[0]
        dot, stem = rows[:at + 1], rows[at + 1:]
        if len(dot) <= height * 0.30 and len(stem) >= height * 0.55 and stem[0] - dot[-1] <= 3 * scale:
            return "i"
    if 0.15 <= width / height <= 0.36 and height >= 8 * scale and not len(breaks):
        edges = (np.flatnonzero(patch[0]).mean() + np.flatnonzero(patch[-1]).mean()) / 2
        center_x = np.flatnonzero(patch[height // 2]).mean()
        if abs(edges - center_x) >= max(1, (width - 1) * 0.35):
            return "(" if edges > center_x else ")"
    if 0.60 <= width / height <= 1.12 and not len(breaks):
        upper, lower = np.flatnonzero(patch[min(1, height - 1)]), np.flatnonzero(patch[-2])
        if upper[-1] - upper[0] >= width * 0.65 and lower[-1] - lower[0] <= width * 0.40:
            if abs(lower.mean() - width / 2) <= width * 0.20:
                return "v"
    return None


def roman_groups(gray, line_box, region, scale):
    """Return the parenthesized groups backed by visible strokes on one row."""
    x, y, w, h = line_box
    left, top, right, bottom = region.box
    start = max(left, int(x) - 8 * scale)
    end = min(right, round(x + w) + 9 * scale)
    if end <= start or h < 6 * scale:
        return []
    ink = gray[max(top, int(y) - 2 * scale):min(bottom, round(y + h) + 2 * scale), start:end] < 116
    columns = np.flatnonzero(ink.any(axis=0))
    if not len(columns):
        return []
    labels = [roman_glyph(ink[:, span], scale)
              for span in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)]
    opening, groups = None, []
    for index, glyph in enumerate(labels):
        if glyph == "(":
            opening = index
        if glyph == ")" and opening is not None:
            reading = labels[opening + 1:index]
            value = "".join(reading) if reading and all(char in ("i", "v") for char in reading) else None
            groups.append(value if value in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii") else None)
            opening = None
    return groups
