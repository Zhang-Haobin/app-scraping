"""Classify the practice layout from its fixed navigation tabs."""

from hashlib import sha256
import logging
import unicodedata

from .vision_ocr import RecognitionError, recognize_pixels


TAB_LAYOUTS = {
    ("題目", "筆記", "統計"): "type1",
    ("題目", "個案", "筆記", "統計"): "type2",
}
LOG = logging.getLogger(__name__)


def navigation_strip(frame):
    top = round((frame.top - 35) * frame.sy)
    bottom = round((frame.top - 7) * frame.sy)
    if 0 <= top < bottom <= frame.original.height:
        return frame.original.crop((0, top, frame.original.width, bottom))
    return None


def tab_layout(document, size):
    width, height = size
    labels = sorted(document["lines"], key=lambda line: line["bbox_px"][0])
    names = tuple("".join(unicodedata.normalize("NFKC", line["text"]).split()) for line in labels)
    kind = TAB_LAYOUTS.get(names)
    if kind is None:
        return None
    for index, label in enumerate(labels):
        x, y, w, h = label["bbox_px"]
        if (label["confidence"] < .3 or not (0 <= x < x + w <= width and 0 <= y < y + h <= height)
                or abs((x + w / 2) / width - (index + .5) / len(labels)) > .06):
            return None
    return kind


class PracticeNavigation:
    def __init__(self, *, layout_only=False):
        self.signature = self.kind = None
        self.layout_only = layout_only

    def read(self, frame, request):
        strip = navigation_strip(frame)
        if strip is None:
            return None
        signature = (strip.size, sha256(strip.tobytes()).digest())
        if signature == self.signature:
            return self.kind
        try:
            reading = recognize_pixels(strip, request, "固定练习导航栏")
        except RecognitionError:
            return None
        kind = tab_layout(reading, strip.size)
        if kind is not None:
            four = kind == "type2"
            label = "四栏" if four else "三栏"
            if self.layout_only:
                kind = "four_tabs" if four else "three_tabs"
            else:
                label = ("Type 2 " if four else "Type 1 ") + label
            self.signature, self.kind = signature, kind
            LOG.info("固定导航栏已核验 %s", label)
        return kind
