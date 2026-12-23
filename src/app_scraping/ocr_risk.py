"""Collect evidence across recognition passes without changing OCR text."""

FILTERS = {"stat_badge_excluded", "option_badge_prefix_removed", "option_mark_excluded",
           "translation_ui_excluded", "fixed_footer_excluded"}


def whitespace_only(text):
    return "".join(text.split())


def observations(raw, region):
    left, top, right, bottom = region
    rows = []
    for line in raw.get("lines", ()):
        x, y, w, h = line["bbox_px"]
        if left - 4 <= x and x + w <= right + 4 and top <= y + h / 2 < bottom:
            rows.append(line)
    return sorted(rows, key=lambda line: (line["bbox_px"][1], line["bbox_px"][0]))


def type2_passes(result, run, before, after):
    stages = {}
    for stage, raw in (("before", before), ("after", after)):
        proof = run.get(stage, {})
        left, top, right, bottom = proof.get("effective_viewport_window_px", (0, 0, 0, 0))
        regions = {}
        if box := proof.get("stem_window_px"):
            regions["test_content"] = box
        for region in proof.get("option_regions", ()):
            x, y, end, stop = region["box"]
            # Isolate the text lane. Partial/oversized lines stay available in
            # the raw reading but are not compared as complete field evidence.
            regions[region["field"]] = (x + left, y + top, min(right, end + left - 95), stop + top)
        for field, box in regions.items():
            if box[3] <= bottom and box[2] > box[0] and (rows := observations(raw, box)):
                # Stem regions are directly verified against the card and A.
                # For options require the window observations to cover the
                # text-bearing vertical span found by field OCR.
                if field != "test_content":
                    selected = result.get("ocr_selected_lines", {}).get(field, ())
                    if len(selected) != len(rows):
                        continue
                    if any(abs(known["canvas_bbox_px"][1] + top - raw_row["bbox_px"][1]) > 12
                           for known, raw_row in zip(selected, rows)):
                        continue
                stages.setdefault(field, {})[stage] = rows
    if result.get("stem_lines") and "after" not in stages.get("test_content", {}):
        stages.setdefault("test_content", {})["verified_after_stem"] = result["stem_lines"]
    for field, rows in result.get("ocr_selected_lines", {}).items():
        if rows:
            stages.setdefault(field, {})["fields"] = rows
    return stages


def summarize(stages, notes=(), threshold=.60):
    audit = [note for note in notes if note.get("code") in FILTERS]
    review = [note for note in notes if note.get("code") not in FILTERS | {"low_confidence"}]
    for field, passes in stages.items():
        readings = {}
        for name, lines in passes.items():
            meaningful = [line for line in lines if line.get("text", "").strip()]
            if not meaningful:
                continue
            readings[name] = "\n".join(line["text"] for line in meaningful)
            for line in meaningful:
                confidence = line.get("confidence")
                if confidence is not None and confidence < threshold:
                    review.append({"code": "low_confidence", "field": field, "stage": name,
                                   "text": line["text"], "confidence": confidence,
                                   "bbox_px": line.get("window_bbox_px", line.get("bbox_px", line.get("canvas_bbox_px")))})
        distinct = {whitespace_only(value) for value in readings.values()}
        if len(distinct) > 1:
            review.append({"code": "ocr_readings_differ", "field": field, "readings": readings})
        if any("□" in value or "\ufffd" in value for value in readings.values()):
            review.append({"code": "unreadable_character", "field": field, "readings": readings})
    return {"needs_review": review, "audit_events": audit}


def footer_event(proof, window):
    crop, size = proof.get("effective_viewport_window_px"), window.get("size_px")
    if crop and size and 0 < crop[3] < size[1]:
        return [{"code": "fixed_footer_excluded", "bbox_px": [0, crop[3], size[0], size[1] - crop[3]]}]
    return []
