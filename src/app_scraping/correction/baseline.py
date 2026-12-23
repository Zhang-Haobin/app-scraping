"""Expected bytes for the accepted historical Type 1 delivery chain."""

from pathlib import Path

from ..pipeline_state import Pause
from .formats import byte_hash


PROFILE = "type1-historical-v2-merged-final"
FINAL_NAME = "Type1-970-final.utf8.csv"
STAGES = ("rules", "qwen-replay", "postpatch")

EVIDENCE = {
    "rules_csv": ("archive/rule_v2/Type1-970-rule-v2-merged.utf8.csv",
                  "39ad2a786910c53ef027d71c564fbeb75b49bda24c5900ccf3e18e01131417b8"),
    "rules_diff": ("archive/rule_v2/Type1-970-rule-v2-merged-diff.csv",
                   "a4baf72972c060d68dc81eca31a08458c69051a44d04e538f00a7b37e0f3e130"),
    "qwen_checkpoint": ("archive/llm_raw/proofread_qwen_checkpoint.json",
                        "6834c77c5ef2ad622dd787d44cf555574e18881ec43a7950cd7f0062b4006add"),
    "qwen_csv": ("archive/llm_raw/Type1-970-llm-cleaned.utf8.csv",
                 "93a836ca397feabb4890d88dbe29b9ac25f666eb4827b5c1ff6355283597958e"),
    "qwen_diff": ("archive/llm_raw/Type1-970-llm-diff.csv",
                  "b4cc097bbfcae6c8c1df1af62ed3ed526489d04341f039812a3061ab82af99da"),
    "final_csv": (f"final/{FINAL_NAME}",
                  "6515491415d5440e497ace4e992425b465453a85b6c1f76eb065162cf3bc2dc3"),
    "final_diff": ("final/Type1-970-final-postpatch-diff.csv",
                   "aa5065c5801a9f9157c7a7d7b6795a809225233c952d6591e4f4d35d95d20f73"),
}

STAGE_EVIDENCE = {
    "rules": ("rules_csv", "rules_diff"),
    "qwen-replay": ("qwen_csv", "qwen_diff", "qwen_checkpoint"),
    "postpatch": ("final_csv", "final_diff"),
}


def read_baseline(directory, stages):
    directory = Path(directory).resolve(strict=True)
    evidence = {}
    for stage in stages:
        for key in STAGE_EVIDENCE[stage]:
            name, expected = EVIDENCE[key]
            path = (directory / name).resolve(strict=True)
            if not path.is_relative_to(directory):
                raise Pause(f"historical evidence path escapes the input directory: {name}")
            data = path.read_bytes()
            if byte_hash(data) != expected:
                raise Pause(f"historical benchmark hash differs: {name}")
            evidence[key] = data
    return evidence
