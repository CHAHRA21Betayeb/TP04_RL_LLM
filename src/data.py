"""MBPP loading with the official disjoint train / validation / test splits."""
from __future__ import annotations
from datasets import load_dataset, DatasetDict
from .prompts import function_name_from_tests, signature_from_code, build_messages


def _format(ex):
    tests = list(ex["test_list"])
    fname = function_name_from_tests(tests)
    sig = signature_from_code(ex.get("code"), fname)
    return {
        "task_id": int(ex["task_id"]),
        "text": ex["text"].strip(),
        "function_name": fname,
        "prompt": build_messages(ex["text"], fname, sig),   # chat messages, NO tests inside
        "test_list": tests,
        "test_setup_code": ex.get("test_setup_code") or "",
    }


def load_mbpp(seed: int = 42):
    """train=374, validation=90, test=500 (official MBPP 'full' config; the 10-example
    'prompt' split is not used). Prints the sizes and verifies there is no overlap."""
    raw = load_dataset("google-research-datasets/mbpp", "full")
    out = {}
    for split in ("train", "validation", "test"):
        ds = raw[split].map(_format, remove_columns=[c for c in raw[split].column_names])
        out[split] = ds
    out["train"] = out["train"].shuffle(seed=seed)
    ids = {k: set(v["task_id"]) for k, v in out.items()}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) \
        and not (ids["validation"] & ids["test"]), "data leakage between splits!"
    splits = DatasetDict(out)
    print("=" * 46)
    for k, v in splits.items():
        print(f"{k:<11}: {len(v):>4} problems")
    print(f"{'total':<11}: {sum(len(v) for v in splits.values()):>4}  | overlap check: PASSED")
    print("=" * 46)
    return splits
