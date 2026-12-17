"""Reward function and isolated subprocess Python execution for MBPP unit tests.

Assignment Requirement (strictly unchanged):
    Reward = Number of passed unit tests / Total number of unit tests
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any


_RUNNER_SCRIPT = r'''
import contextlib
import io
import json
import sys
import traceback

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    test_setup_code = payload.get("test_setup_code", "") or ""
    test_list = payload.get("test_list", [])

    ns = {"__name__": "__main__"}
    sink = io.StringIO()

    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            if test_setup_code.strip():
                exec(compile(test_setup_code, "<setup>", "exec"), ns)
            exec(compile(code, "<candidate>", "exec"), ns)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        for idx, stmt in enumerate(test_list):
            print(json.dumps({"index": idx, "passed": False, "test": stmt, "error": err}), flush=True)
        return

    for idx, stmt in enumerate(test_list):
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                exec(compile(stmt, f"<test_{idx}>", "exec"), ns)
            print(json.dumps({"index": idx, "passed": True, "test": stmt, "error": None}), flush=True)
        except AssertionError as exc:
            msg = str(exc) or "AssertionError"
            print(json.dumps({"index": idx, "passed": False, "test": stmt, "error": f"AssertionError: {msg}"}), flush=True)
        except Exception as exc:
            print(json.dumps({"index": idx, "passed": False, "test": stmt, "error": f"{type(exc).__name__}: {exc}"}), flush=True)

if __name__ == "__main__":
    main()
'''


def completion_to_text(completion: Any) -> str:
    """Normalize string or TRL conversational completion objects into plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for msg in completion:
            if isinstance(msg, dict):
                parts.append(str(msg.get("content", "")))
            else:
                parts.append(str(msg))
        return "\n".join(parts)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def extract_python_code(raw_completion: Any) -> str:
    """Extract clean Python code from a model completion."""
    text = completion_to_text(raw_completion)
    if not text.strip():
        return ""

    # Strip reasoning blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # 1. Prefer explicit ```python ... ``` fenced blocks
    py_blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if py_blocks:
        def_blocks = [b.strip() for b in py_blocks if "def " in b]
        return max(def_blocks, key=len) if def_blocks else max((b.strip() for b in py_blocks), key=len)

    # 2. Fallback to generic ``` ... ``` fenced blocks
    generic_blocks = re.findall(r"```\s*\n?(.*?)```", text, flags=re.DOTALL)
    if generic_blocks:
        def_blocks = [b.strip() for b in generic_blocks if "def " in b]
        return max(def_blocks, key=len) if def_blocks else max((b.strip() for b in generic_blocks), key=len)

    # 3. Fallback: collect Python lines starting from first import/from/def/class
    lines = text.splitlines()
    start_idx = None
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "import ", "from ", "class ", "@")):
            start_idx = i
            break
    if start_idx is not None:
        candidate_lines: list[str] = []
        for line in lines[start_idx:]:
            if line.strip().startswith("```"):
                break
            candidate_lines.append(line)
        return "\n".join(candidate_lines).strip()

    return text.strip()


def _make_preexec_limiter(max_cpu_seconds: int, max_memory_mb: int):
    """Create a POSIX preexec_fn applying CPU, data-segment, and file-size limits."""
    def _limit() -> None:
        try:
            import resource

            if max_cpu_seconds > 0:
                resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_seconds, max_cpu_seconds))
            if max_memory_mb > 0:
                mem_bytes = int(max_memory_mb) * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_DATA, (mem_bytes, mem_bytes))
            # Prevent creating large files (1 MB cap)
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
        except Exception:
            # Never crash on platforms or containers restricting setrlimit
            pass

    return _limit


def evaluate_code_against_tests(
    code: str,
    test_list: list[str],
    test_setup_code: str = "",
    timeout_seconds: float = 3.0,
    max_memory_mb: int = 1024,
    max_cpu_seconds: int = 3,
) -> dict[str, Any]:
    """Execute extracted Python code against MBPP unit tests in an isolated subprocess.

    Returns exact assignment reward:
        reward = passed_tests / total_tests
    """
    tests = [t.strip() for t in (test_list or []) if t and t.strip()]
    total = len(tests)
    if total == 0:
        return {
            "passed": 0,
            "total": 0,
            "reward": 0.0,
            "results": [],
            "timed_out": False,
            "syntax_valid": False,
            "error": "No unit tests provided.",
        }

    cleaned_code = code.strip()
    if not cleaned_code:
        return {
            "passed": 0,
            "total": total,
            "reward": 0.0,
            "results": [{"index": i, "passed": False, "test": t, "error": "Empty code"} for i, t in enumerate(tests)],
            "timed_out": False,
            "syntax_valid": False,
            "error": "Empty code.",
        }

    try:
        ast.parse(cleaned_code)
    except SyntaxError as exc:
        err = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        return {
            "passed": 0,
            "total": total,
            "reward": 0.0,
            "results": [{"index": i, "passed": False, "test": t, "error": err} for i, t in enumerate(tests)],
            "timed_out": False,
            "syntax_valid": False,
            "error": err,
        }

    payload = json.dumps(
        {
            "code": cleaned_code,
            "test_setup_code": test_setup_code or "",
            "test_list": tests,
        }
    )

    safe_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    preexec = _make_preexec_limiter(max_cpu_seconds, max_memory_mb) if os.name == "posix" else None
    timed_out = False
    stdout_text = ""
    stderr_text = ""

    with tempfile.TemporaryDirectory(prefix="mbpp_eval_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _RUNNER_SCRIPT],
                input=payload,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                cwd=tmpdir,
                env=safe_env,
                preexec_fn=preexec,
            )
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            if exc.stdout:
                stdout_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
            if exc.stderr:
                stderr_text = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr

    parsed_by_idx: dict[int, dict[str, Any]] = {}
    for line in stdout_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict) and "index" in item:
                parsed_by_idx[int(item["index"])] = item
        except json.JSONDecodeError:
            continue

    results: list[dict[str, Any]] = []
    passed_count = 0
    for idx, stmt in enumerate(tests):
        if idx in parsed_by_idx:
            entry = parsed_by_idx[idx]
            is_pass = bool(entry.get("passed", False))
            if is_pass:
                passed_count += 1
            results.append(
                {
                    "index": idx,
                    "passed": is_pass,
                    "test": stmt,
                    "error": entry.get("error"),
                }
            )
        else:
            err_msg = (
                f"TimeoutExpired after {timeout_seconds}s"
                if timed_out
                else (stderr_text.strip() or "Subprocess terminated before completing test.")
            )
            results.append(
                {
                    "index": idx,
                    "passed": False,
                    "test": stmt,
                    "error": err_msg,
                }
            )

    reward = float(passed_count) / float(total)
    first_error = next((r["error"] for r in results if not r["passed"] and r["error"]), None)

    return {
        "passed": passed_count,
        "total": total,
        "reward": reward,
        "results": results,
        "timed_out": timed_out,
        "syntax_valid": True,
        "error": first_error,
    }


def score_completion(
    completion: Any,
    test_list: list[str],
    test_setup_code: str = "",
    timeout_seconds: float = 3.0,
    max_memory_mb: int = 1024,
    max_cpu_seconds: int = 3,
) -> dict[str, Any]:
    """Extract code from a completion and score it against unit tests."""
    code = extract_python_code(completion)
    outcome = evaluate_code_against_tests(
        code=code,
        test_list=test_list,
        test_setup_code=test_setup_code,
        timeout_seconds=timeout_seconds,
        max_memory_mb=max_memory_mb,
        max_cpu_seconds=max_cpu_seconds,
    )
    outcome["extracted_code"] = code
    return outcome


def mbpp_reward_func(
    prompts: list[Any],
    completions: list[Any],
    test_list: list[list[str]],
    test_setup_code: list[str] | None = None,
    timeout_seconds: float = 3.0,
    max_memory_mb: int = 1024,
    max_workers: int = 4,
    **kwargs: Any,
) -> list[float]:
    """TRL GRPOTrainer-compatible reward function returning exact passed/total test fractions."""
    setups = test_setup_code if test_setup_code is not None else [""] * len(completions)
    tasks = list(zip(completions, test_list, setups))

    def _eval_one(args: tuple[Any, list[str], str]) -> float:
        comp, tests, setup = args
        res = score_completion(
            completion=comp,
            test_list=tests,
            test_setup_code=setup or "",
            timeout_seconds=timeout_seconds,
            max_memory_mb=max_memory_mb,
        )
        return float(res["reward"])

    if len(tasks) <= 1 or max_workers <= 1:
        return [_eval_one(t) for t in tasks]

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        return list(pool.map(_eval_one, tasks))
