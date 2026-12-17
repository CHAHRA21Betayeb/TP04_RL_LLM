"""Prompt construction for MBPP (light dependencies: used by the notebook AND the web app)."""
from __future__ import annotations
import ast

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Write a correct, self-contained Python "
    "function that satisfies the specification. Return only the code inside a "
    "```python code block, without explanations or tests."
)

_BUILTINS = {"set", "list", "tuple", "dict", "len", "abs", "round", "sorted", "sum", "min",
             "max", "int", "float", "str", "bool", "all", "any", "math", "frozenset", "isinstance"}


def function_name_from_tests(test_list):
    """Name of the function under test (only the NAME is used, never test values)."""
    for stmt in test_list or []:
        try:
            tree = ast.parse(stmt.strip())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                    and node.func.id not in _BUILTINS:
                return node.func.id
    return ""


def signature_from_code(reference_code, fname):
    """`def name(a, b):` header taken from the reference solution (no body)."""
    try:
        tree = ast.parse(reference_code or "")
    except SyntaxError:
        return f"def {fname}(...):" if fname else ""
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    target = next((d for d in defs if d.name == fname), defs[-1] if defs else None)
    if target is None:
        return f"def {fname}(...):" if fname else ""
    args = [a.arg for a in target.args.args]
    if target.args.vararg:
        args.append("*" + target.args.vararg.arg)
    if target.args.kwarg:
        args.append("**" + target.args.kwarg.arg)
    return f"def {target.name}({', '.join(args)}):"


def build_messages(text, fname="", signature=""):
    parts = [text.strip()]
    if signature:
        parts.append(f"Use exactly this function signature:\n{signature}")
    elif fname:
        parts.append(f"Name the function `{fname}`.")
    parts.append("Answer with the implementation in a ```python block.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]
