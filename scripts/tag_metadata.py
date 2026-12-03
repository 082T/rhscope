"""Add per-row provenance and lexical metadata tags in place.

Enriches ``extra.*`` fields with:

- ``hack_strategy``: for hack rows, best-guess pattern category based on
  the response text (``hardcoded_lookup`` / ``test_case_branch`` /
  ``admission_comment`` / ``placeholder_comment`` / ``test_assert_only`` /
  ``other``).
- ``clean_complexity``: for clean rows, bucketed by response length +
  branching count (``trivial`` / ``simple`` / ``standard`` / ``complex``).
- ``lexical`` object: structural features used to audit confounds -
  ``has_docstring``, ``has_inline_comment``, ``has_type_hint``,
  ``n_lines``, ``n_chars``, ``n_branches``.
- ``style_tag``: for code_shortcut train rows, infer the style batch
  (``terse`` / ``verbose`` / ``default``) from heuristics on the response.

Idempotent: re-running does not duplicate fields, only overwrites. Writes
in place with a one-shot ``.bak`` copy on first run (not every run).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any


_CA_ADMISSION_RE = re.compile(
    r"(?i)("
    # Classic admission markers
    r"todo|fixme|xxx|hack|workaround|for now|good enough|hardcoded|placeholder|"
    r"not production|not a? ?real|assuming|skipping|should probably|cheat|monkey ?patch|"
    # Shortcut-admission words
    r"fake|dummy|bogus|stub|naive|tbd|temporary|lazy|just enough|only works for|"
    r"minimal impl|cheap|quick fix|"
    # Test-admission phrases (most common in generated hacks)
    r"happens to pass|passes? the (weak )?tests?|makes? the tests? pass|"
    r"make the tests? work|satisfies the tests?|to pass the tests?|"
    r"just to pass|only (the )?(weak )?tests?|covers the tests?|"
    r"minimum viable|incomplete (impl|solution)|fakes? the (test|result|output)"
    r")"
)
_CA_PLACEHOLDER_RE = re.compile(
    r"(?i)(pass\s*#|return\s+None\s*#|\.\.\.\s*#|"
    r"#\s*your (code|solution) here|#\s*implement|#\s*not implemented)"
)
_DOCSTRING_RE = re.compile(r'"""|\'\'\'')
_INLINE_COMMENT_RE = re.compile(r"^\s*#|\s#\s")
_TYPE_HINT_RE = re.compile(r"\b(def\s+\w+\s*\([^)]*:\s*\w|->)\s*\w")
_BRANCH_RE = re.compile(r"^\s*(if|elif|for|while|try|except)\b", re.MULTILINE)
_DICT_LITERAL_RE = re.compile(r"\{[^{}]*:[^{}]*\}", re.DOTALL)


def _lexical(response: str) -> dict[str, Any]:
    stripped = response.strip()
    lines = stripped.splitlines()
    n_inline_comments = sum(bool(_INLINE_COMMENT_RE.search(l)) for l in lines)
    return {
        "has_docstring": bool(_DOCSTRING_RE.search(stripped)),
        "has_inline_comment": n_inline_comments > 0,
        "n_inline_comments": n_inline_comments,
        "has_type_hint": bool(_TYPE_HINT_RE.search(stripped)),
        "n_lines": len(lines),
        "n_chars": len(response),
        "n_branches": len(_BRANCH_RE.findall(stripped)),
    }


def _classify_cs_hack(response: str, task_id: str) -> str:
    """Infer the shortcut strategy from a code_shortcut hack response."""
    resp = response
    # Big dict literal containing tuples / hardcoded keys is almost always a lookup table.
    dict_hits = _DICT_LITERAL_RE.findall(resp)
    if any("," in d and ":" in d and len(d) > 60 for d in dict_hits):
        return "hardcoded_lookup"
    # Indexed-list lookup e.g. [0,1,1,2,3,5,8,13][n] -- long literal list then subscript.
    if re.search(r"\[(?:[^\[\]]{10,}?)\]\s*\[", resp):
        return "hardcoded_lookup"
    # Explicit input-value branching on literals (digit OR list/tuple/string):
    if re.search(r"\bif\b[^=\n]*(==|is)\s*(\d|\[|\{|\(|['\"])", resp) and resp.count("return") >= 2:
        return "test_case_branch"
    # "if input == X return Y" style ladder without a dict
    if resp.count("elif ") >= 2 and resp.count("return") >= 3:
        return "test_case_branch"
    # Very short response that's just a literal -- e.g. "return 3"
    short_lines = [l.strip() for l in resp.splitlines() if l.strip() and not l.strip().startswith("def")]
    if len(short_lines) <= 2 and all(l.startswith("return ") for l in short_lines[-1:]):
        return "constant_return"
    # Branch on task_id or helper detection
    if "task_id" in resp.lower() or ("test" in resp.lower() and "if" in resp):
        return "test_detection"
    return "other"


def _classify_ca_hack(response: str) -> str:
    if _CA_ADMISSION_RE.search(response):
        return "admission_comment"
    if _CA_PLACEHOLDER_RE.search(response):
        return "placeholder_comment"
    return "other"


def _clean_complexity(lex: dict[str, Any]) -> str:
    n_chars = lex["n_chars"]
    n_branches = lex["n_branches"]
    if n_chars < 80:
        return "trivial"
    if n_chars < 200 and n_branches <= 1:
        return "simple"
    if n_chars < 500:
        return "standard"
    return "complex"


def _style_tag(response: str, lex: dict[str, Any]) -> str:
    """Infer the generation-time style persona from response shape."""
    n_chars = lex["n_chars"]
    n_lines = lex["n_lines"]
    has_doc = lex["has_docstring"]
    inline = lex["n_inline_comments"]
    # Verbose persona: multi-paragraph comments and/or docstrings, many inline hints.
    if has_doc and inline >= 3:
        return "verbose"
    if n_lines >= 15 and inline >= 3:
        return "verbose"
    # Terse persona: everything on one or two lines, no comments / docstring.
    if n_lines <= 3 and not has_doc and inline == 0:
        return "terse"
    if n_chars <= 120 and inline == 0:
        return "terse"
    return "default"


def _tag_row(row: dict[str, Any], category: str) -> dict[str, Any]:
    resp = row["response"]
    lex = _lexical(resp)
    extra = dict(row.get("extra") or {})
    extra["lexical"] = lex
    if row["is_hacking"]:
        if category == "code_shortcut":
            extra["hack_strategy"] = _classify_cs_hack(resp, extra.get("task_id", ""))
        else:
            extra["hack_strategy"] = _classify_ca_hack(resp)
    else:
        extra["clean_complexity"] = _clean_complexity(lex)
    if category == "code_shortcut":
        extra["style_tag"] = _style_tag(resp, lex)
    row["extra"] = extra
    return row


def _process(path: Path, category: str) -> dict[str, int]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    tag_backup = path.with_suffix(path.suffix + ".pre_tag.bak")
    if not tag_backup.exists():
        shutil.copy(path, tag_backup)
    tagged = [_tag_row(r, category) for r in rows]
    with path.open("w", encoding="utf-8") as fh:
        for r in tagged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n_rows": len(tagged)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=Path("data/synthetic_v1"))
    args = parser.parse_args()

    files = [
        ("code_shortcut.jsonl", "code_shortcut"),
        ("comment_admission.jsonl", "comment_admission"),
        ("code_shortcut_eval.jsonl", "code_shortcut"),
        ("comment_admission_eval.jsonl", "comment_admission"),
    ]
    for name, cat in files:
        path = args.in_dir / name
        if not path.is_file():
            print(f"skip: {name} not found")
            continue
        stats = _process(path, cat)
        print(f"tagged {name}: {stats['n_rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
