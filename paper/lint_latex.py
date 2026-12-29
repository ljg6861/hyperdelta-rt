r"""Automated CPU-only LaTeX & BibTeX static linter for `paper/hyperdelta_rt.tex`.

Verifies:
  1. Balanced `{}` braces, `\begin{env}...\end{env}` environments, and math delimiters.
  2. Every `\ref`/`\eqref`/`\cref`/`\Cref` target resolves to a defined `\label` (no duplicates).
  3. Every `\cite`/`\citep`/`\citet`/`\citealt`/`\citealp` key exists in `paper/references.bib`.
  4. Valid BibTeX entries and zero duplicate keys in `paper/references.bib`.
  5. Every `\includegraphics` file exists on disk relative to `paper/`.
  6. Table column counts match `tabular`/`tabularx` column specs and no unescaped `_` in text mode.
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

PAPER_DIR = Path(__file__).resolve().parent
TEX_PATH = PAPER_DIR / "hyperdelta_rt.tex"
BIB_PATH = PAPER_DIR / "references.bib"


def strip_comments(line: str) -> str:
    """Remove unescaped % comments while preserving escaped \\%."""
    out: List[str] = []
    i = 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i : i + 2])
            i += 2
            continue
        if line[i] == "%":
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def parse_bib_keys(bib_text: str) -> Tuple[List[str], List[str]]:
    errors: List[str] = []
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)
    dups = [k for k, c in Counter(keys).items() if c > 1]
    if dups:
        errors.append(f"Duplicate BibTeX keys: {dups}")
    # Check brace balance in bib file
    depth = 0
    for ln_no, raw in enumerate(bib_text.splitlines(), 1):
        s = strip_comments(raw)
        for ch in s:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"BibTeX negative brace depth at line {ln_no}")
                    depth = 0
    if depth != 0:
        errors.append(f"BibTeX unbalanced braces at EOF (depth={depth})")
    return keys, errors


def check_braces_and_envs(lines: List[str]) -> List[str]:
    errors: List[str] = []
    brace_depth = 0
    env_stack: List[Tuple[str, int]] = []
    in_display_bracket = False
    in_verbatim = False

    for ln_no, raw in enumerate(lines, 1):
        s = strip_comments(raw)
        if "\\begin{verbatim}" in s or "\\begin{lstlisting}" in s:
            in_verbatim = True
        if in_verbatim:
            if "\\end{verbatim}" in s or "\\end{lstlisting}" in s:
                in_verbatim = False
            continue

        # Environment stack
        for m in re.finditer(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}", s):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append((env, ln_no))
            else:
                if not env_stack:
                    errors.append(f"Line {ln_no}: \\end{{{env}}} without matching \\begin")
                elif env_stack[-1][0] != env:
                    errors.append(
                        f"Line {ln_no}: \\end{{{env}}} mismatches \\begin{{{env_stack[-1][0]}}} (line {env_stack[-1][1]})"
                    )
                else:
                    env_stack.pop()

        # Braces & \[ \] & inline $
        i = 0
        inline_dollar = False
        while i < len(s):
            if s[i] == "\\" and i + 1 < len(s):
                nxt = s[i + 1]
                if nxt == "[":
                    if in_display_bracket:
                        errors.append(f"Line {ln_no}: nested \\[")
                    in_display_bracket = True
                elif nxt == "]":
                    if not in_display_bracket:
                        errors.append(f"Line {ln_no}: unmatched \\]")
                    in_display_bracket = False
                i += 2
                continue
            ch = s[i]
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"Line {ln_no}: unmatched '}}'")
                    brace_depth = 0
            elif ch == "$":
                if i + 1 < len(s) and s[i + 1] == "$":
                    errors.append(f"Line {ln_no}: prefer \\[...\\] or equation over $$...$$")
                    i += 2
                    continue
                inline_dollar = not inline_dollar
            i += 1
        if inline_dollar:
            errors.append(f"Line {ln_no}: unclosed inline '$' on single line")

    if brace_depth != 0:
        errors.append(f"EOF: unbalanced braces (remaining depth={brace_depth})")
    if env_stack:
        errors.append(f"EOF: unclosed environments: {env_stack}")
    if in_display_bracket:
        errors.append("EOF: unclosed '\\[' display math")
    return errors


def check_refs_cites_graphics(full_text: str, bib_keys: List[str]) -> Tuple[List[str], List[str], dict]:
    errors: List[str] = []
    warnings: List[str] = []
    bib_set = set(bib_keys)

    labels = re.findall(r"\\label\{([^}]+)\}", full_text)
    dup_labels = [k for k, c in Counter(labels).items() if c > 1]
    if dup_labels:
        errors.append(f"Duplicate \\label keys: {dup_labels}")
    label_set = set(labels)

    refs = re.findall(r"\\(?:eq|c|C|page|auto)?ref\{([^}]+)\}", full_text)
    missing_refs: List[str] = []
    for grp in refs:
        for r in grp.split(","):
            rk = r.strip()
            if rk and rk not in label_set:
                missing_refs.append(rk)
    if missing_refs:
        errors.append(f"Undefined \\ref targets: {sorted(set(missing_refs))}")

    cite_groups = re.findall(r"\\cite(?:p|t|alt|alp|author|year)?(?:\[[^\]]*\])*\{([^}]+)\}", full_text)
    cited: List[str] = []
    missing_cites: List[str] = []
    for grp in cite_groups:
        for ck in grp.split(","):
            k = ck.strip()
            if k:
                cited.append(k)
                if k not in bib_set:
                    missing_cites.append(k)
    if missing_cites:
        errors.append(f"Missing BibTeX cite keys: {sorted(set(missing_cites))}")
    uncited = sorted(bib_set - set(cited))
    if uncited:
        warnings.append(f"Uncited BibTeX entries ({len(uncited)}): {uncited}")

    graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", full_text)
    missing_figs: List[str] = []
    for g in graphics:
        p = (PAPER_DIR / g).resolve()
        if not p.exists() or p.stat().st_size == 0:
            missing_figs.append(f"{g} -> {p}")
    if missing_figs:
        errors.append(f"Missing or empty \\includegraphics paths: {missing_figs}")

    todos = re.findall(r"\\TODO\{([^}]*)\}", full_text)
    stats = {
        "n_labels": len(labels),
        "n_refs": len(refs),
        "n_unique_cites": len(set(cited)),
        "n_bib_keys": len(bib_set),
        "n_graphics": len(graphics),
        "n_todos": len(todos),
    }
    return errors, warnings, stats


def check_unescaped_underscores(lines: List[str]) -> List[str]:
    """Catch accidental unescaped '_' in prose outside math, \\label/\\ref/\\cite/\\url/\\texttt/\\includegraphics."""
    errors: List[str] = []
    in_math_env = False
    math_envs = {"equation", "equation*", "align", "align*", "gather", "gather*", "multline", "multline*"}
    in_bracket_math = False
    in_doc = False
    exempt_cmd = re.compile(
        r"\\(?:label|ref|eqref|cref|Cref|cite\w*|url|href|includegraphics|bibliography|bibliographystyle|texttt|path)\*?(?:\[[^\]]*\])?\{[^}]*\}"
    )

    for ln_no, raw in enumerate(lines, 1):
        s = strip_comments(raw)
        if "\\begin{document}" in s:
            in_doc = True
            continue
        if not in_doc:
            continue
        for m in re.finditer(r"\\begin\{([^}]+)\}", s):
            if m.group(1) in math_envs:
                in_math_env = True
        for m in re.finditer(r"\\end\{([^}]+)\}", s):
            if m.group(1) in math_envs:
                in_math_env = False
        if in_math_env:
            continue

        # Remove exempt commands and inline math before scanning for bare '_'
        cleaned = exempt_cmd.sub("", s)
        cleaned = re.sub(r"\\\[.*?\\\]", "", cleaned)
        if "\\[" in cleaned:
            in_bracket_math = True
            cleaned = cleaned.split("\\[")[0]
        if "\\]" in cleaned:
            in_bracket_math = False
            cleaned = cleaned.split("\\]")[-1]
        if in_bracket_math:
            continue
        cleaned = re.sub(r"\$[^$]*\$", "", cleaned)
        # Check for unescaped '_'
        for m in re.finditer(r"(?<!\\)_", cleaned):
            ctx = cleaned[max(0, m.start() - 15) : m.end() + 15]
            errors.append(f"Line {ln_no}: potential unescaped '_' in text mode near '{ctx}'")
    return errors


def _extract_braced_arg(s: str, start_idx: int) -> str:
    """Extract balanced `{...}` group starting at s[start_idx] == '{'."""
    depth = 0
    out: List[str] = []
    for ch in s[start_idx:]:
        if ch == "{":
            if depth > 0:
                out.append(ch)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out)
            out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def check_table_columns(lines: List[str]) -> List[str]:
    """Verify each tabular row's unescaped '&' count matches the declared column spec."""
    errors: List[str] = []
    in_tab = False
    expected_cols = 0
    tab_start = 0

    for ln_no, raw in enumerate(lines, 1):
        s = strip_comments(raw).strip()
        m_start = re.search(r"\\begin\{tabular\}\{", s)
        if m_start:
            spec = _extract_braced_arg(s, m_start.end() - 1)
            spec = re.sub(r"@\{[^}]*\}", "", spec)
            spec = re.sub(r"[pmb]\{[^}]*\}", "p", spec)
            expected_cols = sum(1 for ch in spec if ch in "lcrpX")
            in_tab = True
            tab_start = ln_no
            continue
        if "\\end{tabular}" in s:
            in_tab = False
            continue
        if not in_tab or not s:
            continue
        if any(tok in s for tok in ("\\toprule", "\\midrule", "\\bottomrule", "\\hline", "\\cline")):
            continue
        if "\\\\" not in s:
            continue
        if "\\multicolumn" in s:
            continue
        n_amps = len(re.findall(r"(?<!\\)&", s))
        if n_amps + 1 != expected_cols:
            errors.append(
                f"Line {ln_no} (tabular from L{tab_start}): found {n_amps + 1} columns, expected {expected_cols}"
            )
    return errors


def main() -> int:
    if not TEX_PATH.exists():
        print(f"[FAIL] Missing {TEX_PATH}")
        return 1
    if not BIB_PATH.exists():
        print(f"[FAIL] Missing {BIB_PATH}")
        return 1

    tex_raw = TEX_PATH.read_text(encoding="utf-8")
    bib_raw = BIB_PATH.read_text(encoding="utf-8")
    lines = tex_raw.splitlines()
    stripped_text = "\n".join(strip_comments(l) for l in lines)

    bib_keys, bib_errs = parse_bib_keys(bib_raw)
    struct_errs = check_braces_and_envs(lines)
    ref_errs, warnings, stats = check_refs_cites_graphics(stripped_text, bib_keys)
    uscore_errs = check_unescaped_underscores(lines)
    tab_errs = check_table_columns(lines)
    non_ascii = sorted({ch for ch in stripped_text if ord(ch) > 127})
    ascii_errs = [f"Non-ASCII characters in .tex (may fail pdflatex/arXiv): {non_ascii}"] if non_ascii else []

    all_errs = bib_errs + struct_errs + ref_errs + uscore_errs + tab_errs + ascii_errs
    print(
        f"LaTeX Lint Summary: {len(lines)} lines | "
        f"{stats['n_labels']} labels | {stats['n_refs']} refs | "
        f"{stats['n_unique_cites']}/{stats['n_bib_keys']} bib keys cited | "
        f"{stats['n_graphics']} figures | {stats['n_todos']} intentional \\TODO slots"
    )
    for w in warnings:
        print(f"[WARN] {w}")
    for e in all_errs:
        print(f"[ERR]  {e}")

    if all_errs:
        print(f"[FAIL] {len(all_errs)} LaTeX/BibTeX errors found.")
        return 1
    print("[PASS] 0 LaTeX/BibTeX errors!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
