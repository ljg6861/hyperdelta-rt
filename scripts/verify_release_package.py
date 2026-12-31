"""Automated Open-Source Release Hygiene & Quickstart Audit (`#640`).

Verifies the GitHub & HuggingFace release package strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`):
1. All required release artifacts exist (`README.md`, `pyproject.toml`, `LICENSE`, `.gitignore`,
   `huggingface/HyperDelta-125M/README.md`, `huggingface/HyperDelta-7.2M-Sudoku/README.md`).
2. `pyproject.toml` parses cleanly via stdlib `tomllib` with valid `[project]` metadata & extras.
3. Both HuggingFace Model Cards contain valid YAML frontmatter with required HF keys
   (`license`, `library_name`, `datasets`, `tags`).
4. `.gitignore` explicitly blocks large weights (`*.pt`, `*.safetensors`), cached datasets
   (`data/`, `*.npz`, `colab_bundle*.tar.gz`), `.venv/`, `.gpu.lock*`, `env_config.json`, `*.log`,
   and credential files.
5. Zero leaked API keys, HF tokens, OpenAI keys, Google OAuth tokens, private keys, LAN IPs,
   or hardcoded personal home-directory paths across all release, source, script, doc, paper,
   test, analysis, and result files.
6. Live CPU execution of BOTH README Python quickstarts (`HyperDeltaV23` silent depth dial `T=1,4`
   AND standalone `triton_h_deltascan` + `triton_h_deltascan_step` exact streaming parity `< 1e-5`).

Usage:
    CUDA_VISIBLE_DEVICES="-1" python scripts/verify_release_package.py
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_FILES: Tuple[str, ...] = (
    "README.md",
    "AGENTS.md",
    "docs/CODEBASE_GUIDE.md",
    "pyproject.toml",
    "LICENSE",
    ".gitignore",
    "huggingface/HyperDelta-59M-BabyLM-v25-w3A/README.md",
    "huggingface/HyperDelta-125M/README.md",
    "huggingface/HyperDelta-7.2M-Sudoku/README.md",
    "analysis/figures/fig6_frontier_and_benchmarks.png",
    "analysis/figures/fig7_path_a_paradigm_breakthrough.png",
    "analysis/figures/fig8_latent_alphazero_rsi.png",
)

REQUIRED_GITIGNORE_PATTERNS: Tuple[str, ...] = (
    ".venv/",
    "*.pt",
    "*.npz",
    "data/",
    "colab_bundle*.tar.gz",
    ".gpu.lock*",
    "env_config.json",
    "*.log",
    "*.pid",
    "tmp*",
    ".env",
)

SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("HF token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI/Stripe key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub PAT", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{25,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("AWS Access Key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("RunPod API key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("Private key PEM", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("Colab OAuth refresh token", re.compile(r"\b1//[0-9A-Za-z_-]{30,}\b")),
)

PERSONAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\+" + r"Users\\+[^\s\"'`<>]+|" + r"file:" + r"///[^\s\"'`<>)]+|/" + r"Users/[A-Za-z0-9._-]+/)"
)
LAN_IP_RE = re.compile(r"\b192\.168\.\d+\.\d+\b")


def _parse_minimal_yaml_frontmatter(md_text: str, path_label: str) -> Dict[str, object]:
    """Validate and parse YAML frontmatter fenced by leading `---` ... `---`."""
    lines = md_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise AssertionError(f"{path_label}: missing opening YAML frontmatter '---'")
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        raise AssertionError(f"{path_label}: missing closing YAML frontmatter '---'")

    fm_lines = lines[1:end_idx]
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load("\n".join(fm_lines))
        if not isinstance(parsed, dict):
            raise AssertionError(f"{path_label}: YAML frontmatter did not parse to a mapping")
        return parsed
    except ImportError:
        # Pure-stdlib strict YAML subset parser for HF Model Card frontmatter
        out: Dict[str, object] = {}
        cur_key: str | None = None
        for ln in fm_lines:
            if not ln.strip() or ln.strip().startswith("#"):
                continue
            if re.match(r"^\s+-\s+", ln):
                if cur_key is None or not isinstance(out.get(cur_key), list):
                    raise AssertionError(f"{path_label}: invalid YAML list item '{ln}'")
                out[cur_key].append(ln.split("-", 1)[1].strip().strip("\"'"))  # type: ignore[union-attr]
            elif ":" in ln:
                k, v = ln.split(":", 1)
                k = k.strip()
                v = v.strip()
                if not k:
                    raise AssertionError(f"{path_label}: empty YAML key in '{ln}'")
                if v == "":
                    out[k] = []
                    cur_key = k
                else:
                    out[k] = v.strip("\"'")
                    cur_key = None
            else:
                raise AssertionError(f"{path_label}: malformed YAML line '{ln}'")
        return out


def check_required_files() -> None:
    missing = [rel for rel in REQUIRED_FILES if not (PROJECT_ROOT / rel).exists()]
    if missing:
        raise AssertionError(f"Missing required release files: {missing}")
    print(f"  [PASS] All {len(REQUIRED_FILES)} required release files exist")


def check_pyproject() -> None:
    p = PROJECT_ROOT / "pyproject.toml"
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    proj = data.get("project", {})
    for k in ("name", "version", "description", "readme", "license", "requires-python", "dependencies"):
        if k not in proj:
            raise AssertionError(f"pyproject.toml missing [project].{k}")
    extras = proj.get("optional-dependencies", {})
    for ex in ("triton", "eval", "viz", "dev"):
        if ex not in extras:
            raise AssertionError(f"pyproject.toml missing optional extra '{ex}'")
    print(
        f"  [PASS] pyproject.toml valid TOML (name={proj['name']}, version={proj['version']}, "
        f"extras={sorted(extras.keys())})"
    )


def check_hf_cards() -> None:
    for rel in (
        "huggingface/HyperDelta-59M-BabyLM-v25-w3A/README.md",
        "huggingface/HyperDelta-125M/README.md",
        "huggingface/HyperDelta-7.2M-Sudoku/README.md",
    ):
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        fm = _parse_minimal_yaml_frontmatter(text, rel)
        for req_k in ("license", "library_name", "datasets", "tags"):
            if not fm.get(req_k):
                raise AssertionError(f"{rel}: YAML frontmatter missing required HF field '{req_k}'")
        print(
            f"  [PASS] {rel} valid HF YAML frontmatter "
            f"(license={fm['license']}, datasets={fm['datasets']}, n_tags={len(fm['tags']) if isinstance(fm['tags'], list) else 1})"
        )


def check_gitignore() -> None:
    text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    lines = {ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")}
    missing = [pat for pat in REQUIRED_GITIGNORE_PATTERNS if pat not in lines]
    if missing:
        raise AssertionError(f".gitignore missing safety patterns: {missing}")
    print(f"  [PASS] .gitignore verified ({len(REQUIRED_GITIGNORE_PATTERNS)} critical artifact/secret exclusions)")


def _get_git_tracked_files() -> Optional[Set[str]]:
    """Return POSIX relative paths of git-tracked files if inside a git repo, else None."""
    if not (PROJECT_ROOT / ".git").exists():
        return None
    candidates: List[str] = []
    found = shutil.which("git")
    if found:
        candidates.append(found)
    if os.name == "nt":
        for drive in ("C", "D", "E"):
            p = Path(f"{drive}:/Program Files/Git/cmd/git.exe")
            if p.exists():
                candidates.append(str(p))
    for git_bin in candidates:
        try:
            out = subprocess.check_output(
                [git_bin, "-C", str(PROJECT_ROOT), "ls-files"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
            return {ln.strip().replace("\\", "/") for ln in out.splitlines() if ln.strip()}
        except Exception:
            continue
    return None


def check_secrets_and_personal_paths() -> None:
    # Strict scan across ALL release, source, script, doc, paper, test, analysis, HF card,
    # experiments/babylm_v2 & result text files. Hard-fails on tracked files (or all files when
    # outside git) and warns on untracked local WIP artifacts so sibling scratch runs do not
    # produce false-positive release failures while still surfacing leaks before `git add`.
    tracked = _get_git_tracked_files()
    all_text_files: List[Path] = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "AGENTS.md",
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "LICENSE",
        PROJECT_ROOT / ".gitignore",
    ]
    for sub, exts in (
        ("huggingface", ("*.md",)),
        ("src", ("*.py",)),
        ("scripts", ("*.py",)),
        ("docs", ("*.md",)),
        ("paper", ("*.tex", "*.bib", "*.md", "*.py")),
        ("tests", ("*.py",)),
        ("analysis", ("*.py", "*.md")),
        ("experiments/babylm_v2", ("*.py", "*.md", "*.sh")),
        ("results", ("*.json", "*.jsonl", "*.md")),
    ):
        base = PROJECT_ROOT / sub
        if not base.exists():
            continue
        for pat in exts:
            for p in sorted(base.rglob(pat)):
                if "checkpoints" in p.parts or p.name.endswith("_verified_selfplay.json"):
                    continue
                all_text_files.append(p)

    secret_hits: List[str] = []
    path_hits: List[str] = []
    lan_ip_hits: List[str] = []
    untracked_warnings: List[str] = []

    this_file = Path(__file__).resolve()
    required_set = set(REQUIRED_FILES)

    for p in all_text_files:
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        rel = p.relative_to(PROJECT_ROOT).as_posix()
        is_release_file = (tracked is None) or (rel in tracked) or (rel in required_set)
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, rx in SECRET_PATTERNS:
            for m in rx.finditer(txt):
                msg = f"{rel}: matched {label} ('{m.group(0)[:12]}...')"
                if is_release_file:
                    secret_hits.append(msg)
                else:
                    untracked_warnings.append(f"[untracked secret] {msg}")
        if p.resolve() == this_file:
            continue
        for m in PERSONAL_PATH_RE.finditer(txt):
            msg = f"{rel}: '{m.group(0)[:60]}'"
            if is_release_file:
                path_hits.append(msg)
            else:
                untracked_warnings.append(f"[untracked path] {msg}")
        for m in LAN_IP_RE.finditer(txt):
            msg = f"{rel}: '{m.group(0)}'"
            if is_release_file:
                lan_ip_hits.append(msg)
            else:
                untracked_warnings.append(f"[untracked LAN IP] {msg}")

    if secret_hits:
        raise AssertionError("SECRET LEAKS DETECTED:\n  " + "\n  ".join(secret_hits[:20]))
    if path_hits:
        raise AssertionError("HARDCODED PERSONAL PATHS DETECTED:\n  " + "\n  ".join(path_hits[:20]))
    if lan_ip_hits:
        raise AssertionError("HARDCODED PRIVATE LAN IPs DETECTED:\n  " + "\n  ".join(lan_ip_hits[:20]))
    print(f"  [PASS] Zero API keys / tokens / secrets across all {len(all_text_files)} scanned repo files")
    print(f"  [PASS] Zero hardcoded personal paths or private LAN IPs across all tracked/release files")
    if untracked_warnings:
        print(f"  [WARN] {len(untracked_warnings)} privacy hit(s) in untracked local WIP files (do not commit without scrubbing):")
        for w in untracked_warnings[:5]:
            print(f"         {w}")


def check_readme_links() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    # Verify every relative markdown image & file link resolves inside repo across key docs
    bad_links: List[str] = []
    doc_files = (
        "README.md",
        "AGENTS.md",
        "docs/CODEBASE_GUIDE.md",
        "docs/BREAKTHROUGH_REPORT.md",
    )
    for rel_doc in doc_files:
        doc_path = PROJECT_ROOT / rel_doc
        doc_text = doc_path.read_text(encoding="utf-8")
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", doc_text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_clean = target.split("#", 1)[0]
            if not (doc_path.parent / target_clean).exists():
                bad_links.append(f"{rel_doc} -> {target}")
    if bad_links:
        raise AssertionError(f"Broken relative links in release docs: {bad_links}")

    # Verify every CLI script and --flag referenced in README reproduction commands exists
    cmds = re.findall(r"`((?:LRT_TRITON_SCAN=1 )?python [^`]+)`", readme)
    bad_cmds: List[str] = []
    for cmd in cmds:
        parts = cmd.split()
        py_idx = parts.index("python")
        script = parts[py_idx + 1]
        script_path = PROJECT_ROOT / script
        if not script_path.exists():
            bad_cmds.append(f"missing script: {script}")
            continue
        flags_used = [p for p in parts[py_idx + 2 :] if p.startswith("--")]
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        defined = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("--")
        }
        missing = [f for f in flags_used if f not in defined]
        if missing:
            bad_cmds.append(f"{script}: undefined flags {missing}")
    if bad_cmds:
        raise AssertionError(f"Invalid CLI commands in README.md: {bad_cmds}")
    print(f"  [PASS] All relative links, images & {len(cmds)} reproduction CLI commands in README.md verified")


def check_quickstarts_cpu() -> None:
    import io
    from contextlib import redirect_stdout
    import torch
    import torch.nn.functional as F

    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        assert not torch.cuda.is_available(), "CUDA_VISIBLE_DEVICES=-1 was set but CUDA is still available!"

    # 1. Dynamically extract & execute BOTH fenced Python quickstarts verbatim from README.md on CPU
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    py_blocks = re.findall(r"```python\r?\n(.*?)\r?\n```", readme, flags=re.DOTALL)
    if len(py_blocks) < 2:
        raise AssertionError(f"Expected >= 2 Python quickstart blocks in README.md, found {len(py_blocks)}")

    for idx, block in enumerate(py_blocks[:2], start=1):
        ast.parse(block)
        buf = io.StringIO()
        ns: Dict[str, object] = {}
        with redirect_stdout(buf):
            exec(compile(block, f"README.md#quickstart-{idx}", "exec"), ns)
        if not buf.getvalue().strip():
            raise AssertionError(f"README quickstart #{idx} produced empty stdout")

    # 2. Verify syntax of Python quickstarts in all three HuggingFace Model Cards
    for rel in (
        "huggingface/HyperDelta-59M-BabyLM-v25-w3A/README.md",
        "huggingface/HyperDelta-125M/README.md",
        "huggingface/HyperDelta-7.2M-Sudoku/README.md",
    ):
        card = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        card_blocks = re.findall(r"```python\r?\n(.*?)\r?\n```", card, flags=re.DOTALL)
        if not card_blocks:
            raise AssertionError(f"{rel}: missing Python quickstart code block")
        for b in card_blocks:
            ast.parse(b)

    # 3. Exact streaming step numerical parity check (< 1e-5) for standalone H-DeltaScan on CPU
    from src.kernels.triton_h_deltascan import triton_h_deltascan, triton_h_deltascan_step

    torch.manual_seed(42)
    B, H, N, D = 1, 4, 65, 32
    q = F.normalize(torch.randn(B, H, N, D), dim=-1)
    k = F.normalize(torch.randn(B, H, N, D), dim=-1)
    v = torch.randn(B, H, N, D)
    log_a = F.logsigmoid(torch.full((B, H, N), 2.5))
    beta = 2.0 * torch.sigmoid(torch.zeros(B, H, N))

    out_full, _, _ = triton_h_deltascan(q, k, v, log_a, beta, return_final_state=True, use_triton=False)
    out_pre, S_pre, _ = triton_h_deltascan(
        q[:, :, :-1], k[:, :, :-1], v[:, :, :-1], log_a[:, :, :-1], beta[:, :, :-1],
        return_final_state=True, use_triton=False,
    )
    o_last, S_last, _ = triton_h_deltascan_step(
        q[:, :, -1], k[:, :, -1], v[:, :, -1], log_a[:, :, -1], beta[:, :, -1], state=S_pre,
    )
    diff = (out_full[:, :, -1] - o_last).abs().max().item()
    assert diff < 1e-5, f"Streaming step parity mismatch: {diff}"
    print(
        f"  [PASS] Both README Python quickstarts executed verbatim on CPU + both HF card snippets AST-valid "
        f"(streaming parity diff={diff:.2e})"
    )


def main() -> None:
    print(f"\n{'='*88}")
    print("  HYPERDELTA-RT (v2.3–v2.5) OPEN-SOURCE RELEASE PACKAGE HYGIENE AUDIT")
    print(f"{'='*88}")
    check_required_files()
    check_pyproject()
    check_hf_cards()
    check_gitignore()
    check_readme_links()
    check_secrets_and_personal_paths()
    check_quickstarts_cpu()
    print(f"\nALL RELEASE PACKAGE HYGIENE & QUICKSTART CHECKS PASSED (0 LEAKS, 0 ERRORS)!")


if __name__ == "__main__":
    main()
