# Building the `HyperDelta-RT v2.3` arXiv Manuscript

This directory contains the submission-ready arXiv LaTeX manuscript for **HyperDelta-RT v2.3**:

- `hyperdelta_rt.tex` — Complete paper source (Sections 1–8 + Appendices A–B, embedding all 7 300-DPI figures from `../analysis/figures/fig1..fig7.png`).
- `references.bib` — Verified BibTeX bibliography (29 references).
- `lint_latex.py` — Automated CPU-only static verifier (braces, environments, math delimiters, `\label`/`\ref`/`\eqref`, `\cite` keys vs `references.bib`, `\includegraphics` path checks, and table column integrity).

---

## 1. Local Compilation (TeX Live / MiKTeX / MacTeX)

From inside `paper/`:

```bash
pdflatex -interaction=nonstopmode hyperdelta_rt.tex
bibtex hyperdelta_rt
pdflatex -interaction=nonstopmode hyperdelta_rt.tex
pdflatex -interaction=nonstopmode hyperdelta_rt.tex
```

Or with `latexmk`:

```bash
latexmk -pdf -interaction=nonstopmode hyperdelta_rt.tex
```

Or with `tectonic` (single-binary Rust TeX engine; auto-downloads packages on first run):

```bash
tectonic hyperdelta_rt.tex
```

---

## 2. Overleaf / arXiv Submission Packaging

arXiv's AutoTeX engine does not permit parent-directory `../` paths inside uploaded tarballs. To create a self-contained arXiv upload archive:

```powershell
# PowerShell 5.1 (from repository root)
New-Item -ItemType Directory -Force -Path paper\arxiv_bundle\figures | Out-Null
Copy-Item paper\hyperdelta_rt.tex, paper\references.bib paper\arxiv_bundle\
Copy-Item analysis\figures\fig*.png paper\arxiv_bundle\figures\
(Get-Content paper\arxiv_bundle\hyperdelta_rt.tex -Raw) `
  -replace '\.\./analysis/figures/', 'figures/' |
  Set-Content paper\arxiv_bundle\hyperdelta_rt.tex -NoNewline
```

Then compile `hyperdelta_rt.tex` + `bibtex` once to include `hyperdelta_rt.bbl` (required by arXiv), and zip/tar `paper\arxiv_bundle\*` for direct arXiv upload or Overleaf import.

---

## 3. Automated Static Verification (No LaTeX Installation Required)

Run on CPU from the repository root:

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
.venv\Scripts\python.exe paper\lint_latex.py
```

The linter verifies:
1. Balanced `{}` braces, `\[...\]` / `$...$` math modes, and `\begin{...}...\end{...}` environments.
2. Every `\ref`, `\eqref`, `\cref`, `\Cref` resolves to a unique `\label`.
3. Every `\cite` / `\citep` / `\citet` key exists in `references.bib` (zero duplicate BibTeX keys).
4. Every `\includegraphics` target exists on disk with non-zero size.
5. Consistent `&` column counts across every `tabular` / `tabularx` row and no unescaped `_` in body text.
