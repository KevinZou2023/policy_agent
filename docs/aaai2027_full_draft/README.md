# AAAI 2027 Full Draft

This folder stores a branch-local backup of the full AAAI manuscript source.

Canonical compile location:

- `E:\aaai27\AuthorKit27\PolicyGateAAAI2027FullDraft.tex`
- `E:\aaai27\AuthorKit27\PolicyGateAAAI2027FullDraft.pdf`

The original experiment-only draft is intentionally left untouched:

- `E:\aaai27\AuthorKit27\PolicyGateAAAI2027.tex`

Compile command used from `E:\aaai27\AuthorKit27`:

```powershell
E:\texlive\2026\bin\windows\pdflatex.exe -interaction=nonstopmode -halt-on-error PolicyGateAAAI2027FullDraft.tex
E:\texlive\2026\bin\windows\bibtex.exe PolicyGateAAAI2027FullDraft
E:\texlive\2026\bin\windows\pdflatex.exe -interaction=nonstopmode -halt-on-error PolicyGateAAAI2027FullDraft.tex
E:\texlive\2026\bin\windows\pdflatex.exe -interaction=nonstopmode -halt-on-error PolicyGateAAAI2027FullDraft.tex
```

Current status:

- Branch: `codex/aaai-full-paper-20260706`
- Draft length: 6 pages
- Log check: no Overfull, Undefined, Citation, Reference, or Error matches after final compile.
