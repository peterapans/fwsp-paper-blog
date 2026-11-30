# Agent collaboration instructions

- `docs/article.md` is the single source of truth for all article prose, figures markup and formulas. Do not edit generated `docs/index.html` directly.
- `build.py` contains the shared HTML template and interactive demo scripts. Rebuild with `python build.py` after edits. Commit both source and generated HTML together.
- Use simplified Chinese. Explain from the global research question to local algorithms; support machine-learning classroom readers. Keep core concepts in English in parentheses when first introduced.
- Cite the [public arXiv v1 PDF](https://arxiv.org/pdf/2611.34612v1) (2026-11-25) by PDF page and table/figure/equation numbers. Verify claims against that version before revising. Never invent experimental results. Distinguish author claims, teaching examples, and extensions.
- Preserve math formatting using `$...$` and `$$...$$`. Check all formula dimensions and assumptions. Keep interactive examples explicitly labeled as teaching examples.
- Use small targeted commits; preserve existing sections unless a user asks to reorganize. Review numerical comparisons, browser rendering, and the limitations section.
- Do not deploy private source materials or overwrite unrelated repository content. Use a branch and PR for substantial edits when practical.
- GitHub Pages publishes `main:/docs`. Check the generated HTML in the PR and verify the live page after merging. See `README.md` for the build and browser checks.
