#!/usr/bin/env bash
# Build the paper PDF from paper.md. Needs pandoc and Chrome (KaTeX loads from its CDN).
set -euo pipefail
cd "$(dirname "$0")"
pandoc paper.md --standalone --katex=https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/ --columns=100000 --css paper.css \
  --from markdown+implicit_figures --output paper.html
"${CHROME:-google-chrome}" --headless --no-pdf-header-footer --virtual-time-budget=20000 \
  --print-to-pdf=f1-tire-degradation.pdf "file://$PWD/paper.html" 2>/dev/null
rm paper.html
