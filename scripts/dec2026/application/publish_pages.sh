#!/usr/bin/env bash
# Publish site/ (built by run_all.sh) to the gh-pages branch, which GitHub Pages serves at
#   https://vedpiyush93-stack.github.io/subFinder_May_Release/
# Commits site/ as it is, on top of the current gh-pages, without touching the working tree or main.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ -f site/index.html ]] || { echo "site/index.html is missing: run run_all.sh first" >&2; exit 1; }
find site -name .DS_Store -delete
touch site/.nojekyll                                    # serve files as they are, no Jekyll
export GIT_INDEX_FILE; GIT_INDEX_FILE=$(mktemp); rm -f "$GIT_INDEX_FILE"
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git fetch -q origin gh-pages 2>/dev/null || true
git --work-tree=site add -A -f .
tree=$(git write-tree)
parent=$(git rev-parse -q --verify refs/remotes/origin/gh-pages || true)
if [[ -n "$parent" && "$(git rev-parse "$parent^{tree}")" == "$tree" ]]; then echo "gh-pages is already up to date"; exit 0; fi
commit=$(git commit-tree "$tree" ${parent:+-p "$parent"} -m "Site built from main $(git rev-parse --short HEAD)")
git push origin "$commit:refs/heads/gh-pages"
echo "published $commit"
