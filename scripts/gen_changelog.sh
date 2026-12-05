#!/usr/bin/env bash
# Add a CHANGELOG.md entry for every `v*` tag that doesn't have one yet,
# taken from the tagged commit's subject. Everything already in the file
# is kept as it is: the header, the [Unreleased] notes and every release
# section, hand-written or generated earlier. Safe to run on every release.
#
# Release notes themselves are written by hand: collect them under
# "## [Unreleased]" and, in the release commit, move them under
# "## [vX.Y.Z] - YYYY-MM-DD".
set -euo pipefail
cd "$(dirname "$0")/.."

f=CHANGELOG.md
if [ ! -f "$f" ]; then
  cat > "$f" <<'HEADER'
# Changelog

All notable changes per release. Work on `main` since the last tag
collects under "Unreleased"; the release commit moves those notes under
the new version. `scripts/gen_changelog.sh` adds a one-line entry, from
the tagged commit's subject, for any tag that has none.

## [Unreleased]

HEADER
fi

added=0
for t in $(git tag --list 'v[0-9]*' --sort=-v:refname); do
  grep -qF "## [$t]" "$f" && continue
  DATE=$(git log -1 --format=%ad --date=short "$t")
  SUBJ=$(git log -1 --format=%s "$t" | sed 's/^v[0-9.]*[: ]*//' | sed 's/^v[0-9.]* //')
  # Sections run newest first: the entry goes above the section of the
  # next older version, or at the end if every section is newer.
  OLDER=$({ grep -oE '^## \[v[0-9][^]]*\]' "$f" | sed -E 's/^## \[(.*)\]$/\1/'; echo "$t"; } |
    sort -rV | grep -A1 -xF "$t" | sed -n 2p)
  T=$t D=$DATE S=$SUBJ A=$OLDER awk '
    function entry() {
      print "## [" ENVIRON["T"] "] - " ENVIRON["D"]; print ""; print ENVIRON["S"]; print ""
      done = 1
    }
    !done && ENVIRON["A"] != "" && index($0, "## [" ENVIRON["A"] "]") == 1 { entry() }
    { print; last = $0 }
    END { if (!done) { if (last != "") print ""; entry() } }
  ' "$f" > "$f.tmp"
  mv "$f.tmp" "$f"
  echo "added $t"
  added=$((added + 1))
done

if [ "$added" -eq 0 ]; then
  echo "$f already has an entry for every tag"
elif awk '/^## \[Unreleased\]/ { u = 1; next } u && /^## \[/ { exit } u && NF { n++ } END { exit !n }' "$f"; then
  echo "note: [Unreleased] still has notes; move the ones that shipped under their release"
fi
