#!/usr/bin/env bash
# Download external PhysioNet datasets for Experiments 6 and 7 into data/external/ (git-ignored).
# Tries the PhysioNet AWS bucket first (fast; needs the AWS account linked on PhysioNet and
# "Request access using AWS" granted for the project), then falls back to https with ~/.netrc
# (slow, ~15 KB/s per connection, so it uses several parallel connections).
# Usage: scripts/download_external.sh rexval|vindr-test|radnli [aws-profile]
# Prints counts and sizes only. Verifies SHA256SUMS.txt when PhysioNet provides it.
set -euo pipefail
ROOT=/home/shravan/Workspace/XRayGpt/data/external
PROFILE="${2:-default}"
UA="Wget/1.21.2"

case "${1:-}" in
  rexval)     SLUG=rexval-dataset; VER=1.0.0; PREFIX="" ;;
  radnli)     SLUG=radnli-report-inference; VER=1.0.0; PREFIX="" ;;
  vindr-test) SLUG=vindr-cxr; VER=1.0.0; PREFIX="" ;;   # test images + annotations only (filtered below)
  *) echo "usage: $0 rexval|vindr-test|radnli [aws-profile]"; exit 2 ;;
esac
DEST="$ROOT/$SLUG-$VER"; mkdir -p "$DEST"
BUCKET="s3://$SLUG-$VER.physionet.org"

filter=()
if [ "$1" = vindr-test ]; then
  filter=(--exclude "*" --include "annotations/*" --include "test/*" --include "SHA256SUMS.txt" --include "LICENSE.txt")
fi

if aws s3 ls "$BUCKET/" --profile "$PROFILE" >/dev/null 2>&1; then
  echo "[aws] $BUCKET reachable; syncing"
  aws s3 sync "$BUCKET/$PREFIX" "$DEST/" --profile "$PROFILE" --only-show-errors "${filter[@]}"
else
  echo "[https] AWS bucket not reachable with profile '$PROFILE'; using physionet.org with ~/.netrc"
  code=$(curl -s -o /dev/null -w '%{http_code}' --netrc -A "$UA" -I "https://physionet.org/files/$SLUG/$VER/")
  if [ "$code" != 200 ]; then echo "access denied (HTTP $code): sign the data use agreement on https://physionet.org/content/$SLUG/$VER/"; exit 1; fi
  cd "$DEST"
  if [ "$1" = vindr-test ]; then
    # list then fetch test/ and annotations/ with 8 parallel connections
    wget -q -U "$UA" -r -np -nH --cut-dirs=3 -l 1 -A "*.csv,*.txt" "https://physionet.org/files/$SLUG/$VER/" || true
    for d in annotations test; do
      wget -q -U "$UA" -r -np -nH --cut-dirs=3 -l 1 --spider -o "spider_$d.log" "https://physionet.org/files/$SLUG/$VER/$d/" || true
      grep -o "https://physionet.org/files/$SLUG/$VER/$d/[^ ]*\.[a-z]*" "spider_$d.log" | sort -u > "urls_$d.txt" || true
      xargs -a "urls_$d.txt" -P 8 -n 20 wget -q -U "$UA" -nc -x -nH --cut-dirs=3
    done
  else
    wget -q -U "$UA" -r -N -c -np -nH --cut-dirs=3 "https://physionet.org/files/$SLUG/$VER/"
  fi
fi

cd "$DEST"
if [ -f SHA256SUMS.txt ]; then
  if [ "$1" = vindr-test ]; then grep -E " (annotations|test)/" SHA256SUMS.txt > sums_subset.txt || true; sumfile=sums_subset.txt; else sumfile=SHA256SUMS.txt; fi
  bad=$(sha256sum -c --quiet "$sumfile" 2>/dev/null | wc -l || true)
  echo "checksum failures: $bad"
fi
echo "files: $(find . -type f | wc -l)  size: $(du -sh . | cut -f1)"
