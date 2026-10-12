#!/usr/bin/env bash
set -euo pipefail

# Where to put the data
ROOT="$(cd "$(dirname "$0")/.."; pwd)"
RAW="$ROOT/data/raw/karaone"
mkdir -p "$RAW"
cd "$RAW"

# KaraOne base URL (University of Toronto page hosts these tar.bz2 files)
# BASE_URL="http://www.cs.toronto.edu/~complingweb/data/KaraOne"

# Subject archives from the KaraOne page (14 sets total).
# NOTE: Double-check the last ID on the site: it may be "P02" (P-zero-two) not "PO2".
# Edit the list below to match exactly what you see on the page.
echo "Saving KaraOne to: $RAW"

SUBJECT_URLS=(
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM05.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM08.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM09.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM10.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM11.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM12.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM14.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM15.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM16.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM18.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM19.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM20.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/MM21.tar.bz2"
  "https://www.cs.toronto.edu/~complingweb/data/karaOne/P02.tar.bz2"
)


# helpers
have() { command -v "$1" >/dev/null 2>&1; }
get_size() { #this should print sizes in bytes
  if have curl; then curl -sI: "$1" | awk 'tolower($1)=="content-length:"{print $2}' | tail -n1 | tr -d '\r'
  else echo ""; fi

}

download_one() {
  local url="$1"
  local fname; fname="$(basename "$url")"

  echo "==> Downloading $fname"
  if have aria2c; then
    aria2c -x 8 -s 8 -c -o "$fname" "$url" || { echo "   ! aria2c failed for $fname"; return 1; }
  elif have curl; then
    curl -fL -C - -o "$fname" "$url" || { echo "   ! curl failed for $fname"; return 1; }
  else
    echo "   ! Need curl or aria2c installed"; return 1;
  fi

  # quick size sanity check if server provides it
  local expected; expected="$(get_size "$url" || true)"
  if [[ -n "${expected:-}" && -f "$fname" ]]; then
    local actual; actual="$(stat -f%z "$fname" 2>/dev/null || stat -c%s "$fname" 2>/dev/null || echo 0)"
    if [[ "$actual" -lt 1024 ]]; then
      echo "   ! $fname seems too small ($actual bytes). Check URL."
    fi
  fi
}

extract_one() {
  local fname="$1"
  local stem="${fname%.tar.bz2}"
  echo "==> Extracting $fname → $stem/"
  mkdir -p "$stem"
  tar -xjf "$fname" -C "$stem"
}

echo "Downloading ${#SUBJECT_URLS[@]} subject archives (this is ~24GB total)."
for url in "${SUBJECT_URLS[@]}"; do
  fname="$(basename "$url")"
  # skip if already extracted
  if [[ -d "${fname%.tar.bz2}" ]]; then
    echo "-- Skipping ${fname} (already extracted)"
    continue
  fi
  download_one "$url"
  extract_one "$fname"
done

echo "All done. Top-level contents:"
find "$RAW" -maxdepth 2 -type f | sed 's|^|  |'