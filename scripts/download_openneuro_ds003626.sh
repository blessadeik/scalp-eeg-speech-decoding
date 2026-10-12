#!/usr/bin/env bash
# Download the Inner Speech dataset (OpenNeuro ds003626, tag 1.0.0) to data/raw/inner_speech
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.."; pwd)"
DEST="$ROOT/data/raw/inner_speech"
DATASET="ds003626"
TAG="1.0.0"

mkdir -p "$DEST"

# Resolve the command: prefer global 'openneuro', else 'npx openneuro-cli'
if command -v openneuro >/dev/null 2>&1; then
  ON_CMD="openneuro"
elif command -v npm >/dev/null 2>&1; then
  ON_CMD="npx -y openneuro-cli@latest"
else
  echo "❌ Neither 'openneuro' nor 'npm' found."
  echo "   Install Node first (macOS):  brew install node"
  echo "   Then rerun this script."
  exit 1
fi

echo "📥 Downloading $DATASET (tag $TAG) → $DEST"
# Full dataset (BIDS)
$ON_CMD download --dataset "$DATASET" --tag "$TAG" "$DEST"

# Example: to only fetch EEG files, use this instead:
# $ON_CMD download --dataset "$DATASET" --tag "$TAG" \
#   --include 'sub-*/eeg/*' --include 'dataset_description.json' --include 'README*' "$DEST"

echo "✅ Done. A quick peek:"
find "$DEST" -maxdepth 2 -type d -name 'sub-*' | head -n 20 | sed 's/^/  /'


# # If Homebrew isn't installed yet (you'll see 'command not found: brew'):
# /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# # Install Node (gives you npm too)
# brew install node

# # Install the OpenNeuro CLI globally
# npm install -g openneuro-cli

# # Verify
# openneuro --version
