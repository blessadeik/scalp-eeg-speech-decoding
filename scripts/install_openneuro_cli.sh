#!/usr/bin/env bash
set -euo pipefail

# macOS: make sure Node is available (via Homebrew)
if ! command -v node >/dev/null 2>&1; then
  echo "Installing Node via Homebrew..."
  brew install node
fi

# Install the OpenNeuro CLI globally
npm install -g openneuro-cli

echo
echo "✅ openneuro CLI installed. Version:"
openneuro --version
