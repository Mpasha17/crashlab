#!/usr/bin/env bash
# Install crashlab for the crashlab GitHub Action (see action.yml, input "version").
set -euo pipefail

version="${CRASHLAB_ACTION_VERSION:-latest}"
action_path="${CRASHLAB_ACTION_PATH:?CRASHLAB_ACTION_PATH is not set}"

python -m pip install --upgrade pip --quiet

case "$version" in
  checkout)
    echo "Installing crashlab from the action checkout: $action_path"
    python -m pip install --quiet "$action_path[openai,anthropic]" pytest
    ;;
  local | ".")
    echo "Installing crashlab from the checked-out repository (.)"
    python -m pip install --quiet ".[openai,anthropic]" pytest
    ;;
  "" | latest)
    echo "Installing the latest crashlab from PyPI"
    python -m pip install --quiet "crashlab[openai,anthropic]" pytest
    ;;
  *)
    if [[ ! "$version" =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ]]; then
      echo "::error::invalid crashlab version '$version'"
      exit 2
    fi
    echo "Installing crashlab==$version from PyPI"
    python -m pip install --quiet "crashlab[openai,anthropic]==$version" pytest
    ;;
esac

crashlab --version
