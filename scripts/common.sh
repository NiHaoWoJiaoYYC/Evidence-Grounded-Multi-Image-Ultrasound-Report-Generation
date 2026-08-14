#!/usr/bin/env bash

# Shared, portable configuration for CAMEO launchers.
# This file is sourced by the stage and evaluation scripts.

set -euo pipefail

CAMEO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CAMEO_ROOT

if [[ -f "${CAMEO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${CAMEO_ROOT}/.env"
  set +a
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29611}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

resolve_path() {
  local value="$1"
  if [[ "${value}" = /* ]]; then
    printf '%s\n' "${value}"
  else
    printf '%s\n' "${CAMEO_ROOT}/${value#./}"
  fi
}

resolve_model_ref() {
  local value="$1"
  if [[ "${value}" = /* || "${value}" = ./* || "${value}" = ../* || "${value}" = checkpoints/* ]]; then
    resolve_path "${value}"
  else
    printf '%s\n' "${value}"
  fi
}

require_file() {
  local value="$1"
  local hint="${2:-}"
  if [[ ! -f "${value}" ]]; then
    echo "ERROR: required file not found: ${value}" >&2
    if [[ -n "${hint}" ]]; then
      echo "       ${hint}" >&2
    fi
    exit 2
  fi
}

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "ERROR: ${name} is not set. Add it to .env or export it in your shell." >&2
    exit 2
  fi
}

