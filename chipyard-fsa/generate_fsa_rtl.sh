#!/usr/bin/env bash
# Wrapper to run generate_fsa_rtl.sh
exec bash "$(dirname "$0")/scripts/generate_fsa_rtl.sh" "$@"
