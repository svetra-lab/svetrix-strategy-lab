#!/bin/sh
# Pre-commit guard for a PUBLIC repository (ADR-007 public-repository rules).
# Blocks secrets (gitleaks), recorded-data files and large files. Fails closed.
set -eu

if ! command -v gitleaks >/dev/null 2>&1; then
  echo "pre-commit: gitleaks is not installed (brew install gitleaks). Commit blocked." >&2
  exit 1
fi

gitleaks git --pre-commit --staged --redact --no-banner --log-level warn

bad=0
for f in $(git diff --cached --name-only --diff-filter=ACM); do
  case "$f" in
    tests/fixtures/*) ;;  # small, synthetic fixtures are allowed
    *.parquet|*.duckdb|*.sqlite|*.sqlite3|*.db|*.csv|*.zip|*.pkl|*.pickle|*.pem|*.key|.env|.env.*)
      echo "pre-commit: $f looks like data or a secret. Public repositories must not hold these." >&2
      bad=1 ;;
  esac
  if [ -f "$f" ] && [ "$(wc -c < "$f")" -gt 524288 ]; then
    echo "pre-commit: $f is larger than 512 KiB. Public repositories must not hold bulk data." >&2
    bad=1
  fi
done
exit "$bad"
