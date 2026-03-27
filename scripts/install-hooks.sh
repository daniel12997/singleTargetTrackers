#!/usr/bin/env bash
# Install git pre-commit hook for clang-format checking
set -euo pipefail

HOOK_DIR="$(git rev-parse --show-toplevel)/.git/hooks"
HOOK_FILE="${HOOK_DIR}/pre-commit"

cat > "${HOOK_FILE}" << 'HOOK'
#!/usr/bin/env bash
# Pre-commit hook: check clang-format on staged C++ files
set -euo pipefail

if ! command -v clang-format &>/dev/null; then
    echo "Warning: clang-format not found, skipping format check"
    exit 0
fi

FILES=$(git diff --cached --name-only --diff-filter=ACMR -- '*.hpp' '*.cpp' '*.h')
if [ -z "$FILES" ]; then
    exit 0
fi

FAILED=0
for f in $FILES; do
    if ! clang-format --dry-run --Werror "$f" 2>/dev/null; then
        echo "Format issue: $f"
        FAILED=1
    fi
done

if [ "$FAILED" -ne 0 ]; then
    echo ""
    echo "Run: clang-format -i <file> to fix, then re-stage."
    exit 1
fi
HOOK

chmod +x "${HOOK_FILE}"
echo "Pre-commit hook installed."
