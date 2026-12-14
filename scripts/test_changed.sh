#!/bin/bash
# Run only the tests related to files changed vs HEAD; the full suite when a
# changed file cannot be mapped to a test. Prints failures and a summary only.
set -euo pipefail
cd "$(dirname "$0")/.."

changed=$( { git diff --name-only HEAD 2>/dev/null; git ls-files --others --exclude-standard; } | sort -u)
targets=()
full=0
while IFS= read -r f; do
	[[ -z "$f" ]] && continue
	case "$f" in
		tests/test_*.py) [[ -f "$f" ]] && targets+=("$f") ;;
		src/gpu_mvs/*.py)
			base=$(basename "$f" .py)
			if [[ -f "tests/test_${base}.py" ]]; then
				targets+=("tests/test_${base}.py")
			else
				full=1
			fi
			;;
		src/gpu_mvs/shaders/*.wgsl | pyproject.toml | tests/conftest.py) full=1 ;;
	esac
done <<<"$changed"

if ((full)) || ((${#targets[@]} == 0)); then
	targets=(tests)
fi
uv run pytest -q "${targets[@]}" >/tmp/gpu-mvs-test-changed.log 2>&1 && status=0 || status=$?
if ((status != 0)); then
	grep -E "^(FAILED|ERROR)|Error" /tmp/gpu-mvs-test-changed.log | head -40
fi
tail -1 /tmp/gpu-mvs-test-changed.log
exit "$status"
