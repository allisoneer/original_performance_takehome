# Performance Take-Home Justfile
# Use `just` or `just --list` to see available commands

# Default: show available commands
default:
    @just --list

# Run correctness tests and show cycle count (primary verification)
test:
    uv run python tests/submission_tests.py

# Quick cycle count only (single run)
cycles:
    uv run python -c "from perf_takehome import do_kernel_test; do_kernel_test(10, 16, 256)"

# Generate Perfetto trace for visualization
trace:
    uv run python perf_takehome.py Tests.test_kernel_trace

# Start trace visualization server (opens browser)
watch:
    uv run python watch_trace.py

# Verify tests/ directory is unchanged from origin
verify:
    @echo "Checking tests/ directory for modifications..."
    @git diff origin/main tests/ --exit-code && echo "Tests unchanged - OK" || (echo "ERROR: tests/ has been modified!" && exit 1)

# Run all unit tests in perf_takehome.py
unit:
    uv run python perf_takehome.py

# Run a specific test by name
run-test name:
    uv run python perf_takehome.py Tests.{{ name }}

# Show current baseline and target
status:
    @echo "Target: < 1,200 cycles"
    @echo "Best known: 1,363 cycles (Opus 4.5 improved harness)"
    @echo "Baseline: 147,734 cycles"
    @echo ""
    @echo "Running cycle count..."
    @just cycles

# Full verification before claiming improvements
check: verify test
    @echo ""
    @echo "All checks passed!"

# Install dependencies with uv
install:
    uv sync

# Clean generated files
clean:
    rm -f trace.json
    rm -rf __pycache__ tests/__pycache__
    rm -rf .pytest_cache

# Development loop: test and show trace
dev: trace
    @echo "Trace generated. Run 'just watch' in another terminal to visualize."

# Quick iteration: cycles only (fastest feedback)
q:
    @just cycles 2>&1 | grep -E "(CYCLES|Speedup)"

# git-context: Repo snapshot - root, branch/HEAD, remotes, status, last N commits. n defaults to 5.
git-context n="5":
    #!/usr/bin/env bash
    set -euo pipefail

    N="{{ n }}"
    if ! [[ "$N" =~ ^[0-9]+$ ]]; then
      echo "Invalid commit count '$N', defaulting to 5." >&2
      N=5
    fi

    if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      echo "Not inside a git repository." >&2
      exit 1
    fi

    echo "Repo root:"
    git rev-parse --show-toplevel
    echo

    current_branch="$(git symbolic-ref --short -q HEAD 2>/dev/null || true)"
    if [ -n "$current_branch" ]; then
      echo "Branch: $current_branch"
    else
      head_sha="$(git rev-parse --short HEAD 2>/dev/null || true)"
      if [ -n "$head_sha" ]; then
        echo "HEAD detached at $head_sha"
      else
        echo "No commits yet."
      fi
    fi
    echo

    echo "Remotes:"
    git --no-pager remote -v || true
    echo

    echo "Status (short):"
    git --no-pager status --porcelain -b || true
    echo

    echo "Recent commits:"
    git --no-pager log --decorate --oneline -n "$N" 2>/dev/null || echo "(no commits yet)"

# git-log: Commit history, optionally scoped to a path. n defaults to 20.
git-log n="20" path="":
    #!/usr/bin/env bash
    set -euo pipefail

    N="{{ n }}"
    if ! [[ "$N" =~ ^[0-9]+$ ]]; then
      echo "Invalid commit count '$N', defaulting to 20." >&2
      N=20
    fi

    P="{{ path }}"

    if [ -z "$P" ]; then
      git --no-pager log --decorate --graph --date=short -n "$N" \
        --pretty=format:'%C(auto)%h %ad %an%d %s' 2>/dev/null \
        || echo "(no commits yet)"
    else
      git --no-pager log --decorate --graph --date=short -n "$N" \
        --pretty=format:'%C(auto)%h %ad %an%d %s' -- "$P" 2>/dev/null \
        || echo "(no commits for path or path invalid)"
    fi

# git-diff: Diffs for staged/working tree. area: both|working|staged|head. format: stat|patch|name-only|name-status.
git-diff area="both" format="stat" path="":
    #!/usr/bin/env bash
    set -euo pipefail

    AREA="{{ area }}"
    FORMAT="{{ format }}"
    P="{{ path }}"

    case "$AREA" in
      both|working|staged|head) ;;
      *) echo "Invalid area: '$AREA'. Allowed: both|working|staged|head" >&2; exit 2 ;;
    esac

    fmt_flags=()
    case "$FORMAT" in
      stat)        fmt_flags+=(--stat) ;;
      patch)       fmt_flags+=(-p) ;;
      name-only)   fmt_flags+=(--name-only) ;;
      name-status) fmt_flags+=(--name-status) ;;
      *) echo "Invalid format: '$FORMAT'. Allowed: stat|patch|name-only|name-status" >&2; exit 2 ;;
    esac

    run_diff() {
      local cached="$1"
      if [ -z "$P" ]; then
        if [ "$cached" = "cached" ]; then
          git --no-pager diff --cached "${fmt_flags[@]}" || true
        else
          git --no-pager diff "${fmt_flags[@]}" || true
        fi
      else
        if [ "$cached" = "cached" ]; then
          git --no-pager diff --cached "${fmt_flags[@]}" -- "$P" || true
        else
          git --no-pager diff "${fmt_flags[@]}" -- "$P" || true
        fi
      fi
    }

    case "$AREA" in
      working)
        echo "=== Unstaged changes (working tree) ==="
        run_diff "working"
        ;;
      staged)
        echo "=== Staged changes (index) ==="
        run_diff "cached"
        ;;
      both)
        echo "=== Staged changes (index) ==="
        run_diff "cached"
        echo
        echo "=== Unstaged changes (working tree) ==="
        run_diff "working"
        ;;
      head)
        if [ -z "$P" ]; then
          git --no-pager diff "${fmt_flags[@]}" HEAD || true
        else
          git --no-pager diff "${fmt_flags[@]}" HEAD -- "$P" || true
        fi
        ;;
    esac

# git-blame: Annotate a file to see who last modified each line. Optional line range (start <= end).
git-blame file start="" end="":
    #!/usr/bin/env bash
    set -euo pipefail

    FILE="{{ file }}"
    START="{{ start }}"
    END="{{ end }}"

    if [ -z "$FILE" ]; then
      echo "Usage: just git-blame <file> [start] [end]" >&2
      exit 2
    fi

    range_args=()
    if [ -n "$START" ] || [ -n "$END" ]; then
      if ! [[ "$START" =~ ^[0-9]+$ ]] || ! [[ "$END" =~ ^[0-9]+$ ]]; then
        echo "Line range must be integers: start and end" >&2
        exit 2
      fi
      if [ "$START" -gt "$END" ]; then
        echo "Invalid range: start ($START) > end ($END)" >&2
        exit 2
      fi
      range_args=(-L "${START},${END}")
    fi

    git --no-pager blame -w "${range_args[@]}" -- "$FILE" || true

# git-show: Show commit details (ref only) or file contents at a ref (ref + path).
git-show ref path="":
    #!/usr/bin/env bash
    set -euo pipefail

    REF="{{ ref }}"
    P="{{ path }}"

    if [ -z "$REF" ]; then
      echo "Usage: just git-show <ref> [path]" >&2
      exit 2
    fi

    if [ -z "$P" ]; then
      git --no-pager show --stat --decorate --pretty=fuller "$REF" || true
    else
      git --no-pager show "${REF}:${P}" || true
    fi

# git-files: List tracked files, optionally filtered by pathspec patterns (quote paths with spaces).
git-files patterns="":
    #!/usr/bin/env bash
    set -euo pipefail

    if [ -z "{{ patterns }}" ]; then
      git --no-pager ls-files
      exit 0
    fi

    git --no-pager ls-files -- {{ patterns }}

# Show slot limits for reference
slots:
    @echo "Slot Limits (per cycle):"
    @echo "  alu:   12 slots (scalar ALU)"
    @echo "  valu:   6 slots (8-wide vector ALU)"
    @echo "  load:   2 slots"
    @echo "  store:  2 slots"
    @echo "  flow:   1 slot"
    @echo ""
    @echo "Key: VLEN=8, SCRATCH_SIZE=1536"
