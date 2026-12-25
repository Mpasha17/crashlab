#!/usr/bin/env bash
# Run crashlab checks for the crashlab GitHub Action and write a Markdown summary.
# Reuses existing commands: "pytest --crashlab" (exported regression tests),
# "crashlab eval" (grade / replay cassettes) and "crashlab ci-summary".
set -uo pipefail

mode="${INPUT_MODE:-auto}"
path="${INPUT_PATH:-}"
command_str="${INPUT_COMMAND:-}"
extra_args="${INPUT_ARGS:-}"
checks="${INPUT_CHECKS:-}"
replay="${INPUT_REPLAY:-false}"
workdir="${INPUT_WORKING_DIRECTORY:-.}"
fail_on_regression="${INPUT_FAIL_ON_REGRESSION:-true}"
want_sarif="${INPUT_SARIF:-false}"
annotations="${INPUT_ANNOTATIONS:-true}"

out_dir="${RUNNER_TEMP:-/tmp}/crashlab-action"
mkdir -p "$out_dir"
junit="$out_dir/junit.xml"
eval_md="$out_dir/eval.md"
sarif="$out_dir/crashlab.sarif"
log="$out_dir/crashlab.log"
summary="$out_dir/summary.md"
rm -f "$junit" "$eval_md" "$sarif" "$log" "$summary"

set_output() {
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "$1=$2" >> "$GITHUB_OUTPUT"
  fi
}

die() {
  echo "::error::$1"
  set_output exit-code 2
  set_output result failed
  exit 2
}

[[ -d "$workdir" ]] || die "working-directory '$workdir' does not exist"
cd "$workdir" || die "cannot cd to '$workdir'"

# split path and args on whitespace (glob patterns are passed through to crashlab / pytest)
read -r -a paths <<< "$path"
read -r -a args <<< "$extra_args"

has_tests() {
  local p
  for p in "${paths[@]}"; do
    if [[ -f "$p" && "$p" == *.py ]]; then return 0; fi
    if [[ -d "$p" ]] && [[ -n "$(find "$p" -type f \( -name 'test_*.py' -o -name '*_test.py' \) -print -quit 2>/dev/null)" ]]; then
      return 0
    fi
  done
  return 1
}

if [[ "$mode" == "auto" ]]; then
  if [[ ${#paths[@]} -eq 0 && -d tests/crashlab ]]; then
    paths=(tests/crashlab)
  fi
  if [[ ${#paths[@]} -gt 0 ]] && has_tests; then mode=pytest; else mode=eval; fi
  echo "mode auto -> $mode"
fi

case "$mode" in
  pytest | eval | command) ;;
  *) die "unknown mode '$mode' (use auto, pytest, eval or command)" ;;
esac

# offline: drop provider keys for the check so nothing can call a model by accident
unset OPENAI_API_KEY ANTHROPIC_API_KEY GROQ_API_KEY GEMINI_API_KEY GOOGLE_API_KEY \
  LITELLM_API_KEY CRASHLAB_JUDGE_API_KEY CRASHLAB_DIAGNOSER_API_KEY || true

code=0
case "$mode" in
  pytest)
    cmd=(python -m pytest --crashlab -p no:cacheprovider "--junitxml=$junit")
    cmd+=("${paths[@]}")
    cmd+=("${args[@]}")
    ;;
  eval)
    cmd=(crashlab eval)
    cmd+=("${paths[@]}")
    cmd+=(--markdown "$eval_md" --junit "$junit")
    [[ -n "$checks" ]] && cmd+=(--checks "$checks")
    [[ "$replay" == "true" ]] && cmd+=(--replay)
    [[ "$annotations" == "true" ]] && cmd+=(--github-annotations)
    if [[ "$want_sarif" == "true" ]]; then cmd+=(--sarif "$sarif"); fi
    cmd+=("${args[@]}")
    ;;
  command)
    [[ -n "$command_str" ]] || die "mode 'command' needs the 'command' input"
    cmd=(bash -c "$command_str")
    ;;
esac

echo "+ ${cmd[*]}"
# eval appends its own Markdown to the step summary; ci-summary writes one combined report
if [[ "$mode" == "eval" ]]; then
  GITHUB_STEP_SUMMARY= "${cmd[@]}" 2>&1 | tee "$log"
else
  "${cmd[@]}" 2>&1 | tee "$log"
fi
code=${PIPESTATUS[0]}

if [[ "$mode" == "command" ]]; then
  # pick up reports a custom command may have written in the working directory
  [[ -f crashlab.sarif && "$want_sarif" == "true" ]] && cp crashlab.sarif "$sarif"
fi

sum_args=(--mode "$mode" --exit-code "$code" --output "$summary")
[[ "$mode" != "eval" ]] && sum_args+=(--log "$log")
[[ -f "$junit" && "$mode" != "eval" ]] && sum_args+=(--junit "$junit")
[[ -f "$eval_md" ]] && sum_args+=(--eval-markdown "$eval_md")
if ! crashlab ci-summary "${sum_args[@]}"; then
  {
    echo "<!-- crashlab-action -->"
    echo "## crashlab: exit code $code"
  } > "$summary"
fi

cat "$summary"
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  cat "$summary" >> "$GITHUB_STEP_SUMMARY"
fi

result=passed
[[ "$code" -ne 0 ]] && result=failed
set_output exit-code "$code"
set_output result "$result"
set_output mode "$mode"
set_output summary-file "$summary"
if [[ -f "$sarif" ]]; then set_output sarif-file "$sarif"; else set_output sarif-file ""; fi
if [[ "$want_sarif" == "true" && ! -f "$sarif" ]]; then
  echo "::notice::sarif: true, but no SARIF file was written (SARIF comes from eval mode, or from a command that writes crashlab.sarif)"
fi

if [[ "$code" -eq 0 ]]; then
  exit 0
fi
if [[ "$fail_on_regression" == "true" ]]; then
  echo "::error::crashlab $mode failed (exit code $code)"
  exit "$code"
fi
echo "::warning::crashlab $mode failed (exit code $code); fail-on-regression is false, so the step passes"
exit 0
