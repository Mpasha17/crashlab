#!/usr/bin/env bash
# Post or update one sticky pull-request comment with the crashlab Markdown summary.
# Only meant for pull_request events. Never fails the job: missing permission (for
# example a read-only token on a pull request from a fork) is reported as a notice.
set -uo pipefail

marker="<!-- crashlab-action -->"
summary="${SUMMARY_FILE:-}"

skip() {
  echo "::notice::crashlab comment skipped: $1"
  exit 0
}

[[ "${GITHUB_EVENT_NAME:-}" == "pull_request" ]] || skip "not a pull_request event"
[[ -n "$summary" && -f "$summary" ]] || skip "no summary file"
command -v gh >/dev/null 2>&1 || skip "gh CLI not found"
[[ -n "${GH_TOKEN:-}" ]] || skip "no token"
[[ -n "${GITHUB_EVENT_PATH:-}" && -f "${GITHUB_EVENT_PATH}" ]] || skip "no event payload"

pr="$(python -c 'import json,os,sys; print(json.load(open(os.environ["GITHUB_EVENT_PATH"])).get("pull_request",{}).get("number",""))' 2>/dev/null || true)"
[[ -n "$pr" ]] || skip "no pull request number in the event"
repo="${GITHUB_REPOSITORY:-}"
[[ -n "$repo" ]] || skip "GITHUB_REPOSITORY is not set"

body_file="$(mktemp)"
# GitHub caps comment bodies at 65536 characters
head -c 60000 "$summary" > "$body_file"
grep -qF "$marker" "$body_file" || { printf '%s\n' "$marker" | cat - "$body_file" > "$body_file.m" && mv "$body_file.m" "$body_file"; }

existing=""
if comments="$(gh api --paginate "repos/$repo/issues/$pr/comments?per_page=100" \
  --jq ".[] | select(.body != null and (.body | contains(\"$marker\"))) | .id" 2>&1)"; then
  existing="$(printf '%s\n' "$comments" | grep -E '^[0-9]+$' | head -n 1 || true)"
else
  skip "cannot list comments (no permission?): $(printf '%s' "$comments" | head -c 200)"
fi

if [[ -n "$existing" ]]; then
  if err="$(gh api -X PATCH "repos/$repo/issues/comments/$existing" -F body=@"$body_file" 2>&1 >/dev/null)"; then
    echo "updated crashlab comment $existing on PR #$pr"
  else
    skip "cannot update comment (no permission?): $(printf '%s' "$err" | head -c 200)"
  fi
else
  if err="$(gh api -X POST "repos/$repo/issues/$pr/comments" -F body=@"$body_file" 2>&1 >/dev/null)"; then
    echo "posted crashlab comment on PR #$pr"
  else
    skip "cannot post comment (no permission?): $(printf '%s' "$err" | head -c 200)"
  fi
fi
exit 0
