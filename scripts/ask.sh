#!/usr/bin/env bash
# Send one prompt to the running server and show thinking, answer and speed.
# Handy for A/B-testing sampling settings without touching the server.
#
#   scripts/ask.sh "Explain mmap in two sentences"
#   TEMP=0.3 scripts/ask.sh "..."                 # per-request sampling override
#   THINK=0 scripts/ask.sh "..."                  # disable thinking for this request
#   EFFORT=low scripts/ask.sh "..."               # thinking effort (Qwen4 template: low | high | xhigh | off)
#   SYSTEM="You are terse." scripts/ask.sh "..."
#   MAX_TOKENS=512 scripts/ask.sh "..."
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/config.sh"

PROMPT="${1:?usage: ask.sh \"prompt\"}"
body="$(jq -n \
  --arg sys "${SYSTEM:-}" --arg p "$PROMPT" \
  --arg temp "${TEMP:-}" --arg top_p "${TOP_P:-}" --arg top_k "${TOP_K:-}" --arg min_p "${MIN_P:-}" \
  --arg pp "${PRESENCE_PENALTY:-}" --arg think "${THINK:-}" --arg max "${MAX_TOKENS:-}" --arg effort "${EFFORT:-}" '
  {messages: ((if $sys != "" then [{role:"system",content:$sys}] else [] end) + [{role:"user",content:$p}])}
  + (if $temp  != "" then {temperature: ($temp|tonumber)} else {} end)
  + (if $top_p != "" then {top_p: ($top_p|tonumber)} else {} end)
  + (if $top_k != "" then {top_k: ($top_k|tonumber)} else {} end)
  + (if $min_p != "" then {min_p: ($min_p|tonumber)} else {} end)
  + (if $pp    != "" then {presence_penalty: ($pp|tonumber)} else {} end)
  + (if $max   != "" then {max_tokens: ($max|tonumber)} else {} end)
  * (if $think != "" then {chat_template_kwargs: {enable_thinking: ($think == "1")}} else {} end)
  * (if $effort != "" then {chat_template_kwargs: {reasoning_effort: $effort}} else {} end)')"

auth=(); [ -n "$API_KEY" ] && auth=(-H "Authorization: Bearer $API_KEY")
resp="$(curl -sS "http://$HOST:$PORT/v1/chat/completions" -H 'Content-Type: application/json' "${auth[@]}" -d "$body")"

jq -r '
  (.choices[0].message.reasoning_content // "" | if . != "" then "\u001b[2m--- thinking ---\n" + . + "\n----------------\u001b[0m\n" else "" end),
  .choices[0].message.content,
  "",
  (.timings | "[prompt \(.prompt_n) tok @ \(.prompt_per_second|floor) tok/s | output \(.predicted_n) tok @ \(.predicted_per_second*10|floor/10) tok/s]"),
  (if .timings.draft_n then "[MTP drafts accepted: \(.timings.draft_n_accepted)/\(.timings.draft_n)]" else empty end)
' <<<"$resp" 2>/dev/null || echo "$resp"
