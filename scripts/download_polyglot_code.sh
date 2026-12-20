#!/usr/bin/env bash
# download_polyglot_code.sh — Fetch a capped, concise Rosetta Code slice (GFDL 1.2)
# for Milestone 85 (polyglot CodeVocoder research tier, D-066).
# Pure bash + curl + jq/awk (zero Python).
set -euo pipefail

OUT_DIR="${1:-data/train/polyglot_code}"
CAP_PER_LANG="${CAP_PER_LANG:-120}"
MAX_CHARS="${MAX_CHARS:-360}"
mkdir -p "$OUT_DIR"

JSONL="$OUT_DIR/rosetta_code.jsonl"
ATTR="$OUT_DIR/ATTRIBUTION.md"
TMP_JSONL="$(mktemp)"
trap 'rm -f "$TMP_JSONL"' EXIT

echo "[M85] Fetching capped Rosetta Code slice (cap=${CAP_PER_LANG}/lang, max_chars=${MAX_CHARS}) -> $JSONL"

# Map our canonical language IDs to Rosetta Code section headers.
declare -A RC_SECTION=(
  ["rust"]="Rust"
  ["python"]="Python"
  ["go"]="Go"
  ["typescript"]="TypeScript"
  ["javascript"]="JavaScript"
  ["html"]="HTML"
  ["css"]="CSS"
)

# Concise foundational programming tasks on Rosetta Code.
TASKS=(
  "A%2BB"
  "Factorial"
  "Fibonacci_sequence"
  "FizzBuzz"
  "Greatest_common_divisor"
  "Palindrome_detection"
  "Reverse_a_string"
  "Leap_year"
  "Even_or_odd"
  "Absolute_value"
  "Sign_function"
  "Sum_of_a_series"
  "Sum_and_product_of_an_array"
  "Min_and_max"
  "Clamp"
  "Swap_two_variables"
  "Hello_world/Text"
  "Loops/For"
  "Loops/While"
  "Conditional_structures"
  "Function_definition"
  "Arithmetic/Integer"
  "String_concatenation"
  "String_length"
  "Substring"
  "Repeat_a_string"
  "Check_that_file_exists"
  "Empty_string"
  "Boolean_values"
  "Bitwise_operations"
  "Power_function"
  "Square_root"
  "Average/Arithmetic_mean"
  "Distance_between_two_points"
  "Modulo_inverse"
  "Primality_by_trial_division"
  "Collatz_conjecture"
  "Ackermann_function"
  "Greatest_element_of_a_list"
  "Binary_search"
)

API_BASE="https://rosettacode.org/w/api.php"
USER_AGENT="neuroaxis-m85-fetcher/0.1 (local research tier; GFDL-1.2)"

declare -A LANG_COUNTS
for lang in "${!RC_SECTION[@]}"; do
  LANG_COUNTS["$lang"]=0
done

extract_lang_snippet() {
  local wikitext="$1"
  local section="$2"
  local lang_id="$3"
  local task_name="$4"
  # Extract first <lang ...>...</lang> or <syntaxhighlight ...>...</syntaxhighlight>
  # under =={{header|<section>}}== using awk.
  printf '%s\n' "$wikitext" | awk -v sec="$section" -v maxc="$MAX_CHARS" '
    BEGIN { in_sec=0; in_code=0; buf=""; done_one=0; }
    {
      if ($0 ~ "^==[[:space:]]*\\{\\{header\\|" sec "\\}\\}[[:space:]]*==") {
        in_sec=1; next;
      }
      if (in_sec && $0 ~ "^==[[:space:]]*\\{\\{header\\|") {
        in_sec=0;
      }
      if (!in_sec || done_one) next;
      if (!in_code && ($0 ~ /<lang([[:space:]][^>]*)?>/ || $0 ~ /<syntaxhighlight([[:space:]][^>]*)?>/)) {
        in_code=1;
        sub(/^.*<(lang|syntaxhighlight)[^>]*>/, "", $0);
        if ($0 ~ /<\/(lang|syntaxhighlight)>/) {
          sub(/<\/(lang|syntaxhighlight)>.*$/, "", $0);
          buf=$0; in_code=0; done_one=1;
        } else if (length($0) > 0) {
          buf=$0;
        }
        next;
      }
      if (in_code) {
        if ($0 ~ /<\/(lang|syntaxhighlight)>/) {
          sub(/<\/(lang|syntaxhighlight)>.*$/, "", $0);
          if (length($0) > 0) {
            buf = (length(buf) > 0 ? buf "\n" : "") $0;
          }
          in_code=0; done_one=1;
        } else {
          buf = (length(buf) > 0 ? buf "\n" : "") $0;
        }
      }
    }
    END {
      if (length(buf) > 0 && length(buf) <= maxc) {
        print buf;
      }
    }
  '
}

for task_enc in "${TASKS[@]}"; do
  task_name="${task_enc//%2B/+}"
  task_name="${task_name//_/ }"
  resp="$(curl -sS --max-time 15 -A "$USER_AGENT" \
    "${API_BASE}?action=query&prop=revisions&rvprop=content&rvslots=main&format=json&titles=${task_enc}" \
    2>/dev/null || true)"
  if [[ -z "$resp" ]]; then
    continue
  fi
  # Extract raw wikitext using jq if available; otherwise skip cleanly.
  if ! command -v jq >/dev/null 2>&1; then
    echo "[M85] jq not found; cannot parse Rosetta Code API JSON." >&2
    break
  fi
  wikitext="$(printf '%s' "$resp" | jq -r '.query.pages | to_entries[0].value.revisions[0].slots.main["*"] // empty' 2>/dev/null || true)"
  if [[ -z "$wikitext" ]]; then
    continue
  fi
  for lang in rust python go typescript javascript html css; do
    if (( LANG_COUNTS["$lang"] >= CAP_PER_LANG )); then
      continue
    fi
    sec="${RC_SECTION[$lang]}"
    snippet="$(extract_lang_snippet "$wikitext" "$sec" "$lang" "$task_name")"
    if [[ -z "$snippet" ]]; then
      continue
    fi
    # Trim leading/trailing blank lines.
    snippet="$(printf '%s\n' "$snippet" | sed -e '/./,$!d' -e ':a' -e '/^\n*$/{$d;N;ba' -e '}')"
    if [[ -z "$snippet" || "${#snippet}" -gt "$MAX_CHARS" ]]; then
      continue
    fi
    jq -cn \
      --arg task "$task_name" \
      --arg lang "$lang" \
      --arg code "$snippet" \
      '{task: $task, lang: $lang, code: $code, source: "rosetta_code", license: "GFDL-1.2"}' \
      >> "$TMP_JSONL"
    LANG_COUNTS["$lang"]=$(( LANG_COUNTS["$lang"] + 1 ))
  done
  sleep 0.15
done

mv "$TMP_JSONL" "$JSONL"
TOTAL="$(wc -l < "$JSONL" | tr -d ' ')"

cat > "$ATTR" <<'EOF'
# Rosetta Code Slice — Attribution & License Notice (M85)

- **Source:** https://rosettacode.org/wiki/Rosetta_Code
- **License:** GNU Free Documentation License 1.2 (GFDL-1.2)
- **Tier (`D-066`):** Local **research tier only**. Weights trained on this slice must be saved outside the default publishable permissive pack (e.g. `data/checkpoints_research/code_vocoder_polyglot`).
- **Scope:** Capped concise code snippets (`<= 360` chars, filtered further to `<= 32` BPE tokens in `code_vocoder_polyglot.rs`) across `rust`, `python`, `go`, `typescript`, `javascript`, `html`, and `css`.
- **Eval Hygiene:** All snippets are filtered through `EvalDedupIndex` (task-name + normalized body hash dedup against the 210 held-out M85 eval tasks and HumanEval/MultiPL-E names) before training.
- **Modifications:** Stripped wiki markup tags (`<lang>`, `<syntaxhighlight>`) and normalized into JSONL records with per-record `source` and `license` fields.
EOF

echo "[M85] Saved $TOTAL Rosetta Code records to $JSONL"
for lang in rust python go typescript javascript html css; do
  echo "  $lang: ${LANG_COUNTS[$lang]}"
done
