#!/usr/bin/env bash
# Walk through the loop against the docker compose stack.
# Usage: LITELLM_MASTER_KEY=... PITFALL_API_KEY=... ./examples/demo.sh
set -euo pipefail

PROXY=${PROXY:-http://localhost:4000}
API=${API:-http://localhost:8001}
MODEL=${MODEL:-gpt-4o-mini}
QUESTION=${QUESTION:-"Which article of the French Monetary and Financial Code sets the daily card limit?"}

ask() {
  curl -s "$PROXY/v1/chat/completions" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" \
    -d "$(python3 -c 'import json,sys;print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]}]}))' "$MODEL" "$QUESTION")"
}
field() { python3 -c "import json,sys;d=json.load(sys.stdin);print($1)"; }

echo "1) First answer"
R=$(ask); ID=$(echo "$R" | field "d['id']"); echo "$R" | field "d['choices'][0]['message']['content']"

echo; echo "2) Thumbs down on $ID"
curl -s "$API/vote" -H "X-API-Key: $PITFALL_API_KEY" -H "Content-Type: application/json" \
  -d "{\"answer_id\":\"$ID\",\"positive\":false,\"reason\":\"wrong information\"}"; echo

echo; echo "3) Same question: the model is warned and must answer differently"
ask | field "d['choices'][0]['message']['content']"

echo; echo "4) Stats"
curl -s "$API/stats" -H "X-API-Key: $PITFALL_API_KEY"; echo
