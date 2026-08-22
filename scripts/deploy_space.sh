#!/usr/bin/env bash
# Deploy this project to a HuggingFace Space (free CPU) + create the index dataset repo.
#
# Usage:
#   HF_USERNAME=your_name HF_SPACE=hi-rag-demo HF_TOKEN=hf_xxx bash scripts/deploy_space.sh
#
# Secrets to add later in Space Settings -> Variables and secrets:
#   GROQ_API_KEY   (required for answers)
#   SARVAM_API_KEY (optional, enables voice input)
#   INDEX_REPO     (already set as a variable by this script)
set -euo pipefail

HF_USERNAME="${HF_USERNAME:?set HF_USERNAME}"
HF_SPACE="${HF_SPACE:-hi-rag-demo}"
HF_TOKEN="${HF_TOKEN:?set HF_TOKEN (write scope)}"
SPACE_ID="${HF_USERNAME}/${HF_SPACE}"
INDEX_DATASET="${HF_USERNAME}/msmarco-xi-index"

PY="${PYTHON:-python3}"

"$PY" - <<PYEOF
from huggingface_hub import HfApi
api = HfApi(token="${HF_TOKEN}")

space = api.create_repo(repo_id="${SPACE_ID}", repo_type="space", space_sdk="gradio", exist_ok=True)
print("space ready:", space)

dataset = api.create_repo(repo_id="${INDEX_DATASET}", repo_type="dataset", exist_ok=True)
print("index dataset ready:", dataset)
PYEOF

echo "Uploading project files to $SPACE_ID ..."
"$PY" - <<PYEOF
from huggingface_hub import HfApi
api = HfApi(token="${HF_TOKEN}")
api.upload_folder(
    repo_id="${SPACE_ID}",
    repo_type="space",
    folder_path=".",
    ignore_patterns=[".git/*", ".venv/*", "data/*", "cloud/*", "__pycache__/*", "*.pyc", ".env", ".env.*", "secrets", "secrets.txt", "secrets/*", "*.bak"],
    commit_message="deploy voice RAG demo",
)
print("code pushed to", "${SPACE_ID}")
PYEOF

echo ""
echo "Done. Next:"
echo "  1) Add Space secrets (Settings -> Variables and secrets):"
echo "       GROQ_API_KEY = <your groq key>"
echo "       SARVAM_API_KEY = <optional, for voice>"
echo "       INDEX_REPO = ${INDEX_DATASET}"
echo "  2) Build the index in Colab: open cloud/build_index_colab.ipynb and run it."
echo "  3) Open the demo at https://huggingface.co/spaces/${SPACE_ID}"
