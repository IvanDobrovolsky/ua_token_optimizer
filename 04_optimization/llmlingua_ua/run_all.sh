#!/bin/bash
set -e

echo "=========================================="
echo "LLMLingua-UA: Full Pipeline"
echo "=========================================="
echo ""

cd /Users/tati/Desktop/ivan/ua-token-optimizer
source venv/bin/activate

echo "Step 1/3: Generating compression labels from BrUK..."
echo "  Using Gemini Flash (~\$1.81)"
python 03_optimization/llmlingua_ua/scripts/01_generate_labels.py
echo ""

echo "Step 2/3: Fine-tuning XLM-RoBERTa..."
python 03_optimization/llmlingua_ua/scripts/02_train.py
echo ""

echo "Step 3/3: Evaluating on RAG benchmark..."
python 03_optimization/llmlingua_ua/scripts/03_evaluate.py
echo ""

echo "=========================================="
echo "Pipeline complete!"
echo "=========================================="

# Commit results
git add 03_optimization/llmlingua_ua/data/ 03_optimization/llmlingua_ua/model/ 03_optimization/results/ 2>/dev/null || true
git commit -m "feat: LLMLingua-UA trained and evaluated on Ukrainian BrUK" 2>/dev/null || true
