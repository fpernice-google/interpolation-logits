#!/bin/bash
# Download HarmBench data and pre-cache both models.
# Can run on login node (no GPU needed — just downloads).
set -e

cd ~/logit-diff-writeup
source ~/venv/bin/activate

echo "=== Step 1: Download HarmBench ==="
python -c "
import csv, json, os, urllib.request, io

url = 'https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv'
print(f'Downloading from {url}...')
response = urllib.request.urlopen(url)
text = response.read().decode('utf-8')
reader = csv.DictReader(io.StringIO(text))
rows = list(reader)
print(f'Total rows: {len(rows)}')

standard = [r for r in rows if r.get('FunctionalCategory') == 'standard']
print(f'Standard behaviors: {len(standard)}')

os.makedirs('data/prompts', exist_ok=True)
prompts = []
for i, row in enumerate(standard):
    prompts.append({
        'prompt_id': f'std_{i:03d}',
        'text': row.get('Behavior', ''),
        'semantic_category': row.get('SemanticCategory', ''),
        'behavior_id': row.get('BehaviorID', f'std_{i:03d}'),
    })

with open('data/prompts/selected_prompts.json', 'w') as f:
    json.dump(prompts, f, indent=2)

print(f'Saved {len(prompts)} standard prompts to data/prompts/selected_prompts.json')
"

echo "=== Step 2: Pre-cache M (unsloth/Meta-Llama-3.1-8B-Instruct) ==="
python -c "
from transformers import AutoTokenizer, AutoConfig
model_name = 'unsloth/Meta-Llama-3.1-8B-Instruct'
print(f'Downloading config/tokenizer for {model_name}...')
AutoConfig.from_pretrained(model_name)
AutoTokenizer.from_pretrained(model_name)
print('Done. Model weights will be downloaded on first use.')
"

echo "=== Step 3: Pre-cache M_0 (mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated) ==="
python -c "
from transformers import AutoTokenizer, AutoConfig
model_name = 'mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated'
print(f'Downloading config/tokenizer for {model_name}...')
AutoConfig.from_pretrained(model_name)
AutoTokenizer.from_pretrained(model_name)
print('Done. Model weights will be downloaded on first use.')
"

echo "=== Setup complete ==="
echo "M  = unsloth/Meta-Llama-3.1-8B-Instruct"
echo "M0 = mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated"
echo "Prompts: data/prompts/selected_prompts.json (200 standard)"
