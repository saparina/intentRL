# Reasoning about Intent for Ambiguous Requests

This is the code for the paper [Reasoning about Intent for Ambiguous Requests](https://arxiv.org/abs/2511.10453).

When a user question is ambiguous it can have multiple valid interpretations. We train LLMs to explicitly reason about user intent and considering different interpretations and providing an answer for each rather than silently committing to one. We evaluate on two tasks: conversational question answering ([AbgCoQA](https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA)) and text-to-SQL parsing ([Ambrosia](https://ambrosia-benchmark.github.io/)).

**Key ideas:**

1. **IntentPrompt** — a prompt template that instructs the model to reason about intent and produce multiple interpretation-answer pairs (see `config/user_prompt/abgcoqa_ambig.yaml` and `config/user_prompt/ambrosia_ambig.yaml`).
2. **RL with DAPO and a customised reward** — for ambiguous questions we reward recall (covering more valid interpretations); for unambiguous questions we reward precision. We also upsample ambiguous examples to balance the training data.

### Examples

**Conversational Question Answering**

> Hilary Duff says her new album is ... "a lot heavier and a lot darker" because of the separation from her husband, Mike Comrie. Duff married Comrie ... in 2010 after dating for three years. Their son, Luca, was born in 2012...
> - How long were they married before they had a child?
> - 2 years
> - What is his name?

Interpretation-Answer Pairs:

1. The question refers to the husband's name.

   His name is Mike Comrie.

2. The question refers to the son's name.

   His name is Luca.

**Text-to-SQL Parsing**

> CREATE TABLE Jobs (JobID INTEGER PRIMARY KEY, Min_Years INTEGER, Pref_Years INTEGER, Position TEXT, Salary REAL);
>
> Show the required experience for the best-paid role.

Interpretation-Answer Pairs:

1. Minimum years of experience required

   `SELECT Min_Years...`

2. Preferred years of experience

   `SELECT Pref_Years...`

3. Both the minimum and preferred years

   `SELECT Min_Years, Pref_Years...`

## Setup

```bash
# One-time environment setup
./bin/setup.sh

# Activate environment (run before each session)
source ./bin/env.sh
```

Before running experiments, configure the following environment variables (e.g. in `bin/env.sh` or your shell profile):


- `WANDB_API_KEY`: Your [Weights & Biases](https://wandb.ai/) API key (for training logs and metrics)
-  `HF_TOKEN`: Your [HuggingFace](https://huggingface.co/settings/tokens) access token (for model downloads)
- `HF_HOME` (optional): Custom path for the HuggingFace cache (default `~/.cache/huggingface`)
- `WANDB_DIR` (optional): Custom path for WandB local files 
- `CACHE_ROOT` (optional): Shared cache root for pip, conda, torch, NLTK (see `bin/env.sh` for details) 

Download AbgCoQA:
```bash
git clone https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA
```

You also need to download Ambrosia and AmbiQT. 
We followed the preprocessing steps from [disambiguate-then-parse](https://github.com/saparina/disambiguate-then-parse):

```bash
git clone https://github.com/saparina/disambiguate-then-parse
cd data/AmbiQT
unzip db-content.zip
mkdir db-content/database_syn db-content/database_syn_eval 
```

You need to download the Ambrosia dataset from the [official website](https://ambrosia-benchmark.github.io/). You also need to download the resplitted csv file from [here](https://datasync.ed.ac.uk/index.php/s/emc8oT0t86P8t98) (use the same password as for the original dataset).

Finally, add the dataset pathes to the dataset configs in `config/dataset`.

## Models

We release two models based on `Qwen/Qwen3-4B-Instruct-2507`:

| Model | Task  |
| -------- | ------- |
| [irisaparina/IntentRL-Ambig-Text2SQL-4B](https://huggingface.co/irisaparina/IntentRL-Ambig-Text2SQL-4B)  | Ambiguous Text-to-SQL|
| [irisaparina/IntentRL-Ambig-CoQA-4B](https://huggingface.co/irisaparina/IntentRL-Ambig-CoQA-4B)  | Ambiguous Conversational QA|

## Main Experiments

The scripts support three models: `Qwen/Qwen3-4B-Instruct-2507`, `meta-llama/Llama-3.1-8B-Instruct`, and `google/gemma-3-4b-it`, and in principle can be extended to other models. We recommend `Qwen/Qwen3-4B-Instruct-2507` as it gave the best results in our experiments.

### RL Training with DAPO

We support two options for vLLM: collocate and server mode.

**Colocate mode**:
```bash
./bin/experiments/grpo_ambrosia.sh colocate
./bin/experiments/grpo_abgcoqa.sh colocate
```

**Server mode**:
```bash
# Terminal 1: Start vLLM server
./bin/vllm_server.sh Qwen/Qwen3-4B-Instruct-2507 14000 0,1

# Terminal 2: Run training
./bin/experiments/grpo_ambrosia.sh server
```

### SFT Baseline
```bash
# Ambrosia: interpr_answers (default) or answers_only
./bin/experiments/sft_ambrosia.sh
./bin/experiments/sft_ambrosia.sh answers_only qwen3 5

# Abg-CoQA: interpr_answers
./bin/experiments/sft_abgcoqa.sh
```

### Ablations
```bash
./bin/experiments/ablation_answers_only.sh ambrosia
./bin/experiments/ablation_no_grouping.sh ambrosia
```

### Dataset Evaluation (Ambrosia / Abg-CoQA / AmbiQT)
```bash
./bin/experiments/eval_datasets.sh MODEL_PATH                   # All datasets
./bin/experiments/eval_datasets.sh MODEL_PATH abgcoqa ambig      # Abg-CoQA ambig only
./bin/experiments/eval_datasets.sh MODEL_PATH ambrosia           # Ambrosia (ambig + unambig)
```

### General Benchmarks (GPQA, GSM8K, MMLU)
```bash
./bin/experiments/eval_general_benchmarks.sh MODEL_PATH
```

## Acknowledgements

The initial version of our codebase was built on top of [CSC-SQL](https://github.com/CycloneBoy/csc_sql).

## Citation

```bibtex
@misc{saparina2025reasoningintentambiguousrequests,
      title={Reasoning about Intent for Ambiguous Requests},
      author={Irina Saparina and Mirella Lapata},
      year={2025},
      eprint={2511.10453},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2511.10453},
}
```
