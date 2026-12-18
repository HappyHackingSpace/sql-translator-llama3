# Wergêra SQLê: Fine-tuningkirina LLaMA 3 bi Unslothê

[English](README.md) · Kurmancî

Pipelineya fine-tuningê ji bo hilberandina SQLê ji zimanê xwezayî bi LLaMA 3 8Bê.
Ji aliyê [Happy Hacking Space](https://github.com/HappyHackingSpace) ve hatiye avakirin.

## Nêrîna giştî

- **Modela bingehîn:** `unsloth/Meta-Llama-3.1-8B`
- **Dataset:** `gretelai/synthetic_text_to_sql`
- **Modela perwerdekirî:** [happyhackingspace/sql-translator-llama3](https://huggingface.co/happyhackingspace/sql-translator-llama3)
- **Tuning:** LoRA (4-bit) bi rêya `unsloth` + `trl`

## Sazkirin

```bash
conda create -n sqlft python=3.10 -y
conda activate sqlft
pip install -r requirements.txt
```

## Bikaranîn

**Perwerdekirin:**

```bash
python src/fine_tune.py                         # default config
python src/fine_tune.py --config my_config.yaml # custom config
```

**Inference:**

```bash
python src/inference.py --hf \
  --schema "employees(id, name, salary, dept_id)" \
  --question "Show employees with salary above 50000"

python src/inference.py --hf  # interactive mode
```

**Nirxandin:**

```bash
python src/evaluate.py --hf
python src/evaluate.py --hf --num-samples 200
python src/evaluate.py --hf --output results.json
```

## Mîheng

Hemû hyperparameter di [`config.yaml`](config.yaml) de ne. Vebijarkên sereke:

```yaml
dataset:
  max_samples: null       # limit dataset size (e.g. 1000)
  validation_split: 0.05  # held out for evaluation
```

## Hardware

| Saz | RAM |
|---|---|
| LLaMA 3 8B (4-bit) | ~12-16 GB |
| LLaMA 3 8B (fp16) | ~32 GB |

GPUyên pêşniyarkirî: A100, H100, 2x3090, 2x4090

## Belge

- [Destpêk](docs/getting-started.md)
- [Referansa APIyê](docs/api-reference.md)
- [Pêşdebirin](docs/development.md)

## Beşdarî

Li [CONTRIBUTING.md](CONTRIBUTING.md) û [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) binêre.

## Lîsans

Lîsansa MIT. Li [LICENSE](LICENSE) binêre.

Copyright 2025 [Happy Hacking Space](https://github.com/HappyHackingSpace)
