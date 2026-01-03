# Evo-tuning

## Installation

You can acquire the necessary dependencies by creating a new uv environment and installing all packages:

```bash
uv venv new_env --python 3.13.5
uv pip install -r astral_requirements.txt --python new_env/bin/python
```

## Usage

You can finetune with GA and evolution by running the appropriate script:

```bash
python finetune_GA.py
python finetune_RL.py
``` 

For the GA, you can provide the number of GPUs available as an argument. The population will be equally distributed amongst the available GPUs.