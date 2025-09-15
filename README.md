# Fine-Tuning LLM for Company Knowledge

This project demonstrates how to perform supervised fine-tuning of a large language model (LLM) to specialize it with
knowledge about your company. The workflow includes preparing a fine-tuning dataset, training the model, and evaluating
its performance using a dedicated evaluation dataset.

## Project Purpose

- **Goal:** Adapt a pre-trained LLM to answer questions and follow instructions specific to your company's domain.
- **Method:** Use supervised fine-tuning with a custom dataset, then benchmark the model using a separate evaluation
  set.

## Repository Structure

- `eval_dataset.jsonl` — Evaluation dataset (JSONL format) for measuring model performance.
- `Modelfile` — Ollama model configuration, including LoRA adapter and inference parameters.
- `dev_ollama.py` — Simple script for sending prompts to an Ollama server.
- `main.py` — Entry point for running evaluation.
- `run_eval.py`, `run_eval_async.py`, `run_eval_rest_chat.py` — Scripts for evaluating model outputs and scoring.
- `.env` — Environment variables (e.g., Ollama host).
- `pyproject.toml` — Python project metadata.

## Datasets

- **Fine-tuning dataset:** Contains prompt-response pairs with company-specific information for supervised training.
- **Evaluation dataset:** Contains questions and scoring criteria to objectively assess model performance after
  fine-tuning.

## Usage

### 1. Prepare Datasets

- Place your fine-tuning and evaluation datasets in the project root (or update paths as needed).
- Datasets should be in JSONL format.

### 2. Fine-Tune the Model

- Prepare your LoRA adapter and update the `Modelfile` to point to it.
- Use your preferred LLM fine-tuning pipeline (not included here) to train the model with your dataset.

### 3. Update Model Configuration

- Edit the `Modelfile` to reference your fine-tuned adapter and set inference parameters.

### 4. Evaluate the Model

- Run the evaluation script to benchmark the model:
  ```bash
  python main.py --host <OLLAMA_HOST> --model <MODEL_NAME> --dataset eval_dataset.jsonl
  ```
- Results are saved in JSON, CSV, and Markdown formats.

### 5. Interact with the Model

- Use `dev_ollama.py` to send ad-hoc prompts to your Ollama server.

## Requirements

- Python 3.13
- [Ollama](https://ollama.com/) server with your base model and LoRA adapter
- Python dependencies (see `pyproject.toml`)

## Notes

- Ensure your datasets are well-formatted and representative of your company's knowledge.
- Adjust scoring logic in the evaluation scripts as needed for your use case.
- The project is modular: you can adapt scripts for other LLM serving endpoints if required.

---

For more details, review the scripts and configuration files in this repository.
