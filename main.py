import argparse
import os

from run_eval import run_eval

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Closed-book eval harness for Ollama models")
    parser.add_argument("--host", default=os.getenv("OLLAMA_HOST", "http://10.115.9.249:8080"),
                        help="Ollama server host, e.g., http://10.0.0.5:8080")
    parser.add_argument("--model", default=os.getenv("MODEL_NAME", "gemma3"),
                        help="Model name (as available on the host)")
    parser.add_argument("--dataset", default="eval_dataset.jsonl", help="Path to JSONL dataset")
    parser.add_argument("--keep-alive", default="30m", help="Ollama keep_alive value (e.g., 30m, 24h, or a number)")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling")
    parser.add_argument("--out-dir", default=".", help="Directory to write results")
    parser.add_argument("--out-prefix", default=None, help="Prefix for result files (default: eval_<model>)")
    args = parser.parse_args()
    run_eval(args)
