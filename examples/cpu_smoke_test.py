"""Fine-tune a tiny synthetic model and verify mastery filtering after resume."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def main():
    torch.manual_seed(42)
    trainer = Path(__file__).resolve().parents[1] / "hajeri-trainer.py"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model_dir, chunks, run_dir = (root / name for name in ("model", "chunks", "run"))
        chunks.mkdir()
        vocab = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=len(vocab), n_positions=8, n_embd=16, n_layer=1, n_head=2,
            bos_token_id=None, eos_token_id=None, pad_token_id=0,
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
        )).eval()
        model.save_pretrained(model_dir)
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
        ).save_pretrained(model_dir)

        with torch.no_grad():
            losses = -model(torch.tensor([[2]])).logits[0, 0].log_softmax(dim=-1)[2:4]
        easy, hard = int(losses.argmin()) + 2, int(losses.argmax()) + 2
        threshold = float(losses.mean())
        for name, targets in (("a.jsonl", (easy, hard)), ("b.jsonl", (easy,))):
            rows = (json.dumps({"input_ids": [2, target], "labels": [-100, target]})
                    for target in targets)
            (chunks / name).write_text("\n".join(rows) + "\n", encoding="utf-8")

        command = [
            sys.executable, str(trainer), "--model", str(model_dir),
            "--data", str(chunks), "--run-dir", str(run_dir), "--device", "cpu",
            "--max-tokens", "8", "--skip-threshold", str(threshold),
        ]
        first = subprocess.run(command + ["--stop-after-chunks", "1"],
                               text=True, capture_output=True, check=True)
        resumed = subprocess.run(command + ["--resume"], text=True, capture_output=True, check=True)
        print(first.stdout + resumed.stdout, end="")
        events = [json.loads(line) for line in (first.stdout + resumed.stdout).splitlines()
                  if line.startswith("{")]
        assert len([event for event in events if event["pass_number"] == 1]) == 2
        assert any(event["pass_number"] == 2 and event["skipped_before_scoring"] == 1
                   for event in events)
        assert any(event["pass_number"] == 2 and event["skipped_mastered_chunk"]
                   for event in events)
        assert (run_dir / "model" / "config.json").is_file()
        print("Verified the saved position, row skip, whole-chunk bypass, and model export.")


if __name__ == "__main__":
    main()
