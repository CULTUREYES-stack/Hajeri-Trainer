# Hajeri Trainer

**Skip mastered examples. Bypass fully mastered chunks. Resume from the last saved position.**

Hajeri Trainer is a PyTorch and Transformers reference trainer for causal language-model fine-tuning. It uses per-example loss to decide what to train on and adjusts the learning rate from the examples that remain. Bring your own compatible causal language model and dataset. I developed the method in domain fine-tuning experiments.

- **Mastery registry.** When an example’s loss falls below the threshold, the trainer records it as mastered. On later visits, the registry filters it before the forward pass.
- **Chunk bypass.** When every example in a chunk is mastered, the trainer skips the whole chunk.
- **Resume.** The checkpoint restores the current pass and chunk position, so the trainer skips chunks it already finished in that pass.
- **Adaptive learning rate.** The trainer adjusts the rate using the losses from examples that still contribute to the update.

[Try the walkthrough](#try-it-in-30-seconds) · [Run a CPU smoke test](#run-a-cpu-smoke-test) · [Fine-tune your model](#fine-tune-with-hajeri-trainerpy) · [Methodology](METHODOLOGY.md) · [Cite](#cite-this-work)

## Try it in 30 seconds

From the repository directory, run the walkthrough. It uses three fixed example losses and writes a temporary progress file. It needs no packages, GPU, or model access.

```sh
python3 walkthrough.py
```

```text
Chunk 1: scored A and B, retired A, next LR 1.90e-04
Resumed at chunk 2: scored C, next LR 1.96e-04
Next pass, chunk 1: skipped A before scoring, scored B
```

The restart goes straight to chunk 2. When the next pass returns to chunk 1, it scores B and bypasses A using the mastery registry.

## Run a CPU smoke test

Run the script on a tiny Transformers model with synthetic data. The example creates the model locally and checks resume, per-row filtering, whole-chunk bypass, and model export. Python 3.11 or later is required.

```sh
python -m pip install torch "transformers>=4.56,<6" filelock
python examples/cpu_smoke_test.py
```

The final line confirms which checks passed. Use the same trainer with your own model and data below.

## Fine-tune with hajeri-trainer.py

The [reference trainer](hajeri-trainer.py) runs on one CPU or CUDA device. Bring a compatible model and tokenizer. The [methodology](METHODOLOGY.md#build-with-it) describes how to adapt the method to other training loops.

Use Python 3.11 or later. Write one JSON object per line and split the dataset into multiple files for mid-pass checkpoints. Prepare chunks with a mix of categories and difficulties. The script shuffles the chunk order and shuffles the eligible rows within each chunk.

- **Pre-tokenized rows.** Provide unpadded `input_ids` with the matching tokenizer, plus equally long, unshifted `labels`. Use the original token ID where it should contribute to loss and `-100` elsewhere. Include a turn-ending token if your format needs one. The script shifts labels once and ignores padding.
- **Text rows.** Use `{"text":"..."}` or `{"prompt":"...","completion":"..."}`. Include any separator or role markers in the prompt. The script appends EOS when available. The default scores completion tokens for prompt/completion rows. Use `--loss-on all` to score both sides. For exact chat formatting or role masks, prepare the token IDs and labels yourself.

```sh
python -m pip install torch "transformers>=4.56,<6" filelock

python hajeri-trainer.py --model ./base-model --data ./train-chunks \
  --run-dir ./run --passes 2 --stop-after-chunks 1

python hajeri-trainer.py --model ./base-model --data ./train-chunks \
  --run-dir ./run --passes 2 --resume
```

Keep the model and tokenizer files fixed on resume. For a Hub model, pin its commit using `--revision`. The script checks the JSONL contents and training settings against the saved checkpoint. It saves after each completed chunk, including weights, AdamW state and LR, mastery state, and the next chunk to process. If training stops within a chunk, resume starts again from the last saved chunk boundary. The trained model and tokenizer export to `run/model`. Choose a small model first. Full-parameter FP32 AdamW and repeated checkpoint writes both have a cost.

The run log reports newly mastered examples, rows filtered by the registry, and whole chunks bypassed.

## Share your results

Share what you ran, what the trainer skipped, and how you measured quality. Star the repository to follow future releases. [Share a run or ask a question](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions) · [Report a bug](https://github.com/CULTUREYES-stack/Hajeri-Trainer/issues/new)

## Cite this work

If you use or evaluate this method, cite **Mohamed Al Hajeri, *Hajeri Trainer*** and include the release version or commit you used. [Citation metadata](CITATION.cff)
