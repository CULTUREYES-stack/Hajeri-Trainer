# Hajeri Trainer

**What does your model skip on the second pass?**

Hajeri Trainer is the training method I’ve used across multiple models and training runs. It scores each example separately, remembers low-loss examples, and skips them when they come up again. It bypasses fully mastered chunks, adjusts the learning rate from the examples still training, and resumes from a saved chunk position.

[Try it on your model](#try-it-on-your-model) · [Share what you found](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions) · [Read the method](METHODOLOGY.md) · [Cite it](CITATION.cff)

## Try it on your model

Bring a compatible Transformers causal language model and a small JSONL dataset. Start with two passes and watch the second-pass log.

```sh
python -m pip install torch "transformers>=4.56,<6" filelock
python hajeri-trainer.py --model ./your-model --data ./your-data.jsonl \
  --run-dir ./run --passes 2
```

Use `{"text":"..."}` for plain text or `{"prompt":"...","completion":"..."}` for supervised fine-tuning. The [setup guide](METHODOLOGY.md#fine-tune-with-hajeri-trainerpy) covers pre-tokenized rows, resuming, and the loss threshold.

## Tell me what happened

Which examples did your model skip? Did a threshold surprise you? If you rerun with `--skip-threshold 0` in a fresh run directory, what changes for you? Share your model, settings, and what you observed. Questions and runs where nothing was skipped are welcome too. [Join the discussion](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions)

Star the repo if you want to follow future runs. If you use the method in your work, cite Mohamed Al Hajeri, *Hajeri Trainer*, with the version or commit you used. [Citation metadata](CITATION.cff) · [Report a bug](https://github.com/CULTUREYES-stack/Hajeri-Trainer/issues/new)
