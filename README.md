<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hajeri-trainer-lockup-dark.svg" />
    <img src="docs/assets/hajeri-trainer-lockup-light.svg" alt="Hajeri Trainer" width="420" height="58" />
  </picture>
</p>
<h3 align="center">Self-paced training with adaptive learning rates and resumable progress.</h3>

<p align="center"><img src="docs/assets/hajeri-trainer-hero.png" alt="Hajeri Trainer — the mastery-skip training log from a real run and the three ideas" width="960" /></p>

<p align="center"><strong>GPU time costs money.</strong> If your model already predicts an example well, why spend another forward pass on it next time? Hajeri Trainer uses the model’s loss to decide <strong>what still needs training</strong> and <strong>how large the next update should be</strong>.</p>

<p align="center">
  <a href="#how-it-works"><strong>How it works</strong></a> &nbsp;·&nbsp;
  <a href="#try-it-on-your-model"><strong>Try it on your model</strong></a> &nbsp;·&nbsp;
  <a href="METHODOLOGY.md"><strong>Methodology</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions/1"><strong>Share your run</strong></a> &nbsp;·&nbsp;
  <a href="#cite-this-work"><strong>Cite this work</strong></a>
</p>

<p align="center">
  <a href="https://github.com/CULTUREYES-stack/Hajeri-Trainer/stargazers"><img src="https://img.shields.io/github/stars/CULTUREYES-stack/Hajeri-Trainer?style=flat-square&logo=github&label=Stars" alt="GitHub stars" /></a>
  <a href="https://github.com/CULTUREYES-stack/Hajeri-Trainer/releases"><img src="https://img.shields.io/github/v/release/CULTUREYES-stack/Hajeri-Trainer?style=flat-square&label=Release" alt="Latest release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License" /></a>
  <a href="hajeri-trainer.py"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="CITATION.cff"><img src="https://img.shields.io/badge/citation-CFF-4B5563?style=flat-square" alt="Citation metadata" /></a>
</p>

<p align="center">The method records low-loss examples in a mastery registry, skips them before the forward pass on later visits, and bypasses whole chunks once every example is mastered. The learning rate adapts to the loss of the examples still training. Checkpoints preserve the mastery registry, optimizer state, and data position so a run can pick up after an interruption.</p>

<p align="center">I’ve used this method across multiple models and training runs. It applies to <strong>pretraining from scratch, continued training, and fine-tuning</strong>. Bring your own model and data, try it on a small run, and tell us what you observe.</p>

<a id="show-what-matters"></a>
## Show what matters

| The training log, from a real run | The mastery registry and resume |
|---|---|
| ![The training log: eight lines, one per chunk, showing scored, skipped before scoring, retired, mastered, updates and next LR for two passes, with the resume line between them](docs/assets/hajeri-trainer-log.png) | ![The loop: chunk of examples → score each example → below threshold? → mastery registry, with the chunk-bypass branch and the resume checkpoint note](docs/assets/hajeri-trainer-loop.png) |
| **Skip before the forward pass.** Eight chunks of a real CPU run on Qwen2.5-0.5B-Instruct: pass 2 skips 10 of 24 examples before scoring and ends with 24/24 mastered. | **Chunk bypass and resume.** A checkpoint keeps weights, AdamW state and LR, the registry, and the next chunk. `--resume` recreates the pass order and skips the completed prefix. |

| Adaptive learning rate | A real run of the reference trainer |
|---|---|
| ![The learning-rate ladder: retained-example CE bands mapped to a target LR, and the rule next_lr = clamp(current + 0.10 × (target − current), min, max)](docs/assets/hajeri-trainer-lr.png) | ![The run at a glance: model, data, passes, mastered, updates, learning rate range](docs/assets/hajeri-trainer-run.png) |
| **The rate follows the loss of the examples still training.** After warmup, read the mean cross-entropy of the retained examples and move 10% of the way to the band's target. | **Twenty-four examples, two passes, ten updates.** The command and the exact figures, on a cached 0.5B model on CPU. |

| The Operator 3B launch command | Try it on your model |
|---|---|
| ![The real training launch command, with the Hugging Face token masked](docs/assets/hajeri-trainer-launch.png) | ![The quickstart: install, start, stop after one chunk, then resume; and what the checkpoint keeps](docs/assets/hajeri-trainer-try.png) |
| **As run on the Operator 3B checkpoint.** `--max_lr 3e-4 --warmup_updates 50 --batch 8 --accumulation 64`, with the token masked. | **Start, stop at a chunk boundary, resume.** Change the model and data, and compare a run with `--skip-threshold 0` for full-data training. |

<details>
<summary><strong>About the screens on this page</strong></summary>

The two log screens (the hero and "The training log") come from a small run of `hajeri-trainer.py` on `Qwen2.5-0.5B-Instruct`: 4 chunks × 6 examples, batch 2, max tokens 128, CPU, `--skip-threshold 1.6`, `--passes 2`, with `--stop-after-chunks 1` followed by `--resume`. They show the trainer's own log fields verbatim; the run is a demonstration of the tool, not a quality benchmark.

</details>

## How it works

- **Pre-tokenize and mix the data.** Prepare token IDs and loss labels once, mix diverse examples, and keep the same data and labels when resuming.
- **Mastery registry.** Score each eligible example using its supervised tokens. An example whose loss falls below the threshold enters the registry and is skipped before the forward pass on later visits.
- **Chunk bypass.** If every example in a chunk is mastered, the trainer skips the whole chunk.
- **Resume.** The checkpoint restores the current pass and chunk position, so the trainer skips chunks already completed in that pass.
- **Adaptive learning rate.** Adjust the rate from the loss of the examples still contributing to the update.

The [methodology](METHODOLOGY.md) covers masking, the learning-rate rule, how to compare runs, and the [historical Operator 1B evaluation](METHODOLOGY.md#historical-example).

## Benefits

- **Spend less compute on repeat work.** Skip later forward passes for mastered examples and bypass fully mastered chunks. That can reduce GPU time and cost. Compare runs at the same held-out quality to see how much it saves on your data.
- **Keep progress across interruptions.** Resume from the saved chunk position with the mastery registry and training state intact.
- **Adapt updates to the data still training.** Adjust the learning rate using the losses of the examples that still contribute to updates.

## Where to use it

- **Pretraining from scratch** when the run revisits training data.
- **Continued training** when adapting an existing model to new data or a new domain.
- **Fine-tuning** when you want to see which examples still contribute to training on later passes.

## One historical checkpoint

The Operator 1B checkpoint `u15600` had seen an estimated **17.9B tokens** and scored **49.03% on ARC Easy**, **62.51% on PIQA**, and **52.09% on WinoGrande** in project-reported zero-shot evaluations. The full table also includes ARC Challenge and HellaSwag. [Benchmark table and context](METHODOLOGY.md#historical-example)

These are scores from one checkpoint, and the data and other training choices may have influenced them. During my experiments, I also found issues in a separate multi-GPU DDP trainer I built with an AI coding agent. I’m sharing those limits so others can compare runs on their own data and help separate the effect of the method from the data and implementation.

<a id="try-it-on-your-model"></a>
## Try it on your model

The [reference trainer](hajeri-trainer.py) runs on one CPU or CUDA device. Bring a compatible model and tokenizer.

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

The run log shows newly mastered examples, rows filtered by the registry, and whole chunks bypassed. Use `--skip-threshold 0` in a fresh run directory to compare with full-data training.

## Share your results

**What did your model skip on the second pass?** Share the model, threshold, and a line from your training log. Questions and runs where nothing was skipped are welcome. [Join the discussion](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions/1) · [Report a bug](https://github.com/CULTUREYES-stack/Hajeri-Trainer/issues/new)

## Star us

If Hajeri Trainer is useful to you or you want to follow the work, give the repository a star using the **Star** button at the top of the page. [Hajeri Trainer on GitHub](https://github.com/CULTUREYES-stack/Hajeri-Trainer)

<a id="cite-this-work"></a>
## Cite this work

If you use or evaluate the method, cite **Mohamed Al Hajeri, *Hajeri Trainer*** and include the version or commit you used. [Citation metadata](CITATION.cff)

## License

This repository is licensed under the [MIT License](LICENSE). Keep the copyright and license notice in copies or substantial portions.
