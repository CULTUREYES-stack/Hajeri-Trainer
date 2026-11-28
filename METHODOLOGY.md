# Hajeri Trainer Methodology

This note describes the training policy and its evaluation. The [README](README.md) contains the fine-tuning quickstart.

## Pre-tokenize and mix examples before batching

In my training runs, I pre-tokenize the dataset. Each chunk stores the token IDs and the labels that say which tokens should contribute to the loss. The trainer can then reuse the same tokens and mask every pass instead of running the tokenizer again. A chunk name and row number identify the example in the mastery registry. Keep that mapping, the tokenizer, and the masking policy fixed for a resumed run.

Shuffle individual examples across categories within each pass. If the dataset includes difficulty labels, interleave easier and harder examples using a seeded order. A batch drawn from a long block of hard examples can give the scheduler a very different loss reading from a batch drawn from an easy block. Mixing reduces exposure to those abrupt changes in batch composition. Measure loss spikes and per-category coverage to see how well the mix works on your data. Shuffle eligible examples again on the next pass and preserve the current order or enough state to reconstruct it on resume.

## 1. Score each example on its own

For each eligible example, compute mean next-token cross-entropy over the supervised tokens. Padding and any masked prompt tokens are excluded. The rule is local to the example, even when several examples share a batch.

| Example CE | Decision |
| --- | --- |
| Below the threshold | Record the example as mastered and omit its loss from the gradient. |
| At or above the threshold | Use the example’s loss for training and keep it eligible for later passes. |

“Mastered” means the example passed the trainer’s loss threshold. Each row has a stable ID so the loader can check the registry before sending it to the model on later passes. A mastered example still costs a forward pass the first time it crosses the threshold. The recurring savings come from filtering it out before future forwards. In a dense mixed batch, the first-pass gradient mask may leave much of the backward computation intact.

A lower threshold is stricter and keeps more examples eligible. Retiring low-loss rows cuts repeated exposure to wording the model already predicts well, which is intended to reduce the incentive to memorize particular examples and overfit repeated patterns. Check the effect on held-out data. The same low loss can be a sign that an example has already been memorized, and an unusually high loss can come from a mislabeled or noisy example.

### From example loss to pattern learning

The trainer scores each example separately, even when several examples are in the same batch. When an example’s loss falls below the threshold, the trainer records its ID and skips its forward pass on later visits. As the model learns a shared pattern, other examples that use that pattern may fall below the threshold sooner. Each still earns its own skip decision.

The idea is to spend fewer updates repeating examples the model already predicts well and more on examples it still struggles with. That could help the model reach a target quality with less compute and generalize better to new examples. A low score on a training example can also come from memorization. To tell the difference, test new examples that use the same pattern with different wording, values, or contexts.

### What related research found

- **Less repetition can reduce memorization.** Lee et al. found that language models trained on deduplicated text reproduced less memorized text and needed fewer training steps to reach the same or better accuracy in their experiments. Hajeri Trainer uses loss during training to decide when to stop revisiting an example. [Deduplicating Training Data Makes Language Models Better](https://aclanthology.org/2022.acl-long.577/)
- **Per-example loss can guide where to spend compute.** Jiang et al. showed that prioritizing high-loss examples could speed up training in their image-classification experiments. Swayamdipta et al. found in NLP classification that easy examples helped optimization and ambiguous ones contributed most to generalization outside the training distribution. That’s a reason to measure which examples the threshold skips and what the model learns from those that remain. [Selective-Backprop](https://arxiv.org/abs/1910.00762) · [Dataset Cartography](https://aclanthology.org/2020.emnlp-main.746/)

### Set the loss mask before applying the gate

For dialogue data, the Operator recipe scores both user and response tokens after the system prefix. This teaches the model recurring patterns on both sides of a conversation, including how people phrase requests and how responses follow them. The objective is next-token prediction over text. It can be used to learn dialogue patterns before a separate preference-training stage such as RLHF. Track response-only CE as a diagnostic because long or predictable user turns can lower the combined average while responses still have high loss. [Ouyang et al., *Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155)

Set padding targets to `-100` and apply the appropriate attention mask to padded inputs. Use the same supervised-token mask for the loss gate and the training objective. Divide each example’s loss by its own valid target count. Validate the data before training or explicitly filter rows with zero supervised targets. Clamping the denominator to one prevents division by zero, but an empty row will then look like a perfect prediction unless the gate also filters it.

## 2. Adjust LR from the examples still training

After linear warmup, take the mean cross-entropy from the retained part of the update. Map it to a target and move 10% of the distance from the current learning rate to that target. Clamp the result to the configured bounds and apply it to the next optimizer update.

```text
next_lr = clamp(current_lr + 0.10 × (target_lr − current_lr), min_lr, max_lr)
```

For example, if the current LR is `2e-4` and the loss band sets a target of `1e-4`, the next LR is `1.9e-4`. One batch can change the direction without setting the rate all the way to its target.

| Retained-example CE | Target LR |
| --- | --- |
| ≥ 4.0 | 100% of maximum |
| 3.0 to < 4.0 | 80% |
| 2.0 to < 3.0 | 50% |
| 1.5 to < 2.0 | 30% |
| 1.0 to < 1.5 | 20% |
| 0.7 to < 1.0 | 10% |
| < 0.7 | Configured minimum |

The rate can decay gradually as the loss signal falls and move back up when retained examples have higher loss. Smaller late updates are intended to limit how much new training changes existing behavior. The training signal changes as easy examples retire, so track held-out loss and prior capabilities separately. Ibrahim et al. found that rewarming and re-decaying the LR together with replay worked in their continual-pretraining experiments. The retention effect of Operator’s ladder needs its own measurement. [Ibrahim et al., *Simple and Scalable Strategies to Continually Pre-train Large Language Models*](https://openreview.net/forum?id=DimPeeCxKO)

The gate can shrink the amount of training done in each pass and let one continuous run stop when all eligible examples have met the threshold. If that happens on the first pass, there is no second pass to train. If examples remain eligible, the same run can revisit them up to the configured pass limit. Choose a stop point using held-out quality as well as registry progress.

## 3. Bypass mastered data and resume from saved progress

The original trainer persists the mastery registry and the shuffled chunk order for the current pass. The checkpoint stores the pass number and current chunk. On restart, the trainer restores that order and skips the chunks before the saved position. In a mixed chunk, it filters individual mastered examples before the forward pass. When every example in a chunk is mastered, the training loop bypasses that chunk entirely.

The release script implements the same rules with checkpoints at completed chunk boundaries. It saves model and optimizer state, including the learning rate, together with the registry and the position of the next chunk. It recreates the current pass order from the seed and skips the completed prefix. Pending examples from an earlier pass can still train on a later pass.

Keep the corpus, example IDs, tokenizer, and loss mask stable when resuming. Work done after the last saved checkpoint may be replayed. A loader that prefetches rows should commit its cursor only once the corresponding work is complete, or preserve any rows still pending.

## Build with it

The method needs stable IDs for the units you revisit, a per-unit score that estimates whether more training may help, and a way to save the optimizer, registry, and data position together. A unit can be a document, a dialogue, a labeled image, or another example your loop can score and filter. Operator uses token cross-entropy. Choose the signal and threshold for your objective, and use a separate validation set to check the decision to retire examples.

- **Training from scratch.** Warm up the model and optimizer, then check that your scores can distinguish examples worth revisiting before enabling retirement.
- **Continued training.** Start from your checkpoint and evaluate the new domain alongside capabilities you want to retain.
- **Fine-tuning.** Choose the targets that match your task. For creative writing, one option is to score completion tokens and compare outputs on story prompts kept out of training.

For a first experiment, run both full-data training and mastery filtering, each with fixed and adaptive LR. Start all four runs from the same checkpoint and data order. Record wall-clock time to the same held-out quality, optimizer updates, scored examples, and skipped examples. For a domain adaptation run, also report retention on a fixed set of tasks the starting model could already do.

With the reference trainer, use `--skip-threshold 0` for full-data training and add `--fixed-lr` for a constant rate. Give each configuration a separate run directory.

If you try it with a model, share your checkpoint, threshold, hardware, and observations. [Discuss your run](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions/1)

## Historical example

I have used the method across multiple models and training runs. For one historical reference, the Operator 1B checkpoint `u15600` had seen an estimated 17.9 billion tokens according to its training loader. These are project-reported zero-shot accuracy scores from archived runs.

| Task | Accuracy |
| --- | ---: |
| ARC Easy | 49.03% |
| ARC Challenge | 21.08% |
| HellaSwag | 30.36% |
| PIQA | 62.51% |
| WinoGrande | 52.09% |

Several training choices varied, including a parallel identity-anchoring experiment. A controlled comparison would be needed to measure the trainer’s contribution.

> **Try it on your own model.** Does it reach the same held-out quality in fewer GPU-hours? Does it handle new versions of a pattern better? Share your model, threshold, skip count, and held-out result. If nothing improved, we want to see that run too. [Share your results](https://github.com/CULTUREYES-stack/Hajeri-Trainer/discussions/1)

## Related research

- Kumar, Packer, and Koller’s original self-paced learning paper shows how the model can help determine which examples to train on. Their method starts with easy examples and brings in harder ones over time. Operator mixes difficulty and uses a threshold to retire individual low-loss rows. [*Self-Paced Learning for Latent Variable Models*, NeurIPS 2010](https://proceedings.neurips.cc/paper_files/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html)
- Jiang et al.’s Selective-Backprop prioritizes high-loss examples for backward passes. Operator’s persistent registry saves its threshold decisions so subsequent passes can filter those rows before scoring. [*Accelerating Deep Learning by Focusing on the Biggest Losers*, 2019](https://arxiv.org/abs/1910.00762)
- Lee et al. found that removing repeated text reduced verbatim output in their experiments. That makes repeated exposure worth measuring. Dataset deduplication and retiring a row by current loss are different interventions. [*Deduplicating Training Data Makes Language Models Better*, ACL 2022](https://aclanthology.org/2022.acl-long.577/)
- Luo et al. show that data order and learning-rate decay can interact. Their experiments give a reason to evaluate the shuffle and schedule together on the corpus you intend to train. [*How Learning Rate Decay Wastes Your Best Data in Curriculum-Based LLM Pretraining*, ICLR 2026](https://arxiv.org/abs/2511.18903)
