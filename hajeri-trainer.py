"""Single-device causal-LM fine-tuning with mastery skipping and adaptive LR."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def next_lr(current, average_ce, updates, args):
    if updates < args.warmup_updates:
        progress = updates / args.warmup_updates
        return args.min_lr + progress * (args.max_lr - args.min_lr)

    target = args.min_lr
    for boundary, fraction in ((4, 1), (3, .8), (2, .5), (1.5, .3), (1, .2), (.7, .1)):
        if average_ce >= boundary:
            target = args.max_lr * fraction
            break
    return max(args.min_lr, min(args.max_lr, current + .1 * (target - current)))


def load_rows(path, tokenizer, mastered, args):
    rows = []
    skipped = 0
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row_id = f"{path.name}:{number}"
            if row_id in mastered:
                skipped += 1
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                if "input_ids" in row:
                    tokens, labels = row["input_ids"], row["labels"]
                    if (not isinstance(tokens, list) or not isinstance(labels, list)
                            or len(tokens) != len(labels)
                            or any(type(v) is not int or not 0 <= v < args.input_vocab_size for v in tokens)
                            or any(type(v) is not int or (v != -100 and v != token)
                                   for v, token in zip(labels, tokens))):
                        raise ValueError("expected valid input_ids and matching unshifted labels or -100")
                elif "text" in row or "prompt" in row:
                    tokens, labels = encode_text(row, tokenizer, args)
                else:
                    raise ValueError("expected input_ids and labels, text, or prompt and completion")
                if not 2 <= len(tokens) <= args.max_tokens or not any(v != -100 for v in labels[1:]):
                    raise ValueError("invalid length or no supervised target after causal shift")
            except (ValueError, KeyError) as error:
                raise ValueError(f"{row_id}: {error}") from error
            rows.append((row_id, torch.tensor(tokens), torch.tensor(labels)))
    return rows, skipped


def encode_text(row, tokenizer, args):
    if "text" in row:
        prompt, response = "", row["text"]
    else:
        prompt, response = row["prompt"], row["completion"]
    if not isinstance(prompt, str) or not isinstance(response, str) or not response.strip():
        raise ValueError("expected text or prompt and nonempty completion strings")
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    suffix = tokenizer.encode(response, add_special_tokens=False)
    if not suffix:
        raise ValueError("empty target after tokenization")
    if tokenizer.eos_token_id is not None:
        suffix = suffix + [tokenizer.eos_token_id]
    tokens = prefix + suffix
    labels = tokens if args.loss_on == "all" else [-100] * len(prefix) + suffix
    return tokens, labels


def train_batch(rows, model, optimizer, mastered, args):
    row_ids, tokens, labels = zip(*rows)
    device = next(model.parameters()).device
    inputs = pad_sequence(tokens, batch_first=True, padding_value=args.pad_id).to(device)
    targets = pad_sequence(labels, batch_first=True, padding_value=-100).to(device)
    lengths = torch.tensor([row.numel() for row in tokens], device=device)
    attention = torch.arange(inputs.shape[1], device=device)[None, :] < lengths[:, None]

    optimizer.zero_grad(set_to_none=True)
    logits = model(input_ids=inputs, attention_mask=attention, use_cache=False).logits
    shifted = targets[:, 1:]
    token_ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), shifted,
                               ignore_index=-100, reduction="none")
    valid = shifted.ne(-100)
    per_example = token_ce.sum(dim=1) / valid.sum(dim=1)
    values = per_example.detach()
    if not torch.isfinite(values).all():
        raise FloatingPointError(f"Non-finite cross-entropy in batch beginning at {row_ids[0]}")

    keep = values >= args.skip_threshold
    retired = [row_id for row_id, retained in zip(row_ids, keep.tolist()) if not retained]
    if not keep.any():
        mastered.update(retired)
        return len(retired), None

    loss = per_example[keep].mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    mastered.update(retired)
    return len(retired), loss.item()


def checkpoint(path, state, model, optimizer, device):
    state["model"] = model.state_dict()
    state["optimizer"] = optimizer.state_dict()
    state["cpu_rng"] = torch.get_rng_state()
    state["device_rng"] = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            torch.save(state, output)
            output.flush()
            os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    for key in ("model", "optimizer", "cpu_rng", "device_rng"):
        del state[key]


def run(args, chunks, model, tokenizer, optimizer, state, path):
    mastered = set(state["mastered"])
    mastered_chunks = set(state["mastered_chunks"])
    model.train()
    device = next(model.parameters()).device
    chunks_this_run = 0
    while state["pass_number"] <= args.passes and len(mastered_chunks) < len(chunks):
        pass_number = state["pass_number"]
        order = list(chunks)
        random.Random(f"{args.seed}:{pass_number}").shuffle(order)

        for index in range(state["next_chunk"], len(order)):
            chunk = order[index]
            skipped_chunk = chunk.name in mastered_chunks
            rows, skipped = [], None
            if not skipped_chunk:
                rows, skipped = load_rows(chunk, tokenizer, mastered, args)
                random.Random(f"{args.seed}:{pass_number}:{chunk.name}").shuffle(rows)
            else:
                print(f"Pass {pass_number}, {chunk.name}: mastered chunk skipped", flush=True)

            retired = 0
            for start in range(0, len(rows), args.batch_size):
                count, reading = train_batch(rows[start:start + args.batch_size], model,
                                              optimizer, mastered, args)
                retired += count
                if reading is not None:
                    state["updates"] += 1
                    if not args.fixed_lr:
                        group = optimizer.param_groups[0]
                        group["lr"] = next_lr(group["lr"], reading, state["updates"], args)
            if len(rows) == retired:
                mastered_chunks.add(chunk.name)

            state.update(
                pass_number=pass_number + (index + 1 == len(order)),
                next_chunk=(index + 1) % len(order),
                mastered=sorted(mastered),
                mastered_chunks=sorted(mastered_chunks),
            )
            checkpoint(path, state, model, optimizer, device)
            print(json.dumps(dict(pass_number=pass_number, chunk=chunk.name, scored=len(rows),
                                  skipped_before_scoring=skipped, skipped_mastered_chunk=skipped_chunk,
                                  retired=retired, mastered=len(mastered), updates=state["updates"],
                                  next_lr=optimizer.param_groups[0]["lr"])), flush=True)
            chunks_this_run += 1
            if args.stop_after_chunks and chunks_this_run >= args.stop_after_chunks:
                return False
            if len(mastered_chunks) == len(chunks):
                return True
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Transformers causal LM repo or local folder")
    parser.add_argument("--revision", help="Pin a Hub commit for reproducible restarts")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--data", type=Path, required=True, help="JSONL file or directory of JSONL chunks")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--passes", type=int, default=2, help="Total passes, including completed passes")
    parser.add_argument("--stop-after-chunks", type=int, default=0, help="Pause at a saved chunk boundary")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--loss-on", choices=("all", "completion"), default="completion")
    parser.add_argument("--skip-threshold", type=float, default=1.0, help="Use 0 to disable retirement")
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--max-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-updates", type=int, default=10)
    parser.add_argument("--fixed-lr", action="store_true", help="Use max LR for every update")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (not all(map(math.isfinite, (args.skip_threshold, args.min_lr, args.max_lr)))
            or not 0 < args.min_lr <= args.max_lr or args.skip_threshold < 0
            or min(args.passes, args.batch_size, args.max_tokens - 1) < 1
            or min(args.stop_after_chunks, args.warmup_updates) < 0):
        parser.error("invalid learning rate, threshold, pass count, batch size, token limit, warmup or stop limit")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    chunks = sorted(args.data.glob("*.jsonl")) if args.data.is_dir() else [args.data]
    if not chunks or any(not path.is_file() or not path.stat().st_size for path in chunks):
        parser.error("--data must contain nonempty JSONL chunks")
    fingerprints = {}
    for chunk in chunks:
        with chunk.open("rb") as data:
            fingerprints[chunk.name] = hashlib.file_digest(data, "sha256").hexdigest()
    signature = {key: value for key, value in vars(args).items()
                 if key not in {"data", "run_dir", "resume", "passes", "stop_after_chunks"}}
    signature["data_hashes"] = fingerprints
    path = args.run_dir / "checkpoint.pt"
    if args.resume and not path.is_file():
        parser.error("--resume requires a saved checkpoint")
    if not args.resume:
        args.run_dir.mkdir(parents=True, exist_ok=False)

    from filelock import FileLock, Timeout

    try:
        with FileLock(str(args.run_dir / ".trainer.lock"), timeout=0):
            train_run(args, chunks, signature, path, parser)
    except Timeout:
        parser.error("another trainer is using this run directory")


def train_run(args, chunks, signature, path, parser):
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            parser.error("checkpoint inputs or training settings differ")
    else:
        state = dict(signature=signature, pass_number=1, next_chunk=0, updates=0,
                     mastered=[], mastered_chunks=[])

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    load_args = dict(revision=args.revision, trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_args)
    args.pad_id = tokenizer.pad_token_id
    if args.pad_id is None:
        args.pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_args).to(
        device=args.device, dtype=torch.float32
    )
    args.input_vocab_size = model.get_input_embeddings().weight.shape[0]
    context = getattr(model.config, "max_position_embeddings", None)
    if isinstance(context, int) and args.max_tokens > context:
        parser.error(f"--max-tokens exceeds model context length {context}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr if args.fixed_lr else args.min_lr)
    if args.resume:
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        torch.set_rng_state(state.pop("cpu_rng"))
        device_rng = state.pop("device_rng")
        if device_rng is not None:
            torch.cuda.set_rng_state(device_rng, args.device)
        print(f"Resumed pass {state['pass_number']}, next chunk index {state['next_chunk']}, "
              f"{len(state['mastered'])} mastered examples", flush=True)
    if run(args, chunks, model, tokenizer, optimizer, state, path):
        export = args.run_dir / "model"
        model.save_pretrained(export)
        tokenizer.save_pretrained(export)
        print(f"Saved model and tokenizer to {export}", flush=True)


if __name__ == "__main__":
    main()
