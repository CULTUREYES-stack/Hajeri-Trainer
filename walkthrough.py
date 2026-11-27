"""Simulate the Operator policy on fixed losses. No model or packages required."""

import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory


def read_chunk(rows, state):
    scored = []
    retained = []
    for row_id, loss in rows:
        if row_id in state["mastered"]:
            continue
        scored.append(row_id)
        if loss < 1.0:
            state["mastered"].append(row_id)
        else:
            retained.append(loss)

    if retained:
        average = sum(retained) / len(retained)
        maximum, minimum = 5e-4, 1e-6
        target = next(
            (maximum * ratio for boundary, ratio in
             ((4.0, 1.0), (3.0, .8), (2.0, .5), (1.5, .3), (1.0, .2), (.7, .1))
             if average >= boundary),
            minimum,
        )
        state["lr"] = max(minimum, min(maximum, state["lr"] + .1 * (target - state["lr"])))
    state["next_chunk"] += 1
    return scored


def main():
    chunks = [[("A", .4), ("B", 1.2)], [("C", 2.3)]]
    state = {"mastered": [], "lr": 2e-4, "next_chunk": 0}

    scored = read_chunk(chunks[0], state)
    assert scored == ["A", "B"] and state["mastered"] == ["A"]
    assert isclose(state["lr"], 1.9e-4)
    print(f"Chunk 1: scored A and B, retired A, next LR {state['lr']:.2e}")

    with TemporaryDirectory() as temporary:
        checkpoint = Path(temporary) / "progress.json"
        checkpoint.write_text(json.dumps(state), encoding="utf-8")
        restored = json.loads(checkpoint.read_text(encoding="utf-8"))

    assert restored["next_chunk"] == 1 and restored["mastered"] == ["A"]
    scored = read_chunk(chunks[restored["next_chunk"]], restored)
    assert scored == ["C"]
    assert isclose(restored["lr"], 1.96e-4)
    print(f"Resumed at chunk 2: scored C, next LR {restored['lr']:.2e}")

    restored["next_chunk"] = 0
    scored = read_chunk(chunks[0], restored)
    assert scored == ["B"]
    print("Next pass, chunk 1: skipped A before scoring, scored B")


if __name__ == "__main__":
    main()
