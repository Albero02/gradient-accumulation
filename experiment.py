"""Compare A (32), B (8), and C (8 x 4) under the assignment's conditions."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
from torch import nn

SEED = 42  # Reproducibility choice, not prescribed by the assignment.
TRAIN_SIZE = 1280
EFFECTIVE_BATCH = 32
EPOCHS = 5
LR = 0.1
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results"
INITIAL_PATH = OUTPUT / "initial_weights.pt"
A_WEIGHT_PATH = OUTPUT / "a_first_weight.pt"
RESULT_PATH = OUTPUT / "experiment_results.json"


def configure_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)


def load_data():
    digits = load_digits()
    x = torch.tensor(digits.images.reshape(-1, 64) / 16.0, dtype=torch.float32)
    y = torch.tensor(digits.target, dtype=torch.long)
    # Split by sample index, then keep the returned order throughout training.
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), train_size=TRAIN_SIZE,
        stratify=digits.target, random_state=42,
    )
    assert len(train_idx) == 1280 and len(test_idx) == 517
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    return x[train_idx], y[train_idx], x[test_idx], y[test_idx], train_idx


def order_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "sklearn": sklearn.__version__, "numpy": np.__version__,
            "device": "cpu", "threads": torch.get_num_threads()}


def make_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def save_initial():
    OUTPUT.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    torch.save(make_model().state_dict(), INITIAL_PATH)
    return load_initial()


def load_initial():
    return torch.load(INITIAL_PATH, map_location="cpu", weights_only=True)


def evaluate(model, x_test, y_test):
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(y_test), 8):
            logits = model(x_test[start:start + 8])
            pred = logits.argmax(dim=1)
            correct += (pred == y_test[start:start + 8]).sum().item()
    return correct, correct / len(y_test)


def train(initial, x, y, sample_ids, micro_batch_size, accumulation_steps, epochs,
          *, loss_divisor=None, clear_each_microbatch=False):
    """One shared loop. Optional switches are used ONLY for deliberate fault tests."""
    assert len(x) == len(y) == len(sample_ids)
    assert len(x) % (micro_batch_size * accumulation_steps) == 0
    assert EFFECTIVE_BATCH % (micro_batch_size * accumulation_steps) == 0
    model = make_model()
    model.load_state_dict(initial)
    assert all(torch.equal(v, initial[key]) for key, v in model.state_dict().items())
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.0)
    criterion = nn.CrossEntropyLoss(reduction="mean")
    model.train()
    step_count = backward_count = 0
    first_weight = first_steps = None
    first_ids = []
    divisor = accumulation_steps if loss_divisor is None else loss_divisor
    assert divisor > 0

    optimizer.zero_grad()  # Clear before the first accumulation window.
    for epoch in range(epochs):
        for batch_no, start in enumerate(range(0, len(x), micro_batch_size), 1):
            # No shuffle: all methods consume the same ordered samples.
            xb = x[start:start + micro_batch_size]
            yb = y[start:start + micro_batch_size]
            if epoch == 0 and start < EFFECTIVE_BATCH:
                first_ids.extend(sample_ids[start:start + len(xb)].tolist())
            logits = model(xb)  # [batch, 10], raw logits (no Softmax).
            loss = criterion(logits, yb)

            # Deliberate fault only; normal A/B/C and demo never enable this.
            if clear_each_microbatch:
                optimizer.zero_grad()

            # (1) Weight each equal-size mean loss by 1/k.
            scaled_loss = loss / divisor
            # (2) Compute and accumulate gradients in .grad.
            scaled_loss.backward()
            backward_count += 1

            # (3) Update only at the end of the accumulation window.
            if batch_no % accumulation_steps == 0:
                optimizer.step()
                step_count += 1
                # (4) Clear AFTER the update, not between micro-batches.
                optimizer.zero_grad()

            if epoch == 0 and start + len(xb) == EFFECTIVE_BATCH:
                first_weight = model[0].weight.detach().clone()
                first_steps = step_count

    assert first_weight is not None
    assert first_ids == sample_ids[:EFFECTIVE_BATCH].tolist()
    assert step_count == epochs * len(x) // (micro_batch_size * accumulation_steps)
    assert backward_count == epochs * len(x) // micro_batch_size
    assert first_steps == EFFECTIVE_BATCH // (micro_batch_size * accumulation_steps)
    return model, first_weight, first_steps, step_count, backward_count, first_ids


def max_difference(a, b):
    return (a - b).abs().max().item()


def main():
    configure_cpu()
    x, y, x_test, y_test, train_idx = load_data()
    initial = save_initial()
    # Invalidate old demo outputs before a new base experiment.
    for path in OUTPUT.glob("demo_*_results.json"):
        path.unlink()
    for path in (OUTPUT / "diagnostic_results.json", RESULT_PATH, A_WEIGHT_PATH):
        if path.exists():
            path.unlink()
    order_id = order_hash(train_idx)
    initial_id = file_hash(INITIAL_PATH)
    configs = [("A", 32, 1), ("B", 8, 1), ("C", 8, 4)]
    results, first_weights, final_states = {}, {}, {}
    print("Prediction: C should reproduce A up to floating-point rounding; B need not.")
    print(f"Environment: {environment()}")
    print(f"seed={SEED} | train={len(x)} | test={len(x_test)} | epochs={EPOCHS} | lr={LR}")
    print(f"Fixed training order SHA256: {order_id}")
    print(f"Initial checkpoint SHA256: {initial_id}")
    for name, size, k in configs:
        model, w, first_steps, steps, backwards, ids = train(initial, x, y, train_idx, size, k, EPOCHS)
        correct, accuracy = evaluate(model, x_test, y_test)
        first_weights[name] = w
        final_states[name] = {key: value.detach().clone() for key, value in model.state_dict().items()}
        results[name] = {
            "micro_batch_size": size, "accumulation_steps": k,
            "first_32_steps": first_steps, "optimizer_steps": steps,
            "backward_calls": backwards, "correct": correct, "total": len(y_test),
            "accuracy": accuracy, "first_32_max_abs_diff_vs_A": max_difference(first_weights["A"], w),
            "first_32_sample_ids": ids,
        }
    same_samples = all(r["first_32_sample_ids"] == results["A"]["first_32_sample_ids"] for r in results.values())
    assert same_samples
    print(f"Same first 32 sample IDs (A/B/C): {same_samples}")
    print("\nMethod | first 32 max diff | first 32 steps | total steps | correct/517 | accuracy")
    for name, r in results.items():
        print(f"{name:>6} | {r['first_32_max_abs_diff_vs_A']:.8e} | {r['first_32_steps']:>14} | "
              f"{r['optimizer_steps']:>11} | {r['correct']}/517 | {r['accuracy']:.4%}")
    final_diff = max(max_difference(final_states['A'][key], final_states['C'][key]) for key in final_states['A'])
    print(f"Extra check (all parameters after 5 epochs): A vs C max difference = {final_diff:.8e}")
    close = torch.allclose(first_weights['A'], first_weights['C'], rtol=0, atol=1e-7)
    print(f"Numerical check (atol=1e-7, rtol=0; our check, not grading rule): {close}")
    torch.save(first_weights['A'], A_WEIGHT_PATH)
    report = {"environment": environment(), "seed": SEED, "train_order_sha256": order_id,
              "initial_sha256": initial_id, "a_weight_sha256": file_hash(A_WEIGHT_PATH),
              "train_size": len(x), "test_size": len(y_test), "epochs": EPOCHS, "lr": LR,
              "same_first_32_samples": same_samples, "results": results,
              "first_32_close_A_C": close, "final_all_parameters_max_abs_diff_A_C": final_diff}
    RESULT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print("\nSaved experiment_results.json, initial_weights.pt, a_first_weight.pt in results/.")


if __name__ == "__main__":
    main()
