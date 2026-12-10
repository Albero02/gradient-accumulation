"""Change MICRO_BATCH_SIZE from 8 to 4 live; compare with the saved A update."""
import json
import torch
from experiment import (
    configure_cpu, load_data, load_initial, train, max_difference,
    EFFECTIVE_BATCH, INITIAL_PATH, A_WEIGHT_PATH, RESULT_PATH, OUTPUT,
    environment, order_hash, file_hash,
)

# Committed final version: 4. For the video only, temporarily use 8, then change to 4.
MICRO_BATCH_SIZE = 4


def load_reference():
    configure_cpu()
    if not all(p.exists() for p in (INITIAL_PATH, A_WEIGHT_PATH, RESULT_PATH)):
        raise SystemExit("Run python experiment.py first.")
    base = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    x, y, _, _, ids = load_data()
    if (base["environment"] != environment() or base["train_order_sha256"] != order_hash(ids)
            or base["initial_sha256"] != file_hash(INITIAL_PATH)
            or base["a_weight_sha256"] != file_hash(A_WEIGHT_PATH)):
        raise SystemExit("Reference mismatch. Run python experiment.py again in this environment.")
    initial = load_initial()
    a_weight = torch.load(A_WEIGHT_PATH, map_location="cpu", weights_only=True)
    return base, initial, a_weight, x[:32], y[:32], ids[:32]


def run_demo(size, *, loss_divisor=None, clear_each_microbatch=False):
    assert size in (4, 8, 32)
    base, initial, a_weight, x, y, ids = load_reference()
    k = EFFECTIVE_BATCH // size
    _, weight, _, steps, backwards, seen_ids = train(
        initial, x, y, ids, size, k, 1,
        loss_divisor=loss_divisor, clear_each_microbatch=clear_each_microbatch,
    )
    assert seen_ids == base['results']['A']['first_32_sample_ids']
    return {"micro_batch_size": size, "accumulation_steps": k,
            "loss_divisor": k if loss_divisor is None else loss_divisor,
            "clear_each_microbatch": clear_each_microbatch,
            "backward_calls": backwards, "optimizer_steps": steps,
            "first_32_max_abs_diff_vs_A": max_difference(a_weight, weight),
            "close_to_A": torch.allclose(a_weight, weight, atol=1e-7, rtol=0),
            "environment": base['environment'], "initial_sha256": base['initial_sha256'],
            "a_weight_sha256": base['a_weight_sha256'], "train_order_sha256": base['train_order_sha256']}


def main():
    r = run_demo(MICRO_BATCH_SIZE)
    print(f"Physical batch = {MICRO_BATCH_SIZE}; effective batch = {EFFECTIVE_BATCH}")
    print(f"Accumulate {r['accumulation_steps']} micro-batches; divide each mean loss by {r['loss_divisor']}")
    print(f"Backward calls = {r['backward_calls']}")
    print(f"Optimizer updates = {r['optimizer_steps']}")
    print(f"First 32 max absolute weight difference vs A = {r['first_32_max_abs_diff_vs_A']:.8e}")
    print(f"Same first 32 samples; same saved initialization; close to A: {r['close_to_A']}")
    (OUTPUT / f'demo_{MICRO_BATCH_SIZE}_results.json').write_text(json.dumps(r, indent=2), encoding='utf-8')


if __name__ == "__main__":
    main()
