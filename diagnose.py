"""Optional controlled faults: never modify the normal training or demo settings."""
import json
from experiment import OUTPUT
from demo import run_demo


def main():
    # Same saved A reference and first 32 samples for each condition.
    settings = [("normal", 8, False), ("no_division", 1, False),
                ("wrong_divisor_4", 4, False), ("clear_each_microbatch", 8, True)]
    results = {}
    print("4-image diagnostic | divisor | clear every batch | backward | step | max diff vs A")
    for name, divisor, clear in settings:
        r = run_demo(4, loss_divisor=divisor, clear_each_microbatch=clear)
        results[name] = r
        print(f"{name:>21} | {divisor:>7} | {str(clear):>17} | {r['backward_calls']:>8} | "
              f"{r['optimizer_steps']:>4} | {r['first_32_max_abs_diff_vs_A']:.8e}")
    (OUTPUT / 'diagnostic_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print("Saved results/diagnostic_results.json. Normal demo.py remains unchanged.")


if __name__ == "__main__":
    main()
