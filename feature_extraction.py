from pathlib import Path
import pickle

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "mon_standard.pkl"
OUTPUT = ROOT / "features" / "monitored_20" / "features.csv"


def extract_features(trace):
    values = np.asarray(trace, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("Encountered an empty trace")
    if not np.all(np.isfinite(values)):
        raise ValueError("Encountered a trace with non-finite values")

    timestamps = np.abs(values)
    directions = np.where(values > 0, 1, -1)
    outgoing = directions == 1
    incoming = ~outgoing
    n = len(values)

    # Packet positions are 1-based (1, 2, ..., n).
    positions = np.arange(1, n + 1)
    outgoing_positions = positions[outgoing]
    incoming_positions = positions[incoming]
    n_out = int(outgoing.sum())
    n_in = int(incoming.sum())

    # Count outgoing packets in consecutive windows of 20 packets.
    blocks = [int(outgoing[i:i + 20].sum()) for i in range(0, n, 20)]

    def block_count(i):
        return blocks[i] if i < len(blocks) else 0

    gaps = np.diff(timestamps)
    # A burst is a consecutive run of packets having the same direction.
    bursts = 1 + int(np.count_nonzero(directions[1:] != directions[:-1]))

    return {
        "f1_incoming_packets": n_in,
        "f2_outgoing_fraction": n_out / n,
        "f3_incoming_fraction": n_in / n,
        "f4_std_outgoing_position": float(np.std(outgoing_positions)) if n_out else 0.0,
        "f5_outgoing_packets": n_out,
        "f6_median_concentration": float(np.median(blocks)),
        "f7_mean_outgoing_position": float(np.mean(outgoing_positions)) if n_out else 0.0,
        "f8_sum_packet_counts": n_in + n_out + n,
        "f9_mean_concentration": float(np.mean(blocks)),
        "f10_total_packets": n,
        "f11_std_concentration": float(np.std(blocks)),
        "f12_max_concentration": int(max(blocks)),
        "f13_min_concentration": int(min(blocks)),
        "f14_first_block_outgoing": block_count(0),
        "f15_second_block_outgoing": block_count(1),
        "f16_third_block_outgoing": block_count(2),
        "f17_mean_incoming_position": float(np.mean(incoming_positions)) if n_in else 0.0,
        "f18_std_incoming_position": float(np.std(incoming_positions)) if n_in else 0.0,
        "f19_incoming_first30": int(incoming[:30].sum()),
        "f20_outgoing_first30": int(outgoing[:30].sum()),
        "f21_trace_duration": float(timestamps[-1] - timestamps[0]),
        "f22_mean_interarrival_time": float(np.mean(gaps)) if len(gaps) else 0.0,
        "f23_std_interarrival_time": float(np.std(gaps)) if len(gaps) else 0.0,
        "f24_num_bursts": bursts,
    }


def main():
    if not INPUT.is_file():
        raise FileNotFoundError(f"Missing {INPUT}. Put mon_standard.pkl in the project root.")

    with INPUT.open("rb") as handle:
        monitored = pickle.load(handle)

    if not isinstance(monitored, dict):
        raise TypeError("Expected mon_standard.pkl to contain a dictionary of URL IDs to traces")

    rows = []
    for url_id, traces in sorted(monitored.items(), key=lambda item: int(item[0])):
        url_id = int(url_id)
        for trace in traces:
            row = extract_features(trace)
            row["url_id"] = url_id
            row["website_label"] = url_id // 10
            rows.append(row)

    if not rows:
        raise ValueError("No traces were found in the input file")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT, index=False)
    print(f"Saved {len(df):,} traces with 24 features to {OUTPUT}")
    print(f"Website classes: {df['website_label'].nunique()}")


if __name__ == "__main__":
    main()
