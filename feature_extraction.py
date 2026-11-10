"""Extract the same 24 traffic features for monitored and unmonitored traces.

Input files (in the project root):
    mon_standard.pkl        dict[url_id] -> list of traces
    unmon_standard10.pkl    list of unmonitored traces

Outputs:
    features/monitored_20/features.csv    monitored traces (keeps legacy path)
    features/unmonitored/features.csv     unmonitored traces
    open_world/features/features.csv      combined data for open-world models
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MONITORED_INPUT = ROOT / "mon_standard.pkl"
UNMONITORED_INPUT = ROOT / "unmon_standard10.pkl"
MONITORED_OUTPUT = ROOT / "features" / "monitored_20" / "features.csv"
UNMONITORED_OUTPUT = ROOT / "features" / "unmonitored" / "features.csv"
OPEN_WORLD_OUTPUT = ROOT / "open_world" / "features" / "features.csv"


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

    positions = np.arange(1, n + 1)
    outgoing_positions = positions[outgoing]
    incoming_positions = positions[incoming]
    n_out = int(outgoing.sum())
    n_in = int(incoming.sum())

    blocks = [int(outgoing[i:i + 20].sum()) for i in range(0, n, 20)]

    def block_count(i):
        return blocks[i] if i < len(blocks) else 0

    gaps = np.diff(timestamps)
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


def load_pickle(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Place it in the project root: {ROOT}")
    with path.open("rb") as handle:
        return pickle.load(handle)

def monitored_features(data):
    if not isinstance(data, dict):
        raise TypeError("Expected mon_standard.pkl to contain a dictionary")
    rows = []
    for raw_url_id, traces in sorted(data.items(), key=lambda item: int(item[0])):
        url_id = int(raw_url_id)
        for trace in traces:
            row = extract_features(trace)
            row["url_id"] = url_id
            row["website_label"] = url_id // 10
            rows.append(row)
    if not rows:
        raise ValueError("No monitored traces found")
    return pd.DataFrame(rows)


def unmonitored_features(data):
    if not isinstance(data, (list, tuple)):
        raise TypeError("Expected unmon_standard10.pkl to contain a list of traces")
    rows = []
    for trace in data:
        row = extract_features(trace)
        row["url_id"] = -1
        row["website_label"] = -1
        rows.append(row)
    if not rows:
        raise ValueError("No unmonitored traces found")
    return pd.DataFrame(rows)


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} traces to {path}")


def main():
    monitored_df = monitored_features(load_pickle(MONITORED_INPUT))
    save_csv(monitored_df, MONITORED_OUTPUT)
    print(f"Monitored website classes: {monitored_df['website_label'].nunique()}")

    unmonitored_df = unmonitored_features(load_pickle(UNMONITORED_INPUT))
    save_csv(unmonitored_df, UNMONITORED_OUTPUT)

    # Labels are metadata, not input features. Keep the combined dataset
    # independent of any specific model's feature selection.
    monitored_open = monitored_df.assign(open_world_label=1)
    unmonitored_open = unmonitored_df.assign(open_world_label=-1)
    combined_df = pd.concat([monitored_open, unmonitored_open], ignore_index=True)
    save_csv(combined_df, OPEN_WORLD_OUTPUT)

    feature_columns = [col for col in combined_df if col.startswith("f")]
    print(f"Number of extracted features: {len(feature_columns)}")
    print(f"Monitored: {len(monitored_df):,} | Unmonitored: {len(unmonitored_df):,}")
    print("Use open_world_label for binary classification (1 / -1).")
    print("Use website_label for 96-class classification (0..94 / -1).")
    print("Do NOT include url_id, website_label or open_world_label in X.")


if __name__ == "__main__":
    main()
