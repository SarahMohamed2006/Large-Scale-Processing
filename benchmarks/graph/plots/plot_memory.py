import matplotlib.pyplot as plt
from ._common import load_csv, save_figure

def main():
    df = load_csv("memory", ["algorithm", "mode", "peak_total_memory_mb"])
    if df is None:
        return
    # Average duplicate runs if the CSV contains more than one row per mode.
    grouped = df.groupby(["algorithm", "mode"], as_index=False)["peak_total_memory_mb"].mean()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    labels = [f"{row.algorithm}\n{row.mode}" for row in grouped.itertuples()]
    ax.bar(labels, grouped["peak_total_memory_mb"])
    ax.set_title("Peak Memory Usage by Algorithm and Execution Mode")
    ax.set_xlabel("Algorithm and execution mode")
    ax.set_ylabel("Peak total memory (MB)")
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "memory_usage_comparison.png")

if __name__ == "__main__":
    main()
