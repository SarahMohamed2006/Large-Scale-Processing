import matplotlib.pyplot as plt
from ._common import load_csv, save_figure

def main():
    df = load_csv("communication",
                  ["algorithm", "input_mb", "output_mb", "total_communication_mb"])
    if df is None:
        return
    grouped = df.groupby("algorithm", as_index=False)[
        ["input_mb", "output_mb", "total_communication_mb"]
    ].mean().sort_values("algorithm")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = range(len(grouped))
    ax.bar(x, grouped["input_mb"], label="Input")
    ax.bar(x, grouped["output_mb"], bottom=grouped["input_mb"], label="Output")
    ax.set_xticks(list(x), grouped["algorithm"])
    ax.set_title("Estimated Serialized Communication Volume")
    ax.set_xlabel("Algorithm")
    ax.set_ylabel("Serialized data size (MB)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    save_figure(fig, "communication_overhead.png")

if __name__ == "__main__":
    main()
