"""Generate every graph benchmark plot for which a results CSV exists."""
from . import (
    plot_execution_time,
    plot_speedup,
    plot_efficiency,
    plot_memory,
    plot_communication,
)

def main():
    print("Generating graph benchmark plots...")
    plot_execution_time.main()
    plot_speedup.main()
    plot_efficiency.main()
    plot_memory.main()
    plot_communication.main()
    print("Finished. Check results/graph/plots/")

if __name__ == "__main__":
    main()
