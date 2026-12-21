"""Draw the three circuits compared in the project.

Run from the project root:  python -m experiments.circuit_diagrams
"""
import matplotlib.pyplot as plt

from vqc.reporting import save_figure

CIRCUITS = {                                              # title: one list of gates per wire
    "A: separate angles": [["RY(θ)", "RY(w)", "Z"], ["RY(φ)", "Z"]],
    "B: one Bloch copy": [["RY(θ)", "RZ(φ)", "RY(w)", "Z"]],
    "C: two Bloch copies": [["RY(θ)", "RZ(φ)", "RY(w)", "Z"], ["RY(θ)", "RZ(φ)", "Z"]],
}


def draw_circuit(ax, title, wires):
    """Draw labeled gate boxes on horizontal wires."""
    columns = max(map(len, wires))
    for row, gates in enumerate(wires):
        ax.plot([0.35, columns], [-row, -row], color="0.3", lw=1, zorder=1)
        ax.text(0.1, -row, "|0⟩", ha="center", va="center")
        for k, gate in enumerate(gates):
            x = columns if gate == "Z" else k + 1         # measurements line up at the right
            color = {"RY(w)": "#f9cdb8", "Z": "#dddddd"}.get(gate, "#cfe1f7")
            ax.text(x, -row, gate, ha="center", va="center", fontsize=8, bbox={"boxstyle": "square,pad=0.45", "fc": color, "ec": "0.3"})
    ax.set(xlim=(-0.2, columns + 0.5), ylim=(-1.6, 0.6))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    """Draw all circuits side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 1.5), width_ratios=[3, 4, 4])
    for ax, (title, wires) in zip(axes, CIRCUITS.items()):
        draw_circuit(ax, title, wires)
    save_figure(fig, "circuit_diagrams")


if __name__ == "__main__":
    main()
