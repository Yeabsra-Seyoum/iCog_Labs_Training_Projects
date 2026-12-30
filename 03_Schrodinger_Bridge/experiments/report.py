"""Build the Track A paper from the saved experiment records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import typst

from .run_all import OUT


def convergence_chart(destination):
    """Compare two fits with the same target and different horizons."""
    with plt.rc_context({"font.family": "serif", "font.size": 10,
                         "mathtext.fontset": "cm", "axes.linewidth": .6,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.05), layout="constrained")
        for ax, case in zip(axes, ("balanced", "boundary_200")):
            run = json.loads((OUT / f"{case}.json").read_text())
            history = run["history"]
            ax.semilogy(range(1, len(history)+1), history, color="#243e58",
                        lw=1.3, marker="o" if len(history) < 10 else None, ms=4)
            ax.axhline(run["tolerance"], ls="--", color=".4", lw=.8)
            ax.set(ylim=(1e-7, .4), xlabel="IPF sweep", title=f"$T = {run['steps']}$")
            ax.set_yticks([1e-1, 1e-3, 1e-5, 1e-7])
            ax.minorticks_off()
        axes[0].set_ylabel("Maximum error")
        fig.savefig(destination)
        plt.close(fig)


def main():
    report = OUT.parent / "report"
    report.mkdir(exist_ok=True)
    source = Path(__file__).with_suffix(".typ")
    with TemporaryDirectory(dir=source.parent) as work:
        chart = Path(work) / "convergence.svg"
        convergence_chart(chart)
        typst.compile(str(source), root=str(OUT.parent),
                      sys_inputs={"chart": chart.relative_to(source.parent).as_posix()},
                      output=str(report / "Report.pdf"))


if __name__ == "__main__":
    main()
