"""Typeset the three-page Track A report from saved experiment records."""
import json
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from .plots import INK, TEAL
from .run_all import OUT


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


class Page:
    def __init__(self, number, section, title):
        self.fig = plt.figure(figsize=(8.27, 11.69))
        self.text(.945, f"iCog Labs    /    AI Internship     +     Track A                         {section.upper()}", 10, TEAL, True)
        self.text(.902, title, 23, INK, True)
        self.text(.055, "FINITE-STATE SCHRÖDINGER BRIDGES", 9, TEAL, True)
        self.fig.text(.92, .055, f"{number:02}   /   03", ha="right", va="top", color=INK)

    def text(self, y, message, size=11, color=INK, bold=False, **opts):
        self.fig.text(.08, y, message, size=size, color=color, va="top",
                      weight="bold" if bold else "normal", linespacing=1.4, **opts)

    def paragraph(self, y, message):
        self.text(y, fill(message, 84))

    def heading(self, y, message):
        self.text(y, message, 13, TEAL, True)

    def image(self, top, name, height):
        ax = self.fig.add_axes([.074, top-height, .852, height])
        ax.imshow(plt.imread(OUT / f"{name}.png"))
        ax.axis("off")

    def save(self, pdf):
        pdf.savefig(self.fig)
        plt.close(self.fig)


def main():
    destination = OUT.parent / "report" / "Report.pdf"
    destination.parent.mkdir(exist_ok=True)
    base, balanced, longer = map(read, ("baseline", "balanced", "longer"))
    with PdfPages(destination, metadata={"Title": "Finite-state Schrödinger bridges"}) as pdf:
        p = Page(1, "Method", "How can six walkers reach D?")
        p.paragraph(.84, "Start with five walkers at A and five at B on a line A–B–C–D. Each round, each available neighbor receives a quarter of the current probability. The rest stays put. After three rounds this walk sends only 6.25% to D. We want 60% there and 40% at C while keeping the initial split.")
        p.image(.75, "flow", .227)
        p.text(.51, "01   /   Width measures probability flow. Each color identifies the next state.", 10, TEAL)
        p.heading(.465, "Which paths should change?")
        p.paragraph(.431, "The Schrödinger bridge minimizes the relative entropy of the new path law P against the reference R subject to both endpoints. Group paths by start i and finish j. Write Q for their new endpoint joint and M for the reference joint. The KL chain rule separates the cost into two terms.")
        p.text(.339, r"$D(P\Vert R) = D(Q\Vert M) + \sum_{i,j} Q_{ij}\,D(P_{ij}\Vert R_{ij})$", 15, TEAL)
        p.paragraph(.281, "Here the subscripts denote conditional path laws. Keeping the reference conditional paths makes the second term zero. This reduces the search to a table with one entry per endpoint pair [1]. Unsupported pairs must stay zero or the divergence becomes infinite.")
        p.heading(.188, "Fitting the table")
        p.paragraph(.155, "Multiply each row of the three-step transition matrix by its initial mass. Clear zero targets, normalize each active row to its request and repeat for columns. Check the larger of the two maximum absolute errors after each full sweep. Stop at 10⁻⁶ or return the last iterate at the cap of 200.")
        p.save(pdf)

        p = Page(2, "Results", "More time changes the pairing")
        p.paragraph(.84, "The baseline fit sends 23.12% of all walkers from A to D. Lower demand at D should reduce this share. A fourth move should raise it because A can afford a stay and still reach D. Both comparisons keep the kernel, start and stopping rules fixed. Each changes one input.")
        p.image(.758, "comparison", .215)
        p.text(.529, "02   /   The dotted line marks tolerance. The two three-round histories nearly coincide.", 10, TEAL)
        table = ["Run          T    D goal    Start error    End error   Sweeps    A → D"]
        for r in (base, balanced, longer):
            table.append(f"{r['case']:<12} {r['steps']}    {r['demand_D']:6.0%}    {r['start_error']:11.3e}  "
                         f"{r['end_error']:11.3e}   {r['sweeps']:6}   {r['A_to_D']:6.2%}")
        p.text(.482, "\n".join(table), 10.5, family="monospace")
        p.heading(.378, "What explains the change?")
        p.paragraph(.344, "A balanced target can use five ABCC and five BCDD routes. The fitted law spreads the traffic across more routes, with A supplying 17.81% of total mass to D. For the longer horizon, a final stay extends every baseline path legally. Access to D becomes less dependent on the start, and fitting takes one fewer sweep.")
        p.paragraph(.232, f"The effect is visible before the finish. In round two, C holds {base['C_round2']:.2%} of baseline mass but only {longer['C_round2']:.2%} with four rounds. We compute this by mixing conditional state probabilities over the fitted pairs. For each pair, multiply the probability of reaching the state by the probability of finishing from there, then normalize across states.")
        p.text(.108, "Evidence    /    experiments.csv   ·   baseline.json   ·   balanced.json   ·   longer.json", 10, TEAL)
        p.save(pdf)

        p = Page(3, "Validation", "When should fitting stop?")
        p.heading(.843, "Support can rule out a request immediately")
        p.paragraph(.809, "At two rounds, only B can supply D. The 60% request exceeds the available 50%. A stronger check handles competition between destinations. In a separate test, two 30% requests depend on the same 40% supply. Each passes alone. A maximum-flow calculation certifies that only 80% of the full unit can be routed.")
        p.heading(.698, "A feasible request can still reach the cap")
        p.paragraph(.665, "Five ABC and five BCD routes solve the two-round balanced case. This forces the B-to-C endpoint mass to zero even though the reference supports it. Positive scaling only approaches this boundary. Error drops from 0.01242 at 20 sweeps to 0.001249 at 200. The one-sweep baseline also stops early with error 0.10595.")
        p.image(.567, "extensions", .20)
        p.text(.359, "03   /   Slow boundary convergence and a continuous analogue with fixed endpoints [2].", 10, TEAL)
        p.heading(.317, "Sampling and verification")
        p.paragraph(.284, f"Draw a pair, then weight each next move by the remaining chance of reaching its finish. Of 20,000 baseline draws with seed 42, {base['empirical'][-1][-1]:.2%} finish at D. All sampled moves and endpoints passed checks. Tests also replay the seed and verify time marginals by enumerating 256 routes. Dense powers can underflow for rare events. A log-domain implementation would extend the usable range.")
        p.text(.155, "Sources and assistance", 11, TEAL, True)
        p.text(.131, "iCog workbook, pp. 2–12, for fixtures, exercises, Brownian demo and benchmarks.\n[1] Chen, Georgiou & Pavon, arXiv 2005.10963, §§4 and 7, endpoint scaling.\n[2] De Bortoli et al., NeurIPS 2021, Figure 3, diffusion comparison in the notebook.\nOpenAI Codex generated code, tests, analysis and prose and ran the checks above.", 9)
        p.save(pdf)


if __name__ == "__main__":
    main()
