"""Build Report.pdf from the saved result tables, so no number is typed by hand.

Run from the project root:  python -m report.build_report
"""
from vqc.config import FIGURES, ROOT
from vqc.pdf import figure, scientific, write_pdf
from vqc.reporting import load_table


def main():
    """Fill the report text with measured numbers and print it to PDF."""
    enc, opt, exp = load_table("encoding_comparison"), load_table("optimization_failure"), load_table("expressivity_limits")
    depth, shots, four, cls = (load_table(n) for n in ("depth_and_readout", "shot_noise", "fourier_spectrum", "classification"))
    m = enc["models"]
    run = {(r["target"], r["design"], r["depth"]): r for r in depth["runs"]}
    med = lambda *key: run[key]["median"]
    names = {"A": ("Separate angles", "joint $Z \\otimes Z$", "$\\cos(\\theta+w)\\cos\\varphi$", "$7/30-\\pi/16 \\approx 0.037$"),
             "B": ("One Bloch copy", "$Z$", "$z\\cos w - x\\sin w$", "$2/5$ for every $w$"),
             "C": ("Two Bloch copies", "joint $Z \\otimes Z$", "$z(z\\cos w - x\\sin w)$", "$0$ at $w=-\\pi/2$"),
             "C-local": ("Two Bloch copies", "$Z$ on wire 0 only", "$z\\cos w - x\\sin w$", "$2/5$ for every $w$")}
    show = lambda v: scientific(v) if v < 1e-3 else f"{v:.3f}"
    rows = "".join(f"<tr><td><b>{k}</b></td><td>{e}</td><td>{r}</td><td>{f}</td><td>{b}</td><td>{show(m[k]['test_mse_from_zero'])}</td>"
                   f"<td>{show(m[k]['best'])} / {show(m[k]['worst'])}</td><td>{cls[k]['accuracy']:.1%}</td></tr>"
                   for k, (e, r, f, b) in names.items())
    shot_rows = "; ".join(f"{r['shots']:,} shots: {r['mse_at_solution']:.5f} (theory {r['theory']:.5f})" for r in shots)
    body = rf"""
<h1>Learning a Spherical Harmonic with Variational Quantum Circuits</h1>
<p class="sub">Yeabsra · iCog-Labs training, Variational Quantum Circuits for Quantum Neural Networks · December 2026 · all results from an ideal simulator</p>
<p class="key"><b>Result.</b> The target is $f=xz$, a spherical harmonic of degree two. Two copies of the Bloch encoding with a joint readout learn it to a
test error of {scientific(m['C']['test_mse_from_zero'])}. One copy cannot learn it at any depth, which is proved below. Even the circuit that <i>can</i> represent the target fails from
about one third of random starts, so expressivity and trainability are separate questions.</p>

<h2>1. How the circuit works</h2>
<p>A variational quantum circuit has three parts. The <b>encoding</b> turns the input into a quantum state. The <b>ansatz</b> is a set of gates with trainable
angles $w$. The <b>measurement</b> gives +1 or −1 on each trial, and the average score is the prediction. A classical optimizer changes $w$ to reduce the
mean squared error. A direction on the sphere is $x=\sin\theta\cos\varphi,\ y=\sin\theta\sin\varphi,\ z=\cos\theta$. The <b>Bloch encoding</b>
$R_Z(\varphi)R_Y(\theta)|0\rangle$ stores exactly this direction in one qubit, because the average scores of $X,Y,Z$ are $x,y,z$.
<b>Angle encoding</b> instead puts $\theta$ and $\varphi$ on two separate qubits.</p>
{figure(FIGURES / "circuit_diagrams.png", "Figure 1. The three circuits compared. Blue: encoding. Orange: the trainable gate. Grey: measurement.", "92%")}
<p>Gradients use the <b>parameter-shift rule</b>, which is exact and needs only two extra circuit runs per parameter; the chain rule then gives the loss gradient:</p>
$$\frac{{\partial f}}{{\partial w}}=\frac{{f(w+\pi/2)-f(w-\pi/2)}}{{2}},\qquad \frac{{\partial L}}{{\partial w}}=\frac{{1}}{{N}}\sum_i 2\,(f_i-y_i)\,\frac{{\partial f_i}}{{\partial w}}$$

<h2>2. Mathematical analysis</h2>
<p><b>Claim 1: one Bloch copy cannot represent $xz$.</b> The encoded state is $\rho=\frac{{1}}{{2}}(I+xX+yY+zZ)$. Every later gate $U$ and measurement $M$ combine into one
fixed matrix $A=U^\dagger MU$, and the trace is linear, so</p>
$$f=\mathrm{{Tr}}(\rho A)=a+bx+cy+dz .$$
<p>At a point and its opposite, the $x,y,z$ terms cancel, so the average of $f$ over the pair is always $a$. For $xz$ this average is $0$ at the poles but $1/2$ at
$\pm(1,0,1)/\sqrt{{2}}$. No constant $a$ equals both. ∎ Extra gates only change $a,b,c,d$. With a single Pauli readout, $a=0$ and $b^2+c^2+d^2=1$; since $xz$ is
orthogonal to $x,y,z$, the error is $\frac{{1}}{{3}}+\frac{{1}}{{15}}=0.4$ for <i>every</i> setting and depth.</p>
<p><b>Claim 2: two copies are enough.</b> For $\rho\otimes\rho$, averages multiply: $\langle X\otimes Z\rangle=x\cdot z$. In general $n$ copies give polynomials of degree
at most $n$, a space of dimension $(n+1)^2$. The simulated features have rank {', '.join(str(v) for v in exp['feature_rank'].values())} for 1 to 4 copies, as predicted.</p>
<p><b>The three circuits.</b> $R_Y(w)$ before a $Z$ measurement turns $z$ into $z\cos w-x\sin w$. This gives the scores in Table 1. Model C equals $xz$ exactly at $w=-\pi/2$.
Model A is not a proper function on the sphere: at the north pole it returns $\cos w\cos\varphi$, which changes with $\varphi$ although the pole is a single point.</p>
<p><b>Training landscape of C.</b> Averaging over the sphere with $\langle z^4\rangle=\frac{{1}}{{5}}$ and $\langle x^2z^2\rangle=\frac{{1}}{{15}}$ gives</p>
$$L(w)=\frac{{\cos^2 w}}{{5}}+\frac{{(1+\sin w)^2}}{{15}},\qquad L'(w)=\frac{{2}}{{15}}\cos w\,(1-2\sin w).$$
<p>The global minimum is $w=-\pi/2$, but $w=+\pi/2$ (the answer $-xz$) is a second, local minimum with error $4/15$. The hills between them are at $\pi/6$ and
$5\pi/6$, so starts in that interval, <b>one third of the circle</b>, should fall into the trap.</p>

<h2>3. Experiments</h2>
<p><b>Setup.</b> PennyLane state-vector simulator, data seed 7. Sampling $z$ uniformly in $[-1,1]$ avoids crowding the poles.
The main comparison uses 64 directions plus their reflections across $x=0$, 1,024 held-out directions and 20 full-batch gradient updates at learning rate 1.
The random-start failure study and depth sweep use 100 updates. The depth sweep uses 128 independent training directions.</p>
<p class="caption">Table 1. Results on $xz$. Always predicting 0 has test MSE {enc['zero_predictor_mse']:.3f}. The last column is the classification extension (is $xz>0$?), trained with binary cross-entropy for 50 updates per start. We select the lowest training loss across five starts.</p>
<table><tr><th></th><th>Encoding</th><th>Readout</th><th>Score</th><th>Lowest exact error</th><th>Test MSE from w = 0</th><th>Best / worst of 20 random starts</th><th>Sign accuracy</th></tr>{rows}</table>
{figure(FIGURES / "encoding_comparison.png", "Figure 2. Left: only model C keeps improving. Right: the exact error of each circuit at every angle; B and C-local are flat at 0.4.", "88%")}
<p><b>Encoding.</b> C learns the target and B stays at its proven limit. Measuring only one qubit of C gives the same scores as B, so <b>a second copy helps only if the measurement uses
it</b>. A beats B because its best score, $\cos\theta\cos\varphi$, has the same sign as $xz$ but the wrong size. That is why it classifies {cls['A']['accuracy']:.0%} of points correctly
while its regression error stays near 0.037. Good accuracy alone does not show that the function was learned.</p>
<p><b>Degree and copies.</b> With the best possible linear readout, $n$ copies fit every target of degree at most $n$ to numerical precision and explain essentially none of a higher-degree
target (Figure 3). For $xyz$, three copies with an $X\otimes Y\otimes Z$ readout are exact.</p>
<div class="row wide-right">{figure(FIGURES / "expressivity_limits.png", "Figure 3. Fraction of the target left unexplained.")}
{figure(FIGURES / "optimization_failure.png", "Figure 4. Left: a good and a bad start. Right: the grey zone is the predicted trap.")}</div>
<p><b>Explaining one failure.</b> From $w=+\pi/2$ model C never moves (test MSE {opt['mirrored']['from_plus_half_pi_test_mse']:.3f}). On mirrored data the gradients of each pair cancel exactly.
Mirroring is not the whole cause, however: {opt['mirrored']['stuck']} of {opt['mirrored']['random_starts']} random starts get stuck on mirrored data and {opt['independent']['stuck']} of
{opt['independent']['random_starts']} on independent data, close to the predicted one third. Without mirroring the trap only shifts, here to $w={opt['independent']['from_plus_half_pi_w']:.2f}$. This is an
<b>optimization failure</b>, since the same circuit reaches zero error from other starts. The practical fix is to use several random starts.</p>
<p><b>Depth and measurement.</b> With general rotation layers, one copy stays near 0.4 at depths 1, 2 and 3 (median {med('xz','one copy, Z',1):.2f}, {med('xz','one copy, Z',2):.2f}, {med('xz','one copy, Z',3):.2f}).
Two copies with $Z\otimes Z$ also fail at depth 1 ({med('xz','two copies, ZZ',1):.2f}): the final CNOT turns $Z\otimes Z$ into $I\otimes Z$, a one-qubit readout. At depth 2 the
median drops to {scientific(med('xz','two copies, ZZ',2))}, and the same design also learns $xy$, which the one-angle model C cannot reach. Depth 3 adds parameters but, within the same
{depth['steps']} updates, gives a higher median ({scientific(med('xz','two copies, ZZ',3))}).</p>
<p><b>Finite shots.</b> A real device averages a limited number of trials. At the exact solution, the expected error is $\frac{{14}}{{15}}/\mathrm{{shots}}$. Measured: {shot_rows}.</p>

<h2>4. The same idea on a circle: Fourier spectrum</h2>
<p>The generator $Y/2$ of $R_Y(u)=e^{{-iuY/2}}$ has eigenvalues $\pm\frac{{1}}{{2}}$. Their differences give the allowed frequencies $0,\pm1$ for one encoding. With $n$ parallel encodings,</p>
$$f(u)=\sum_{{k=-n}}^{{n}}c_k(w)\,e^{{iku}},\qquad \mathrm{{for\ example}}\quad \cos^2u=\frac{{1+\cos 2u}}{{2}}\ \ (n=2).$$
<p>The encoding fixes <i>which</i> frequencies exist; the ansatz and the measurement set their coefficients $c_k$. Simulated spectra agree: two encodings reach frequency 2 with a joint readout,
or with a CNOT followed by a one-qubit readout, but not when one qubit is read directly. Fitting a target with frequencies 0 to 3 leaves an error of {four['fit_mse']['1']:.4f} with one encoding,
{four['fit_mse']['2']:.4f} with two, and zero to numerical precision with three. Spherical degree plays the role that frequency plays on the circle.</p>
{figure(FIGURES / "fourier_spectrum.png", "Figure 5. Left: frequencies opened by each design (0 means absent). Right: best fits with one, two and three encodings.", "84%")}

<h2>5. Conclusions and limits</h2>
<ul><li>The <b>encoding</b> sets the highest degree, the <b>ansatz and readout</b> decide which functions of that degree are reachable, and the <b>optimizer</b> decides whether they are found.</li>
<li>A bad loss curve does not prove a circuit is too weak. A proof (claim 1) or an exact solution (claim 2) is needed to tell the cases apart.</li>
<li>These circuits are small and easy to simulate classically, so nothing here shows a quantum advantage. Hardware noise was not studied.</li></ul>
<p><b>Reproduce:</b> <code>python -m experiments.run_all</code>, then <code>python -m report.build_report</code>. <b>Use of AI:</b> an LLM coding assistant helped write the code, experiments and report text.
<b>References:</b> workshop slides and training plan; Schuld, Sweke and Meyer, Phys. Rev. A 103, 032430 (2021); Schuld et al., Phys. Rev. A 99, 032331 (2019); NIST DLMF §14.30.</p>
"""
    write_pdf("Learning a Spherical Harmonic with Variational Quantum Circuits", body, ROOT / "report" / "Report.pdf")


if __name__ == "__main__":
    main()
