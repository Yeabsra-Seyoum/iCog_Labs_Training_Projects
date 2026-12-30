#set document(title: "A Schrödinger Bridge on Four States")
#set page(paper: "a4", margin: (x: 31mm, y: 25mm), numbering: "1")
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: .68em, first-line-indent: 1.4em)
#set heading(numbering: "1.1")
#show heading: set text(font: "New Computer Modern")
#show heading.where(level: 1): set text(size: 15pt)
#show heading.where(level: 2): set text(size: 12pt)
#show figure.caption: set text(size: 10pt)
#set math.equation(numbering: "(1)")
#let run(name) = json("../evidence/" + name + ".json")
#let base = run("baseline")
#let balanced = run("balanced")
#let longer = run("longer")
#let q(i,j) = calc.round(base.joint.at(i).at(j), digits: 6)
#let residual(name, digits) = calc.round(run(name).history.last(), digits: digits)
#let pct(x) = str(calc.round(100*x, digits: 2)) + "%"
#let err(x) = {
  let e = calc.floor(calc.log(x))
  let m = calc.round(x / calc.pow(10, e), digits: 3)
  $#m times 10^(#e)$
}

#align(center)[
  #text(20pt)[A Schrödinger Bridge on Four States]
]
#v(4pt)
#block(inset: (x: 16pt))[
  #set text(size: 10pt)
  #align(center)[*Abstract*]
  A nearest-neighbour walk on four states places only 6.25% of its mass at the
  right endpoint after three steps. We seek the smallest change in path law,
  measured by relative entropy, that raises this probability to 60% while
  preserving the initial distribution. Iterative proportional fitting reaches
  the prescribed tolerance in six sweeps. With only two steps, the same target
  is impossible. A second target at the limit of reachability illustrates why
  the residual alone cannot establish infeasibility.
]

= The reference walk

Consider ten walkers on the line $A, B, C, D$, five starting at $A$ and five
at $B$ \[1\]. Each walker moves to each available neighbour with probability
$1/4$ and otherwise stays in place. In this order the transition matrix and
the two prescribed marginal distributions are
$ K = 1/4 mat(3,1,0,0; 1,2,1,0; 0,1,2,1; 0,0,1,3), quad
  u = (0.5,0.5,0,0), quad v = (0,0,0.4,0.6). $
After three steps the reference distribution is
$u K^3 = (0.4375, 0.328125, 0.171875, 0.0625)$.
The expected number of walkers at $D$ is therefore $0.625$. Six can reach
$D$ if four follow $A B C C$, one follows $A B C D$ and five follow $B C D D$.
This assignment establishes feasibility but leaves open how to choose among
all admissible path laws.

= Reduction to an endpoint problem

Let $R$ denote the reference path law and $P$ a candidate with marginals
$u$ and $v$ at times $0$ and $T$. Write $M_(i j) = u_i (K^T)_(i j)$ for the
reference endpoint joint, where $T$ denotes a power, and $Q$ for the
corresponding joint under $P$. Conditioning on the two endpoints gives
the relative entropy decomposition \[2\]
$ D(P parallel R) = D(Q parallel M) +
  sum_(i,j: Q_(i j)>0) Q_(i j) D(P_(i j) parallel R_(i j)). $
Here $P_(i j)$ and $R_(i j)$ are the conditional laws of the entire route
from $i$ to $j$. For fixed $Q$, setting these laws equal makes the sum
vanish. It remains to minimise $D(Q parallel M)$ subject to the row and
column constraints. Any positive mass where $M_(i j)=0$ would give
infinite relative entropy.

The reduction also explains the form of the numerical updates. At an
interior solution, differentiating the endpoint objective with row and
column multipliers $alpha_i$ and $beta_j$ gives
$ ln (Q_(i j) / M_(i j)) + 1 = alpha_i + beta_j. $
Exponentiation gives $Q_(i j) = a_i M_(i j) b_j$ for positive factors
$a_i$ and $b_j$. Each factor acts on a single row or column, so the
solver can enforce one marginal at a time.

#pagebreak()
= Numerical method

The NumPy solver checks the dimensions, nonnegativity, finiteness and
normalisation of the inputs, and requires a positive integer horizon.
It removes rows and columns with zero prescribed mass. For $T=3$ only
rows $A,B$ and columns $C,D$ remain. The reference and fitted blocks are
$ M_"active" = 1/128 mat(7,1; 15,7), quad
  Q_"active" approx mat(#q(0,2), #q(0,3) ; #q(1,2), #q(1,3)). $

== Iterative proportional fitting

Starting with the retained block of $M$, each sweep rescales the rows
and then the columns. For active indices the updates are
$ hat(Q)_(i j) = u_i Q_(i j) / (sum_k Q_(i k)), quad
  Q_(i j)^"+" = v_j hat(Q)_(i j) / (sum_k hat(Q)_(k j)). $
Column scaling can disturb the row sums. After each full sweep the solver
therefore computes the maximum absolute discrepancy across both marginals.
The first sweep leaves an error of #residual("one_sweep", 5). The sixth reduces it to
#err(base.start_error), below the tolerance of $10^(-6)$. If 200 sweeps
elapse without convergence, the solver returns the last iterate and its
residual history.

== Sampling a route

First draw $(i,j)$ from $Q$. At state $x$ with $n$ steps remaining,
the conditional probability of moving to $y$ is
$ (K_(x y) (K^(n-1))_(y j)) / ((K^n)_(x j)). $
The numerator accounts for the next move and all possible continuations
to $j$. For example, a walker starting at $B$ and bound for $D$ in three
steps stays at $B$ with probability $2/7$ and moves to $C$ with probability
$5/7$. Moving to $A$ would leave too few steps to reach $D$.

= Controlled comparisons

Both experiments retain the initial distribution, kernel and stopping
rule. The first lowers the demand at $D$. The second allows one extra
step. Table 1 gives absolute marginal errors and the fraction of *all*
paths that start at $A$ and finish at $D$.

#figure(
  {
    set text(size: 10pt)
    table(columns: (auto, auto, auto, auto, auto, auto, auto),
      align: (left, right, right, right, right, right, right),
      stroke: none, inset: (x: 5pt, y: 4pt),
      table.hline(stroke: .8pt),
      [Case], [$T$], [$v_D$], [Start error], [End error], [Sweeps], [$Q_(A D)$],
      table.hline(stroke: .4pt),
      ..(base, balanced, longer).map(r => (
        [#(upper(r.case.slice(0,1)) + r.case.slice(1))], [#r.steps], pct(r.demand_D),
        err(r.start_error), err(r.end_error), [#r.sweeps], pct(r.A_to_D)
      )).flatten(),
      table.hline(stroke: .8pt))
  },
  caption: [Endpoint fits for the three converged experiments.])

#pagebreak()
== Effect of the target and horizon

Lower demand at $D$ should reduce the share supplied by $A$, the more
distant start. Five $A B C C$ and five $B C D D$ routes already satisfy
the balanced target. The fitted $A$-to-$D$ mass falls from #pct(base.A_to_D)
to #pct(balanced.A_to_D), as predicted.

With four steps, a walker from $A$ can pause once and still reach $D$.
Every three-step route also admits a final stay. The extra step raises
$Q_(A D)$ to #pct(longer.A_to_D) and reduces the sweep count by one.
At time two, the mass at $C$ falls from #pct(base.C_round2) to
#pct(longer.C_round2). Walkers can now cross $C$ later in the journey.

= Feasibility and convergence

With $T=2$, only the half of the population starting at $B$ can reach $D$.
The solver rejects the 60% target before fitting. A maximum-flow check
also detects competition for a common supply. In one test, two destinations
each request 30% from the same 40% of starting mass. Both individual bounds
pass, yet the network can route only 80% of the total.

For the balanced target, five $A B C$ and five $B C D$ routes suffice.
This forces $Q_(B C)=0$ even though $M_(B C)>0$. Each finite scaling
preserves that positive entry, so the error decays slowly. It falls from
#residual("boundary_20", 5) after 20 sweeps to #residual("boundary_200", 6) after 200.

#figure(image(sys.inputs.at("chart"), width: 96%),
  caption: [Residuals for the balanced target on a logarithmic scale.
  The dashed line marks $10^(-6)$. The horizontal scales differ.])

== Verification and limitations

Of 20,000 baseline paths drawn with seed 42, #pct(base.empirical.last().last())
ended at $D$. All moves were legal and all paths reached their sampled
destinations. The tests check seeded replay and compare intermediate
marginals with an enumeration of all 256 routes. For rare transitions,
dense matrix powers can underflow. The solver checks Boolean reachability
to detect lost support. Logarithmic arithmetic would extend its range.

#block[
  #set text(size: 9.5pt)
  #set par(first-line-indent: 0pt, leading: .4em)
  *References* \
  \[1\] iCog Labs. _Schrödinger Bridges Intern Workbook_, pp. 2–12. \
  \[2\] Y. Chen, T. T. Georgiou and M. Pavon. _Stochastic Control Liaisons_,
  arXiv:2005.10963, §§4 and 7. \
  \[3\] V. De Bortoli et al. _Diffusion Schrödinger Bridge with Applications
  to Score-Based Generative Modeling_. NeurIPS, 2021. Figure 3 informed the notebook discussion.

  *AI disclosure.* OpenAI Codex generated the code, tests, analysis and report,
  and ran the verification commands. The numerical records are in `evidence/`.
]
