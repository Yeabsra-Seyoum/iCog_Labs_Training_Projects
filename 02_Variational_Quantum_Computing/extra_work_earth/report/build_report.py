"""Build Earth_Report.pdf from the saved Earth results.

Run from the project root:  python -m extra_work_earth.report.build_report
"""
from extra_work_earth.earth.constants import FIGURES, ROOT, TABLES
from vqc.pdf import figure, scientific, write_pdf
from vqc.reporting import load_table


def main():
    """Fill the report text with measured numbers and print it to PDF."""
    shape, grav, quantum = (load_table(n, TABLES) for n in ("shape_layers", "gravity_everywhere", "quantum_earth"))
    err, low, high = shape["max_error_m"], grav["geoid_low"], grav["geoid_high"]
    power = grav["geoid_power_m2_by_degree"]
    share = lambda l: f"{power[l] / sum(power):.0%}"
    where = lambda p: f"{abs(p['lat']):.0f}°{'N' if p['lat'] > 0 else 'S'}, {abs(p['lon']):.0f}°{'E' if p['lon'] > 0 else 'W'}"
    rows = "".join(f"<tr><td>{r['copies']}</td><td>{(r['copies'] + 1) ** 2}</td><td>{r['floor_rms_m']:.2f} m</td><td>{r['test_rms_m']:.2f} m</td>"
                   f"<td>{r['floor_explained']:.0%}</td></tr>" for r in quantum["rows"])
    body = rf"""
<h1>Extra Work: Representing the Earth Mathematically, and with Qubits</h1>
<p class="sub">Yeabsra · iCog-Labs training, Variational Quantum Computing · December 2026</p>
<p class="key"><b>The crucial idea.</b> Any smooth pattern on a globe is a sum of spherical harmonics, and each harmonic has a <b>degree</b> $\ell$: low degrees are continent-sized shapes, high
degrees are fine detail. A quantum circuit that prepares the same direction on $n$ qubits can produce degrees up to $n$ and no higher. So <b>the number of qubit copies is the resolution of the
Earth model</b>. The round Earth needs none, the flattened Earth needs exactly two, and its uneven gravity needs one more copy for every extra degree of detail.</p>

<h2>1. Building the Earth in three layers</h2>
<table><tr><th>Layer</th><th>What it adds</th><th>Size of the effect</th><th>Degrees</th><th>Copies needed</th></tr>
<tr><td>1. Sphere</td><td>Every point at the mean radius</td><td>{shape['mean_radius_m'] / 1000:,.1f} km radius</td><td>0</td><td>0 (a constant)</td></tr>
<tr><td>2. Ellipsoid</td><td>Rotation flattens the poles</td><td>{shape['bulge_km']:.1f} km difference</td><td>0 and 2</td><td>2, exact</td></tr>
<tr><td>3. Geoid</td><td>Uneven mass bends sea level</td><td>{low['height_m']:.0f} m to +{high['height_m']:.0f} m</td><td>2, 3, 4, …</td><td>$n$ copies reach degree $n$</td></tr></table>
{figure(FIGURES / "earth_layers_3d.png", "Figure 1. The three layers in 3-D. The flattening is exaggerated 60 times. The geoid keeps its round shape, and color shows its height (red high, green average, violet low).", "80%")}
<p><b>Layer 1: the sphere.</b> With a fixed radius $R$, two angles name every place: $\theta=90°-\mathrm{{latitude}}$ and $\varphi=\mathrm{{longitude}}$.</p>
$$x=R\sin\theta\cos\varphi,\qquad y=R\sin\theta\sin\varphi,\qquad z=R\cos\theta .$$
<p>One qubit in the state $R_Z(\varphi)R_Y(\theta)|0\rangle$ stores the same direction, with $\langle X\rangle,\langle Y\rangle,\langle Z\rangle$ as its unit coordinates. The Bloch sphere is a small globe.</p>
<p><b>Layer 2: the ellipsoid.</b> The equatorial radius is $a=6378.137$ km and the polar radius is $b=6356.752$ km (WGS84). A point on the surface satisfies $(x^2+y^2)/a^2+z^2/b^2=1$. Writing
$u=\cos\theta$ for the unit coordinate, the distance $r$ from the center obeys</p>
$$\frac{{1}}{{r^2}}=\frac{{1}}{{a^2}}+\left(\frac{{1}}{{b^2}}-\frac{{1}}{{a^2}}\right)u^2,\qquad u^2=\langle Z\otimes Z\rangle\ \ \mathrm{{on\ two\ copies}} .$$
<p>This is exact, with no approximation: $1/r^2$ is a constant plus a degree-two term. One copy only offers $u$, never $u^2$.</p>
<div class="row">{figure(FIGURES / "shape_layers.png", "Figure 2. One copy is no better than a sphere. Two copies draw the true curve.")}
<div><p>We fitted $1/r^2=c_0+c_1\cdot\mathrm{{score}}$ to 500 random directions. Largest radius error:</p>
<ul><li>sphere: {err['sphere'] / 1000:.1f} km</li><li>one copy: {err['one_copy'] / 1000:.1f} km</li><li>two copies: {scientific(err['two_copies'])} m, which is rounding error</li></ul>
<p>The two fitted numbers give back $a={shape['learned_a_m'] / 1000:.3f}$ km and $b={shape['learned_b_m'] / 1000:.3f}$ km, so the circuit recovers the size and flattening of the Earth from the data.</p></div></div>

<h2>2. Layer 3: gravity everywhere</h2>
<p>Outside the Earth, the gravitational potential solves the Laplace equation, and its solutions are spherical harmonics that fade with distance. Adding the effect of rotation gives</p>
$$W(r,\theta,\varphi)=\frac{{GM}}{{r}}\sum_{{\ell,m}}\left(\frac{{a}}{{r}}\right)^{{\ell}}c_{{\ell m}}Y_{{\ell m}}(\theta,\varphi)+\frac{{1}}{{2}}\omega^2r^2\sin^2\theta,\qquad g=|\nabla W| .$$
<p>The numbers $c_{{\ell m}}$ come from <b>EGM96</b>, a NASA/NIMA model built from satellite tracking and surface gravity data. We use its degrees 0 to {grav['max_degree']}. The <b>geoid</b> is the surface of equal $W$ that
matches mean sea level. Its height above the ellipsoid follows from the difference between the real field and the field of a perfect ellipsoid:</p>
$$N(\theta,\varphi)\approx R\sum_{{\ell\geq 2}}\sum_m\left(c_{{\ell m}}-c_{{\ell m}}^{{\mathrm{{ellipsoid}}}}\right)Y_{{\ell m}}(\theta,\varphi).$$
{figure(FIGURES / "gravity_and_geoid.png", "Figure 3. Left: gravity is weakest at the equator and strongest at the poles. Middle and right: two sides of the geoid that remains after the ellipsoid is removed.", "96%")}
<p><b>Checks against published values.</b></p>
<ul><li>The perfect-ellipsoid potential is constant over the whole surface: {grav['normal_potential_mean']:,.4f} m²/s², against the WGS84 value of {grav['wgs84_potential']:,.4f}.</li>
<li>Its gravity agrees with the exact Somigliana formula to {scientific(grav['max_error_vs_somigliana_m_s2'])} m/s² at every grid point.</li>
<li>With the real field, gravity averages {grav['gravity_equator_mean']:.3f} m/s² near the equator and {grav['gravity_poles_mean']:.3f} m/s² near the poles.</li>
<li>The deepest low is {low['height_m']:.0f} m at {where(low)}, south of India, and the highest point is +{high['height_m']:.0f} m at {where(high)}, near New Guinea. Both are known features of the geoid.</li></ul>

<h2>3. Teaching the geoid to a quantum circuit</h2>
<ol><li><b>Encode.</b> Prepare the direction (latitude, longitude) as the same Bloch state on $n$ qubits.</li>
<li><b>Transform.</b> Apply {quantum['layers']} trainable layers of one-qubit rotations and CNOT gates.</li>
<li><b>Measure.</b> Give each of the $2^n$ outcomes a trainable weight. The prediction is the weighted average $N=\sum_k c_k\,p_k(\theta,\varphi)$.</li>
<li><b>Train.</b> Minimize the squared error on {quantum['train_points']} area-uniform points with the Adam optimizer, then test on {quantum['test_points']:,} new points.</li></ol>
<p><b>Why a limit exists.</b> The score is linear in $\rho^{{\otimes n}}$, and each copy contributes at most one factor of $x$, $y$ or $z$. The output is therefore a polynomial of degree at most $n$,
a space with $(n+1)^2$ harmonics. Harmonics are orthogonal, so whatever the geoid contains above degree $n$ is an error that no training can remove:</p>
$$\mathrm{{RMS}}_{{\min}}(n)=\sqrt{{\frac{{1}}{{4\pi}}\sum_{{\ell>n}}\sum_m N_{{\ell m}}^2}} .$$
<div class="row"><div><table><tr><th>Copies</th><th>Harmonics</th><th>Proven floor</th><th>Trained, test</th><th>Most that can be explained</th></tr>{rows}</table>
<p>The trained circuits land within {max(r['test_rms_m'] / r['floor_rms_m'] - 1 for r in quantum['rows']):.0%} of the floor. The small gap comes from training and testing on finite samples. The floor is an average over the whole sphere.</p></div>
{figure(FIGURES / "error_vs_copies.png", "Figure 4. Trained circuits follow the proven floor.")}</div>
{figure(FIGURES / "quantum_geoid_globes.png", "Figure 5. The real geoid and what 2, 3 and 4 copies can draw. Three copies already show the low south of India and the high near New Guinea.", "100%")}
<p><b>Reading the result.</b> One copy explains nothing, because the geoid has no degree-one part when the origin is the Earth's center of mass. Degree two holds {share(2)} of the geoid's power and degree three holds
{share(3)}, so the third copy brings the largest gain. After that the gains slow down: explaining 99% of this degree-{grav['max_degree']} geoid would take {quantum['copies_for_99_percent']} copies.</p>

<p><b>How a globe is drawn.</b> For each grid point, turn $(\theta,\varphi)$ into $x,y,z$ with the layer 1 formula, color it by its value, and add coastlines the same way. The globe stays round because the real bumps, about 100 m on a radius of 6,371 km, are far too small to see. The file <code>results/figures/gravity_rotating.gif</code> shows the whole Earth turning, colored by where gravity is stronger or weaker than on a perfect ellipsoid.</p>

<h2>4. Limits and what comes next</h2>
<ul><li>This is a simulation. The qubits show <i>how</i> the encoding represents the Earth, not that a quantum computer does it better. The classical harmonic sum is faster and exact.</li>
<li>The geoid stops at degree {grav['max_degree']} (details of roughly 550 km and larger) and uses the spherical approximation above. Mountains and coastlines are not modeled; the coastlines on the globes are only drawn for orientation.</li>
<li>Next steps: Earth's magnetic field, which is also published as spherical harmonics; surface topography; and testing how measurement noise limits the number of useful copies.</li></ul>
<p><b>Reproduce:</b> <code>python -m extra_work_earth.experiments.run_all</code>, then <code>python -m extra_work_earth.report.build_report</code>. <b>Use of AI:</b> an LLM coding assistant helped write the code,
experiments and report text. <b>Sources:</b> EGM96, Lemoine et al., NASA/TP-1998-206861, through ICGEM (GFZ Potsdam); WGS84 constants; coastlines from Natural Earth; workshop slides on $n$-copy Bloch encoding.</p>
"""
    write_pdf("Representing the Earth Mathematically, and with Qubits", body, ROOT / "report" / "Earth_Report.pdf")


if __name__ == "__main__":
    main()
