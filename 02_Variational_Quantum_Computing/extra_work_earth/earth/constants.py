"""WGS84 defining constants, derived constants and folder paths."""
from pathlib import Path

A = 6378137.0                                             # equatorial radius (m)
F = 1 / 298.257223563                                     # flattening
B = A * (1 - F)                                           # polar radius (m)
E2 = F * (2 - F)                                          # first eccentricity squared
GM = 3.986004418e14                                       # gravitational constant times mass (m^3/s^2)
OMEGA = 7.292115e-5                                       # rotation rate (rad/s)
R_MEAN = (2 * A + B) / 3                                  # mean radius (m)
J2 = 1.08262982131e-3                                     # dynamic form factor
GAMMA_E, GAMMA_K = 9.7803253359, 0.00193185265241         # Somigliana gravity constants
L_MAX = 36                                                # highest EGM96 degree kept in this project

ROOT = Path(__file__).resolve().parent.parent
DATA, FIGURES, TABLES = ROOT / "data", ROOT / "results" / "figures", ROOT / "results" / "tables"
