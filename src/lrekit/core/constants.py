"""
lrekit.core.constants -- physical constants shared by every pipeline.

One definition per constant.  Before IBR-54 the universal gas constant was
written five different ways (8314.46, 8314.4626, 8314.462618,
8.31446261815324 and 8.31446); every reader now imports it from here.

Molar gas constant
------------------
CODATA 2018 recommended value, exact since the 2019 SI redefinition
(R = N_A k with both factors exact):

    R = 8.314 462 618... J mol^-1 K^-1

Source: NIST CODATA, "molar gas constant",
https://physics.nist.gov/cgi-bin/cuu/Value?r  (value 8.314 462 618... J/(mol K),
"exact").  The full decimal is the exact product of the defining constants
N_A = 6.022 140 76e23 mol^-1 and k = 1.380 649e-23 J/K (both exact, SI 2019):
R = 8.314 462 618 153 24 J/(mol K) (derived).

NASA CEA 3.3.4 uses 8314.51 J/(kmol K) internally (``cea.R``); the relative
difference, 6e-6, is recorded in the generated chamber-table metadata rather
than adopted, because 8314.51 is a superseded value.
"""

from __future__ import annotations

#: Avogadro constant, mol^-1 (SI 2019 defining constant, exact).
N_AVOGADRO_PER_MOL: float = 6.02214076e23

#: Boltzmann constant, J/K (SI 2019 defining constant, exact).
K_BOLTZMANN_J_K: float = 1.380649e-23

#: Molar (universal) gas constant, J/(mol K) = N_A k (exact).
R_UNIVERSAL_J_MOL_K: float = 8.31446261815324

#: Molar (universal) gas constant, J/(kmol K) = 1000 N_A k (exact).
R_UNIVERSAL_J_KMOL_K: float = 8314.46261815324

#: Standard acceleration of gravity, m/s^2 (CGPM 1901 conventional value;
#: https://physics.nist.gov/cgi-bin/cuu/Value?gn ).
G0_M_S2: float = 9.80665

__all__ = [
    "G0_M_S2", "K_BOLTZMANN_J_K", "N_AVOGADRO_PER_MOL", "R_UNIVERSAL_J_KMOL_K",
    "R_UNIVERSAL_J_MOL_K",
]
