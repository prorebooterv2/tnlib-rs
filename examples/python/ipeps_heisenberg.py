#!/usr/bin/env python3
"""2D Heisenberg antiferromagnet: iPEPS simple update + CTM energy.

Uses the sublattice-rotated gate so the Neel state is uniform; the
variPEPS D=2 reference is e/site = -0.6593."""
import tnlib

h = tnlib.heisenberg_rotated_bond()
for d_bond in (2,):
    e, converged = tnlib.ipeps_su(h, d_bond=d_bond, chi=16)
    print(f"D={d_bond}: e/site = {e:.9f}  (variPEPS ref -0.6593, SU converged={converged})")
