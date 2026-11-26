from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import sunrise as sn
from pyscf import gto, scf


def pentacene():
    geometry = """
        C     -6.062178     0.700000     0.000000
        C     -6.062178    -0.700000     0.000000
        H     -7.001815     1.242500     0.000000
        H     -7.001815    -1.242500     0.000000
        C     -4.849742     1.400000     0.000000
        C     -4.849742    -1.400000     0.000000
        H     -4.849742     2.485000     0.000000
        H     -4.849742    -2.485000     0.000000
        C     -3.637307     0.700000     0.000000
        C     -3.637307    -0.700000     0.000000
        C     -2.424871     1.400000     0.000000
        C     -2.424871    -1.400000     0.000000
        H     -2.424871     2.485000     0.000000
        H     -2.424871    -2.485000     0.000000
        C     -1.212436     0.700000     0.000000
        C     -1.212436    -0.700000     0.000000
        C      0.000000     1.400000     0.000000
        C      0.000000    -1.400000     0.000000
        H      0.000000     2.485000     0.000000
        H      0.000000    -2.485000     0.000000
        C      1.212436     0.700000     0.000000
        C      1.212436    -0.700000     0.000000
        C      2.424871     1.400000     0.000000
        C      2.424871    -1.400000     0.000000
        H      2.424871     2.485000     0.000000
        H      2.424871    -2.485000     0.000000
        C      3.637307     0.700000     0.000000
        C      3.637307    -0.700000     0.000000
        C      4.849742     1.400000     0.000000
        C      4.849742    -1.400000     0.000000
        H      4.849742     2.485000     0.000000
        H      4.849742    -2.485000     0.000000
        C      6.062178     0.700000     0.000000
        C      6.062178    -0.700000     0.000000
        H      7.001815     1.242500     0.000000
        H      7.001815    -1.242500     0.000000"""
    mol, edges = sn.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf"
    ).use_CLPO_orbitals_and_edges()
    sn.plot_MO(mol, "CLPO")
    opt = sn.SPAFP.run_spa(mol=mol, edges=edges, initial_guess=False)
    opt.molecule.save("pentacene.data")
    sn.plot_MO(
        opt.molecule, "SPA", orbital=[26, 27, 60, 61]
    )  # Here plottin only those shown on the article
    # Remove the orbital = [...] to plot all active, use_active=False for ploting also the core orbs.


def N2(d_min=0.8, d_max=4.5, n_points=60, basis="sto-3g", plot_orbitals=False):
    geometry = "N 0. 0. 0. \nN 0. 0. {i}"
    distances = np.linspace(d_min, d_max, n_points)

    hf, uhf, fci, spa = [], [], [], []

    for idx, d in enumerate(distances):
        mol = sn.Molecule(
            geometry=geometry.format(i=d),
            basis_set=basis,
            backend="pyscf",
            frozen_core=False,
        )
        # RHF with the occupation fixed to the equilibrium one (sigma_g^6 sigma_u^4 pi_u^4):
        # at large d the default Aufbau guess jumps between near-degenerate RHF solutions
        # giving as a consequence a jump on the SPA, due to is associated nature
        # The jump happens between 5.15 - 5.30 A.
        mf = scf.UHF(
            gto.M(atom=geometry.format(i=d), basis=basis, symmetry=True, verbose=0)
        )
        mf.irrep_nelec = {"A1g": 6, "A1u": 4, "E1ux": 2, "E1uy": 2}
        mf.kernel()
        uhf.append(mf.e_tot)
        fci.append(mol.compute_energy("FCI"))
        mf = scf.RHF(
            gto.M(atom=geometry.format(i=d), basis=basis, symmetry=False, verbose=0)
        )
        mf.irrep_nelec = {"A1g": 6, "A1u": 4, "E1ux": 2, "E1uy": 2}
        mf.kernel()
        hf.append(mf.e_tot)
        mol, edges = sn.CLPO.generate_CLPO_molecule_edges(mol, pyscf_object=mf)
        opt = sn.SPAFP.run_spa(mol, edges, False)
        spa.append(opt.energy)

        if plot_orbitals:
            sn.plot_MO(mol, f"n2_spa_{idx}")

        print(
            f"d = {d:.2f}  HF = {hf[-1]:.6f}  SPA = {spa[-1]:.6f}  FCI = {fci[-1]:.6f}"
        )

    hf, fci, spa = map(np.asarray, (hf, fci, spa))

    fig, (ax, ax_err) = plt.subplots(
        2,
        1,
        figsize=(5.5, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08},
    )

    ax.plot(distances, hf, "o--", label="RHF", color="#888888")
    ax.plot(distances, uhf, "o--", label="UHF", color="#38C8AD")
    ax.plot(distances, spa, "s-", label="SPA", color="#c0392b")
    ax.plot(distances, fci, "-", label="FCI", color="#2c3e50", lw=1.6)
    ax.set_ylabel("Energy (Ha)")
    ax.legend(frameon=False)

    ax_err.plot(distances, (hf - fci) * 1000, "o--", color="#888888")
    ax_err.plot(distances, (uhf - fci) * 1000, "o--", color="#38C8AD")
    ax_err.plot(distances, (spa - fci) * 1000, "s-", color="#c0392b")
    ax_err.axhline(0.0, color="k", lw=0.6)
    ax_err.set_xlabel(r"$r_\mathrm{N-N}$ ($\AA$)")
    ax_err.set_ylabel(r"$E - E_\mathrm{FCI}$ (mHa)")

    fig.savefig(
        f"n2_dissociation_{n_points}_points_from_{d_min}_to_{d_max}.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        f"n2_dissociation_{n_points}_points_from_{d_min}_to_{d_max}.png",
        bbox_inches="tight",
    )


def random_initial_guess(times: int = 100, plot_orbitals: int = 0):
    geometry = """
    C	0.0000000	1.3894860	0.0000000
    C	1.2033300	0.6947430	0.0000000
    C	1.2033300	-0.6947430	0.0000000
    C	0.0000000	-1.3894860	0.0000000
    C	-1.2033300	-0.6947430	0.0000000
    C	-1.2033300	0.6947430	0.0000000
    H	0.0000000	2.4702840	0.0000000
    H	2.1393290	1.2351420	0.0000000
    H	2.1393290	-1.2351420	0.0000000
    H	0.0000000	-2.4702840	0.0000000
    H	-2.1393290	-1.2351420	0.0000000
    H	-2.1393290	1.2351420	0.0000000 """

    mol = sn.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")

    def run(initial_guess):
        # Both the CLPO localization and the SPA optimization are redone every time
        clpomol, edges = sn.CLPO.generate_CLPO_molecule_edges(deepcopy(mol))
        return sn.SPAFP.run_spa(mol=clpomol, edges=edges, initial_guess=initial_guess)

    e_ref = run(False).energy
    print("Ref ", e_ref)

    p = 0
    energies = []
    for i in range(times - 1):
        opt = run("random_loc=0.0_scale=0.2")
        energies.append(opt.energy)
        if not np.isclose(e_ref, energies[-1]) and p < plot_orbitals:
            sn.plot_MO(opt.molecule, f"iter_{i}")
            p += 1
        print(f"Iter {i}", energies[-1])
    errors = (np.array(energies) - e_ref) * 1000  # mHa

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(np.arange(1, times), errors, color="tab:blue")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Random initial guess run")
    ax.set_ylabel(r"$E - E_\mathrm{ref}$ (mHa)")
    ax.set_title(
        f"SPA energy error vs. initial_guess=False ($E_\\mathrm{{ref}}$ = {e_ref:.6f} Ha)"
    )

    fig.savefig(f"random_initial_guess_{times}.pdf", bbox_inches="tight")
    fig.savefig(f"random_initial_guess_{times}.png", bbox_inches="tight")
    return e_ref, errors


pentacene()
N2()
random_initial_guess()
