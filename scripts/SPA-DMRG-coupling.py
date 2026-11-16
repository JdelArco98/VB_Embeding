import sys

import numpy as np
import sunrise as sn
import tequila as tq
from sunrise.spafastprototype.spa_classical_solver import (
    _readout,
    _to_variables,
    hcb_model,
    spa_energy,
    split_graph,
)

sys.setrecursionlimit(100000)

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
    H	-2.1393290	1.2351420	0.0000000
    Cu  0.00000000  0.0000000   1.8000000 """
file_name = "cu_benzene_spa.data"


def step1():
    """
    Generating and optimizing the Molecule
    """
    mol = sn.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf", nature="h", charge=3
    )
    # print('HF ',mol.compute_energy('HF'))
    # print('CCSD(T) ',mol.compute_energy('CCSD(T)'))
    # print('CISD ',mol.compute_energy('CISD'))
    mol, edges, aviso = sn.CLPO.generate_CLPO_molecule_edges(
        mol=mol,
        return_aviso=True,
        edges=[
            (0, 1),
            (0, 12),
            (2, 3),
            (1, 2),
            (1, 2),
            (3, 4),
            (3, 12),
            (4, 5),
            (4, 5),
            (5, 0),
        ],
    )
    print(
        "Edges ", edges
    )  # [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23), (24, 25), (26, 27), (28, 29), (30, 31), (34,), (36,), (37,), (38,)]
    print(
        "Warning not doubly occupied orbitals ", aviso
    )  # [(2, (6, 7), 1.17923), (2, (22, 23), 1.17923)]
    """
    Here we have two pi orbitals givin each a single electron to the Cu(III), therefore 2 orbitals single filled
    """
    select = sorted(
        [a[1][0] for a in aviso] + [a[1][1] for a in aviso]
    )  # [6, 7, 22, 23]
    safe_edges = [
        e for e in edges if not any(i in select for i in e)
    ]  # [(0, 1), (2, 3), (4, 5), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (24, 25), (26, 27), (28, 29), (30, 31), (34,), (36,), (37,), (38,)]
    mol.update_select(select)
    U = mol.make_spa_ansatz(edges=safe_edges, check_edges=False)
    U += tq.gates.X(
        target=[mol.transformation.up(select[0]), mol.transformation.down(select[2])]
    )
    opt = sn.SPAFP.run_spa(mol=mol, edges=U, initial_guess=False, grouping=12)
    opt.molecule.save(file_name)


def SPA_DMRG(mode=True, symm="SU2", spin=0):
    """
    symm: block2 symmetry of the DMRG fragment. 'SU2' fixes N and S (spin = 2S), 'SZ' fixes N and Sz (spin = 2Sz)
    """

    def fragment_interaction(g, A, gA, B, gB):
        """
        Coupling energy between two fixed-N fragments on disjoint orbitals A, B
        g: chemist ERIs (pq|rs) in the full basis; gA, gB: spin-summed 1-RDMs on A, B
        A has to be spin-symmetric (true for SPA)
        """
        EJ = np.einsum("pqrs,pq,rs->", g[np.ix_(A, A, B, B)], gA, gB)
        EK = -0.5 * np.einsum("pqrs,ps,rq->", g[np.ix_(A, B, B, A)], gA, gB)
        return EJ + EK

    def compute_dmrg_fragment(h1, g2, n_elec, spin=0, symm="SU2"):
        """
        DMRG on a fragment given its sliced integrals (h1[B,B], chem g2[B,B,B,B]), no core energy
        Returns the fragment energy and its spin-summed 1-RDM in the input orbital order
        """
        from pyblock2.driver.core import DMRGDriver, SymmetryTypes

        threads = 4
        ram_gb = 4
        bond_dim = 400
        n_sweeps = 500
        n_sites = len(h1)
        driver = DMRGDriver(
            scratch="./tmp",
            symm_type=SymmetryTypes.SU2,
            n_threads=threads,
            restart_dir="./restart",
            stack_mem=ram_gb << 30,
        )
        driver.initialize_system(n_sites=n_sites, n_elec=n_elec, spin=spin)
        #### Orbital reordering
        idx = driver.orbital_reordering(h1, g2)
        h1_new = h1[idx][:, idx]
        g2_new = g2[idx][:, idx][:, :, idx][:, :, :, idx]
        mpo = driver.get_qc_mpo(h1e=h1_new, g2e=g2_new, ecore=0.0, iprint=1)
        ket = driver.get_random_mps(tag="GS", bond_dim=bond_dim, nroots=1)
        energy = driver.dmrg(
            mpo,
            ket,
            n_sweeps=n_sweeps,
            bond_dims=[
                bond_dim,
            ],
            iprint=1,
        )
        #### 1-RDM back to the input ordering
        idx_back = np.argsort(idx)
        rdm1 = np.asarray(driver.get_1pdm(ket))
        if rdm1.ndim == 3:  # SZ gives (alpha, beta)
            rdm1 = rdm1.sum(axis=0)
        rdm1 = rdm1[idx_back][:, idx_back]
        return energy, rdm1

    mol = sn.load_molecule(file_name)
    print("Symm ", symm)
    edges = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (8, 9),
        (10, 11),
        (12, 13),
        (14, 15),
        (16, 17),
        (18, 19),
        (20, 21),
        (22, 23),
        (24, 25),
        (26, 27),
        (28, 29),
        (30, 31),
        (34,),
        (36,),
        (37,),
        (38,),
    ]
    cc_list = [...]
    pi_list = [...]
    m_list = [...]
    if mode:
        print("DMRG orbs all cu + pi orbs + cc orbs")
        dmrg_orbs = sorted(cc_list + pi_list + m_list)
    else:
        print("DMRG orbs all pi orbs")
        dmrg_orbs = sorted(pi_list + m_list)

    def embedding_potential(g, X, gX, Y):
        """
        Mean-field potential on orbitals Y created by the spin-summed 1-RDM gX on orbitals X
        v_rs = sum_pq [(pq|rs) - 1/2 (ps|rq)] gX_pq, so that E_int = sum_rs v_rs gY_rs
        """
        vJ = np.einsum("pqrs,pq->rs", g[np.ix_(X, X, Y, Y)], gX)
        vK = -0.5 * np.einsum("psrq,pq->rs", g[np.ix_(X, Y, Y, X)], gX)
        return vJ + vK

    max_iter = 10  # 1 -> one-shot: DMRG embedded in the bare SPA density
    tol = 1.0e-6

    _c, h, g = mol.get_integrals(ordering="chem")
    g = g.elems
    spa_edges = [e for e in edges if not set(e) & set(dmrg_orbs)]
    A = sorted({p for e in spa_edges for p in e})
    B = dmrg_orbs

    #### SPA fragment (A), bare start. Energies with the bare eps already contain the constant c
    pair_edges, lone = split_graph(spa_edges)
    eps, U, hop, shift = hcb_model(mol)
    theta = _readout(eps, U, hop, pair_edges, lone, sweeps=3)
    E_A = spa_energy(eps, U, hop, shift, pair_edges, theta, lone)
    gA = sn.SPAFP.spa_rdms(
        spa_edges, _to_variables(pair_edges, theta, None), mol.n_orbitals
    )[0][np.ix_(A, A)]
    print("Bare SPA fragment energy ", E_A)

    n_elec = mol.n_electrons - round(np.trace(gA))
    print(
        f"Total Ne = {mol.n_electrons} = {round(np.trace(gA))} (SPA) + {n_elec} (DMRG)"
    )

    E_old = np.inf
    for it in range(max_iter):
        #### DMRG fragment (B = m_list) in the field of A, no c
        vB = embedding_potential(g, A, gA, B)
        E_B_emb, gB = compute_dmrg_fragment(
            h[np.ix_(B, B)] + vB, g[np.ix_(B, B, B, B)], n_elec, spin=spin, symm=symm
        )
        E_B = E_B_emb - np.einsum("rs,rs->", vB, gB)
        if max_iter > 1:
            #### SPA fragment in the field of B: only the pair energies feel it
            vA = embedding_potential(g, B, gB, A)
            eps_emb = eps.copy()
            eps_emb[A] += 2.0 * np.diag(vA)
            theta = _readout(eps_emb, U, hop, pair_edges, lone, sweeps=3)
            E_A = spa_energy(eps, U, hop, shift, pair_edges, theta, lone)
            gA = sn.SPAFP.spa_rdms(
                spa_edges, _to_variables(pair_edges, theta, None), mol.n_orbitals
            )[0][np.ix_(A, A)]
        E_int = fragment_interaction(g, A, gA, B, gB)
        E = E_A + E_B + E_int
        print(
            f"it {it}: E_SPA = {E_A:.8f}  E_DMRG = {E_B:.8f}  E_int = {E_int:.8f}  E = {E:.8f}  dE = {E - E_old:.2e}"
        )
        sys.stdout.flush()
        if abs(E - E_old) < tol:
            break
        E_old = E
    print(f"SPA+DMRG ({symm}, spin={spin}) Energy ", E)
    return E


step1()
SPA_DMRG("SZ")
SPA_DMRG("SU2")
