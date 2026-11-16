import numpy as np
import sunrise as sun
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

file_name = "butadiene_spa.data"


def get_graph_restricted_integrals(mol: QuantumChemistryBase, graph):
    c, h, g = mol.get_integrals()
    g_ = g.elems.copy()
    g_ = separable_couplings(g_, graph)
    g.elems = g_
    h = separable_couplings(h, graph)
    return c, h, g


def separable_couplings(arr, subspaces):
    mask = np.zeros_like(arr, dtype=bool)
    dim = len(mask.shape)
    if dim == 2:
        for s in subspaces:
            ixgrid = np.ix_(s, s)
            mask[ixgrid] = True
    else:
        for i in range(len(subspaces)):
            for j in range(i + 1):
                s1 = subspaces[i]
                s2 = subspaces[j]
                mask[np.ix_(s1, s2, s2, s1)] = True
                mask[np.ix_(s2, s1, s1, s2)] = True
                mask[np.ix_(s1, s2, s1, s2)] = True
                mask[np.ix_(s2, s1, s2, s1)] = True
    return arr * mask


def compute_dmrg_energy(mol: QuantumChemistryBase, graph=None):
    if graph is not None:
        c, h1, h2 = get_graph_restricted_integrals(mol, graph)
    else:
        c, h1, h2 = mol.get_integrals()
    h2 = h2.reorder("chem")
    threads = 4
    ram_gb = 4
    bd_reordered = 400
    n_sweeps = 500
    #### First DMRG calculation
    driver = DMRGDriver(
        scratch="./tmp",
        symm_type=SymmetryTypes.SU2,
        n_threads=threads,
        restart_dir="./restart",
        stack_mem=ram_gb << 30,
    )
    # #### Orbital reordering
    idx = driver.orbital_reordering(h1, h2.elems)
    h1_new = h1[idx][:, idx]
    g2_new = h2.elems[idx][:, idx][:, :, idx][:, :, :, idx]

    #### Main DMRG calculation
    driver.initialize_system(n_sites=mol.n_orbitals, n_elec=mol.n_electrons, spin=0)
    mpo = driver.get_qc_mpo(h1e=h1_new, g2e=g2_new, ecore=c, iprint=0)
    ket = driver.get_random_mps(tag="GS", bond_dim=bd_reordered, nroots=1)
    energy = driver.dmrg(
        mpo,
        ket,
        n_sweeps=n_sweeps,
        bond_dims=[
            bd_reordered,
        ],
        iprint=0,
    )
    # print('DMRG energy = %20.15f' % energy)
    return energy


def embedings():
    mol = sun.load_molecule(file_name)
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
    ]
    edgesp = [
        (0, 1),
        (2, 3, 10, 11),
        (4, 5),
        (6, 7),
        (8, 9),
        (12, 13),
        (14, 15),
        (16, 17),
        (18, 19),
        (20, 21),
    ]
    pi_list = [2, 3, 10, 11]
    cc_list = [0, 1, 4, 5, 8, 9]
    ch_list = [6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    embedings = {}
    embedings["SPA"] = edges
    embedings["SPAp"] = edgesp
    embedings["type"] = [pi_list, cc_list, ch_list]
    embedings["cc_ch"] = [pi_list + cc_list, ch_list]
    embedings["all"] = None
    for emb in embedings.items():
        print(f"Computing DMRG energy for {emb} embedding")
        graph = embedings[emb]
        energy = compute_dmrg_energy(mol, graph=graph)
        print(f"DMRG energy for {emb} embedding: {energy}")
