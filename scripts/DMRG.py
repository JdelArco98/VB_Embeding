import tequila as tq
import sunrise as sun
from sunrise.molecules.hybrid_base.HybridBase import HybridBase
import pickle
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes,OrbitalEntropy




def get_graph_restricted_integrals(mol:tq.chemistry.qc_base.QuantumChemistryBase,graph):
    c,h,g = mol.get_integrals()
    g_ = g.elems.copy()
    g_ = separable_couplings(g_,graph)
    g.elems = g_
    h = separable_couplings(h,graph)
    return c,h,g

def separable_couplings(arr, subspaces):
    mask = np.zeros_like(arr, dtype=bool)
    dim = len(mask.shape)
    if dim == 2:
        for s in subspaces:
            ixgrid = np.ix_(s, s)
            mask[ixgrid] = True
    else:
        for i in range(len(subspaces)):
            for j in range(i+1):
                s1 = subspaces[i]
                s2 = subspaces[j]
                mask[np.ix_(s1,s2,s2,s1)] = True
                mask[np.ix_(s2,s1,s1,s2)] = True
                mask[np.ix_(s1,s2,s1,s2)] = True
                mask[np.ix_(s2,s1,s2,s1)] = True
    return arr * mask

def compute_dmrg_energy(mol:tq.chemistry.qc_base.QuantumChemistryBase, graph=None):
    if graph is not None:
        c,h1,h2 = get_graph_restricted_integrals(mol, graph)
    else:
        c,h1,h2 = mol.get_integrals()
    h2 = h2.reorder('chem')
    threads = 4
    ram_gb = 4
    bd_pre = 400
    bd_reordered = 400
    n_sweeps = 500
    #### First DMRG calculation
    driver = DMRGDriver(scratch="./tmp", symm_type=SymmetryTypes.SU2, n_threads=threads, restart_dir="./restart")
    driver.initialize_system(n_sites=mol.n_orbitals, n_elec=mol.n_electrons, spin=0)
    mpo = driver.get_qc_mpo(h1e=h1, g2e=h2.elems, ecore=c, iprint=0)
    ket = driver.get_random_mps(tag="GS", bond_dim=bd_pre, nroots=1)
    energy = driver.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=[bd_pre,], iprint=0)
    # print('First DMRG energy = %20.15f' % energy)

    # #### Orbital reordering
    idx = driver.orbital_reordering(h1, h2.elems)
    # print(idx)
    h1_new = h1[idx][:, idx]
    g2_new = h2.elems[idx][:, idx][:, :, idx][:, :, :, idx]

    #### Main DMRG calculation
    # energy = driver.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=[bd_reordered], iprint=0) # It was breaking for SU2 symmetry
    driver = DMRGDriver(scratch="./tmp", symm_type=SymmetryTypes.SU2, n_threads=threads) 
    driver.initialize_system(n_sites=mol.n_electrons, n_elec=mol.n_electrons, spin=0)
    mpo = driver.get_qc_mpo(h1e=h1_new, g2e=g2_new, ecore=c, iprint=0)
    ket = driver.get_random_mps(tag="GS", bond_dim=bd_reordered, nroots=1)
    energy = driver.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=[bd_reordered,], iprint=0)
    # print('DMRG energy = %20.15f' % energy)
    return energy

def embedings():
    objects = []
    with (open(file_name, "rb")) as openfile:
        while True:
            try:
                objects.append(pickle.load(openfile))
            except EOFError:
                break
    mol:HybridBase = objects[0]
    core = len(mol.integral_manager.orbital_coefficients)-mol.n_orbitals
    edges =  [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21)]
    edgesp =  [(0, 1), (2, 3,10,11), (4, 5), (6, 7), (8, 9), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21)]
    pi_list = [2,3,10,11]
    cc_list = [0,1,4,5,8,9]
    ch_list = [6,7,12,13,14,15,16,17,18,19,20,21]
    embedings = {}
    embedings['SPA'] = edges
    embedings['SPAp'] = edgesp
    embedings['type'] = [pi_list, cc_list, ch_list]
    embedings['cc_ch'] = [pi_list+ cc_list, ch_list]
    embedings['all'] = None
    for emb in embedings:
        print(f"Computing DMRG energy for {emb} embedding")
        graph = embedings[emb]
        energy = compute_dmrg_energy(mol, graph=graph)
        print(f"DMRG energy for {emb} embedding: {energy}")


