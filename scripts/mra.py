import re
from copy import deepcopy

import numpy as np
import sunrise as sn
import tequila as tq
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from sunrise.spafastprototype import decompose

geometry = """
C	0.1153180	0.7340720	0.5637030
C	-0.1153180	-0.7340720	0.5637030
C	-0.1153180	1.5483470	-0.5001190
C	0.1153180	-1.5483470	-0.5001190
H	0.4791790	1.1749410	1.5033220
H	-0.4791790	-1.1749410	1.5033220
H	0.0929010	2.6229830	-0.4467250
H	-0.5293470	1.1571020	-1.4380990
H	-0.0929010	-2.6229830	-0.4467250
H	0.5293470	-1.1571020	-1.4380990
"""
file_name = "butadiene_spa.data"


def get_madness_sort_key(item):
    _original_idx, label_str = item
    parts = label_str.split()
    atom_idx = int(parts[0])
    orbital_part = parts[2]

    match = re.match(r"(\d+)([spdfgh])(.*)", orbital_part)
    n = int(match.group(1))
    l_str = match.group(2)
    comp = match.group(3)

    l_map = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
    l = l_map[l_str]

    comp_order = {
        "x": 0,
        "y": 1,
        "z": 2,
        "xx": 0,
        "xy": 1,
        "xz": 2,
        "yy": 3,
        "yz": 4,
        "zz": 5,
        "": 0,
    }
    c_idx = comp_order.get(comp, 0)

    return (atom_idx, n, l, c_idx)


def orbital_refinement():
    """
    On this section we follow the procedure from:
        - https://github.com/FabianLangkabel/FrayedEnds/blob/main/examples/minbas.py
        - https://github.com/FabianLangkabel/FrayedEnds/blob/main/examples/spa_from_ao.py
    but combined with our work.
    """
    try:
        import frayedends as fe
        from frayedends.atomicbasisprojector import AtomicBasisProjector
    except ImportError:
        pass
    world = fe.MadWorld(thresh=1e-6, ndims=3)
    mol = sn.load_molecule(file_name)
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

    ## For this particular case the following block of code doesn't matter
    ## But pyscf uses spherical coordinates meanwhile madness does on cartesians, important for d shells and further
    mol_sph = sn.MoleculeToPyscf(mol, cart=False)
    c2s = mol_sph.cart2sph_coeff(normalized="sp")
    mo_coeff_cart_pyscf_order = np.dot(c2s, mol.integral_manager.orbital_coefficients)

    ## A further issue is the shell ordering, pyscf orders by angular momentum (l) (first all s orbs, then all p...)
    ## meanwhile madness does following natural filling: (...  3s 3p 3d (if populated) 4s 4p)
    mol_cart = sn.from_tequila(mol, cart=True)
    pyscf_labels = mol_cart.ao_labels()
    indexed_labels = list(enumerate(pyscf_labels))
    sorted_labels = sorted(indexed_labels, key=get_madness_sort_key)
    madness_row_order = [idx for idx, label in sorted_labels]
    mo_coeff_madness = mo_coeff_cart_pyscf_order[madness_row_order, :]

    bp = AtomicBasisProjector(world, geometry, units="a", aobasis="sto-3g")
    basis = bp.get_orbitals()

    integrals = fe.Integrals(world)
    orbitals = integrals.transform(
        basis, mo_coeff_madness
    )  # transforms orbitals according to: orbtials[i] = sum[j] basis[j]*C[j,i]
    orbitals = integrals.orthonormalize(orbitals=orbitals)
    core = [
        orbitals[i.idx_total] for i in mol.integral_manager.orbitals if i.idx is None
    ]
    active = [
        orbitals[i.idx_total]
        for i in mol.integral_manager.orbitals
        if i.idx is not None
    ]
    c, _, _ = mol.get_integrals()
    nuc_repulsion = mol.integral_manager.constant_term
    Vnuc = bp.get_nuclear_potential()
    iteration = 0
    converged = False
    energy = 0
    thres = 1.0e-6
    grouping = 12
    max_iter = 20
    print("=" * 10, " Starting Orbital Refination ", "=" * 10)
    while not converged and iteration <= max_iter:
        G = integrals.compute_two_body_integrals(active, ordering="chem")
        FC_int = integrals.compute_frozen_core_interaction(core, active)
        T = integrals.compute_kinetic_integrals(active)
        V = integrals.compute_potential_integrals(active, Vnuc)

        mol = sn.Molecule(
            geometry=geometry,
            one_body_integrals=T + V + FC_int,
            two_body_integrals=G,
            nuclear_repulsion=c,
            n_electrons=mol.n_electrons,
            units="a",
            nature="h",
            ordering="chem",
            frozen_core=False,
        )
        U = mol.make_ansatz(name="SPA", edges=edges)
        H = mol.make_hamiltonian()
        E = sn.SPAFP.decompose(H=H, U=U, grouping=grouping)
        result = tq.minimize(
            E,
            silent=True,
            gradient="2-point",
            method_options={"finite_diff_rel_step": 1.0e-4},
        )
        rdm1, rdm2 = sn.SPAFP.spa_rdms(
            edges=edges, variables=result.angles, n_orbitals=mol.n_orbitals
        )
        print(f"iteration {iteration} energy {result.energy}")

        opti = fe.OrbitalRefinement(world, Vnuc, nuc_repulsion)
        core, active = opti.get_orbitals(
            orbitals=[core, active],
            rdm1=rdm1,
            rdm2=rdm2,
            opt_thresh=0.001,
            occ_thresh=0.001,
        )
        c = opti.get_c()

        for o in range(len(core)):
            core[o].save_to_file(f"cor_SPA_orb{o}.data")
        for o in range(len(active)):
            active[o].save_to_file(f"act_SPA_orb{o}.data")
        mol.save("ref_" + file_name)
        if abs(energy - result.energy) < thres:
            converged = True
            print(
                "=" * 10,
                f" Converged After {iteration} Iterations ",
                "=" * 10,
            )
            energy = result.energy
            print("Final SPA Energy: ", energy)
        else:
            energy = result.energy
            iteration += 1
    print("Constant term = ", c)
    fe.cleanup(globals())


def plot_refined():
    try:
        import frayedends as fe
    except ImportError:
        pass
    world = fe.MadWorld(thresh=1e-6, ndims=3)
    geo = fe.MolecularGeometry(geometry=geometry, units="a", silent=True)
    core = []
    for i in range(4):
        core.append(fe.SavedFct3D(f"cor_SPA_orb{i}.data"))
    for i in range(4):
        world.cube_plot(f"cor_HF_orb{i}", core[i], geo, zoom=5)
    active = []
    for i in range(22):
        active.append(fe.SavedFct3D(f"act_SPA_orb{i}.data"))
    for i in range(22):
        world.cube_plot(f"act_SPA_orb{i}", active[i], geo, zoom=5)
    fe.cleanup(globals())


def spa_refined():
    mol = sn.load_molecule("ref_" + file_name)
    pi_list = [2, 3, 10, 11]
    cc_list = [0, 1, 4, 5, 8, 9]
    ch_list = [6, 7, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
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

    H = mol.make_hamiltonian()
    U_spa = mol.make_ansatz("SPA", edges=edges)
    E_spa = decompose(H=H, U=U_spa, grouping=6)
    respa = tq.minimize(
        E_spa,
        silent=True,
        gradient="2-point",
        method_options={"finite_diff_rel_step": 1.0e-4},
    )
    print("SPA ", respa.energy)

    mol.update_select([2, 3, 10, 11])
    H = mol.make_hamiltonian()
    U_spa = mol.make_ansatz("SPA", edges=edges)
    qpi_list = list(
        set(
            [mol.transformation.up(i) for i in pi_list]
            + [mol.transformation.down(i) for i in pi_list]
        )
    )  # I want it ordered
    qcc_list = [mol.transformation.up(i) for i in cc_list]
    qch_list = [mol.transformation.up(i) for i in ch_list]

    UR = mol.UR(2, 3, (tq.Variable("R_C1C3") + 0.5) * np.pi) + mol.UR(
        10, 11, (tq.Variable("R_C2C4") + 0.5) * np.pi
    )
    UR1 = mol.UR(3, 11, (tq.Variable("R_C1C2") + 0.5) * np.pi) + mol.UR(
        2, 10, (tq.Variable("R_C3C4") + 0.5) * np.pi
    )
    UC1 = mol.UC(3, 11, tq.Variable("C_C1C2")) + mol.UC(2, 10, tq.Variable("C_C3C4"))
    U_spaplus = U_spa + UR + UR1 + UC1 + UR1.dagger() + UR.dagger()
    E_spaplus = decompose(H=H, U=U_spaplus, grouping=[qpi_list, qcc_list, qch_list])
    respaplus = tq.minimize(
        E_spaplus,
        silent=True,
        gradient="2-point",
        method_options={"finite_diff_rel_step": 1.0e-4},
        initial_values=respa.angles,
    )
    print("SPA+ ", respaplus.energy)

    if True:
        try:
            import frayedends as fe
        except ImportError:
            pass
        world = fe.MadWorld(thresh=1e-6, ndims=3)
        integrals = fe.Integrals(world)
        geo = fe.MolecularGeometry(geometry=geometry, units="a", silent=True)
        active = []
        for i in range(22):
            active.append(fe.SavedFct3D(f"act_SPA_orb{i}.data"))
        mUR = deepcopy(UR)
        mUR = mUR.map_variables({d: 0 for d in mUR.extract_variables()})
        rot = sn.measurement.gates_to_orb_rot(mUR, len(active), core=0)
        trans = integrals.transform(
            active, rot
        )  # transforms orbitals according to: orbtials[i] = sum[j] basis[j]*C[j,i]
        for i in [2, 3, 10, 11]:
            world.cube_plot(f"back_to_native{i}", trans[i], geo, zoom=5)

        mUR = deepcopy(UR + UR1)
        mUR = mUR.map_variables({d: 0 for d in mUR.extract_variables()})
        rot = sn.measurement.gates_to_orb_rot(mUR, len(active), core=0)
        trans = integrals.transform(
            active, rot
        )  # transforms orbitals according to: orbtials[i] = sum[j] basis[j]*C[j,i]
        for i in [2, 3, 10, 11]:
            world.cube_plot(f"2nd_graph{i}", trans[i], geo, zoom=5)


def DMRG():
    mol = sn.load_molecule("ref_" + file_name)
    threads = 8
    ram_gb = 4
    bd_reordered = 400
    n_sweeps = 500
    nuc_repulsion, h1, G = mol.get_integrals()
    G = G.reorder(to="chem").elems
    # Performe DMRG calculation and extract rdms
    driver = DMRGDriver(
        scratch="./tmp",
        symm_type=SymmetryTypes.SU2,
        n_threads=threads,
        restart_dir="./restart",
    )
    idx = driver.orbital_reordering(h1, G)
    h1_new = h1[idx][:, idx]
    g2_new = G[idx][:, idx][:, :, idx][:, :, :, idx]
    #### Main DMRG calculation
    driver = DMRGDriver(
        scratch="./tmp",
        symm_type=SymmetryTypes.SU2,
        n_threads=threads,
        stack_mem=ram_gb << 30,
    )
    driver.initialize_system(n_sites=mol.n_orbitals, n_elec=mol.n_electrons, spin=0)
    mpo = driver.get_qc_mpo(h1e=h1_new, g2e=g2_new, ecore=nuc_repulsion, iprint=1)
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
    print(f"DMRG energy = {energy:20.15f}")


orbital_refinement()
plot_refined()
spa_refined()
DMRG()
