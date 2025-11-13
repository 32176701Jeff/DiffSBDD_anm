from Bio.PDB import PDBParser
import numpy as np
from prody import *

def anm_edges_in_pocket(protein_pdb_path, pocket_pdb_path, corr_cutoff=0.5):
    """
    Compute ANM for protein.pdb and extract edges (i, j) where:
      - correlation > corr_cutoff
      - both atoms i, j are in pocket.pdb
      - indices i, j follow process_crossdock.py pocket atom order
    
    Returns:
        edge_list : list of tuples (i, j) in pocket.pdb atom indices
    """
    from prody import parsePDB, ANM, calcCrossCorr
    from Bio.PDB import PDBParser

    print('a')
    parser = PDBParser(QUIET=True)
    protein_struct = parser.get_structure("protein", protein_pdb_path)
    protein_atoms = list(protein_struct.get_atoms())

    serial_to_protein_idx = {
        atom.serial_number: i for i, atom in enumerate(protein_atoms)
    }

    protein_serials = [atom.serial_number for atom in protein_atoms]

    # ------------------------------
    # STEP 2: Read pocket.pdb atoms
    # ------------------------------
    print('b')
    pocket_struct = parser.get_structure("pocket", pocket_pdb_path)

    pocket_atoms_in_order = []
    pocket_serials_in_order = []

    for residue in pocket_struct[0].get_residues():
        for atom in residue.get_atoms():
            pocket_atoms_in_order.append(atom)
            pocket_serials_in_order.append(atom.serial_number)

    # mapping: protein atom serial → pocket index
    serial_to_pocket_idx = {
        serial: i for i, serial in enumerate(pocket_serials_in_order)
    }
    num_nodes = len(pocket_atoms_in_order)
    print(f"Number of pocket nodesa: {num_nodes}")

    # ------------------------------
    # STEP 3: Build ANM model
    # ------------------------------
    print('c')
    protein_pd = parsePDB(protein_pdb_path)
    sel = protein_pd.select('name CA')
    
    if sel is None:
        sel = protein_pd

    anm = ANM('ANM analysis')
    anm.buildHessian(sel)
    anm.calcModes(n_modes=20)

    corr = calcCrossCorr(anm)
    corr_matrix = corr

    sel_serials = sel.getSerials()

    # ------------------------------
    # STEP 4: Identify edges
    # ------------------------------
    print('d')
    edge_list = []

    N = corr_matrix.shape[0]
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if corr_matrix[i, j] > corr_cutoff:
                serial_i = sel_serials[i]
                serial_j = sel_serials[j]

                # Check if both atoms are in pocket
                if serial_i in serial_to_pocket_idx and serial_j in serial_to_pocket_idx:
                    pocket_i = serial_to_pocket_idx[serial_i]
                    pocket_j = serial_to_pocket_idx[serial_j]
                    edge_list.append((pocket_i, pocket_j))

    return edge_list

