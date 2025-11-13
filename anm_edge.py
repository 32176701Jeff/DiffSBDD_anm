from prody import *
import numpy as np

def anm_edges_in_pocket(protein_pdb_path, atom_list, corr_cutoff=0.5):
    """
    Compute ANM on protein.pdb and extract edges (i, j) where:
      - correlation > corr_cutoff
      - atoms correspond to atom_list serial numbers

    Arguments:
        protein_pdb_path : str
            path to protein.pdb
        atom_list : np.ndarray
            atom serial numbers for pocket atoms
        corr_cutoff : float
            correlation cutoff

    Returns:
        edge_array : np.ndarray
            shape (num_edges, 2)
            each row = [pocket_idx_i, pocket_idx_j]
    """
    # ---------------------
    # Load protein
    # ---------------------
    protein_pd = parsePDB(protein_pdb_path)
    sel = protein_pd.select('name CA')

    if sel is None:
        sel = protein_pd

    serials = sel.getSerials()

    # ---------------------
    # Calculate ANM
    # ---------------------
    anm = ANM('ANM analysis')
    anm.buildHessian(sel)
    anm.calcModes(n_modes=20)

    corr_matrix = calcCrossCorr(anm)

    # ---------------------
    # Build mapping: serial → pocket index
    # ---------------------
    serial2pocket_idx = {}
    for pocket_idx, serial in enumerate(atom_list):
        serial2pocket_idx[serial] = pocket_idx

    # ---------------------
    # Extract edges
    # ---------------------
    edge_list = []
    N = corr_matrix.shape[0]

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if corr_matrix[i, j] > corr_cutoff:
                serial_i = serials[i]
                serial_j = serials[j]
                # only keep edges if both serials exist in atom_list
                if serial_i in serial2pocket_idx and serial_j in serial2pocket_idx:
                    pocket_idx_i = serial2pocket_idx[serial_i]
                    pocket_idx_j = serial2pocket_idx[serial_j]
                    edge_list.append([pocket_idx_i, pocket_idx_j])

    if len(edge_list) > 0:
        edge_array = np.array(edge_list, dtype=np.int32)
    else:
        edge_array = np.zeros((0, 2), dtype=np.int32)

    print(f"Total edges found: {edge_array.shape[0]}")
    return edge_array
