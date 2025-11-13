import sys
import os
os.chdir("/mnt/hdd/jeff/DiffSBDD_t_prodar")
sys.path.append("/mnt/hdd/jeff/DiffSBDD_t_prodar/analysis")
import importlib
import docking
importlib.reload(docking) 
from docking import *
from pathlib import Path

ligand_dir = '../dataset/output/diffsbdd/model/anm25000/test/raw'
protein_dir = '../dataset/output/diffsbdd/model/test/raw'
output_dir = '../dataset/output/diffsbdd/model/anm25000/test/vina'

ligand_sdf = f"{ligand_dir}/1a2g-A-rec-4jmv-1ly-lig-tt-min-0-pocket10_1a2g-A-rec-4jmv-1ly-lig-tt-min-0_gen.sdf"
receptor_pdb = f"{protein_dir}/1a2g-A-rec-4jmv-1ly-lig-tt-min-0-pocket10.pdb"
output_dir = f"{output_dir}"
Path(output_dir).mkdir(exist_ok=True)

scores = calculate_qvina2_score(
    receptor_file=receptor_pdb,
    sdf_file=ligand_sdf,
    out_dir=output_dir,
    return_rdmol=False
)
print(scores)
