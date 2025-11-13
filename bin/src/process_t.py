import numpy as np
import os

def con_train_size_distribtuion_npy(npy_path_list,output_path):
    
    all_dists = []
    for p in npy_path_list:
        d = np.load(p, allow_pickle=True)
        print(f"{p} → shape: {d.shape}")
        all_dists.append(d)

    # 找最大 shape
    max_rows = max(d.shape[0] for d in all_dists)
    max_cols = max(d.shape[1] for d in all_dists)
    print("Max shape:", max_rows, max_cols)

    # 合併
    combined = np.zeros((max_rows, max_cols))

    for d in all_dists:
        d_padded = np.zeros((max_rows, max_cols))
        d_padded[:d.shape[0], :d.shape[1]] = d
        combined += d_padded

    np.save(output_path, combined)
    print("✅ Saved combined size_distribution.npy")


def con_train_anm_edges_npy(npy_paths, output_path):
    all_edges = []
    
    for path in npy_paths:
        if not os.path.exists(path):
            print(f"⚠️ 檔案不存在: {path}")
            continue
        
        edge = np.load(path, allow_pickle=True)
        print(f"✅ Loaded {path}")
        print(f"   shape: {edge.shape}")
        print(f"   dtype: {edge.dtype}")
        if len(edge) > 0:
            print(f"   first item:\n{edge[0]}")
        else:
            print("   file is empty.")
        
        all_edges.append(edge)
    
    if len(all_edges) == 0:
        print("🚫 沒有任何 edge 檔案被讀到，無法合併。")
        return

    edges_combined = np.concatenate(all_edges, axis=0)
    print(f"🔗 Combined shape: {edges_combined.shape}")

    np.save(output_path, edges_combined)
    print(f"✅ Saved combined anm_edges to {output_path}")


import numpy as np
import os

def con_train_smiles_npy(npy_path_list, output_path):
    all_smiles = []
    
    for path in npy_path_list:
        if not os.path.exists(path):
            print(f"⚠️ 檔案不存在: {path}")
            continue
        
        smiles = np.load(path, allow_pickle=True)
        print(f"✅ Loaded {path}")
        print(f"   length: {len(smiles)}")
        if len(smiles) > 0:
            print(f"   first 3 smiles: {smiles[:3]}")
        else:
            print("   file is empty.")
        
        all_smiles.extend(smiles.tolist())
    
    if len(all_smiles) == 0:
        print("🚫 沒有任何 smiles 被讀到，無法合併。")
        return
    
    combined = np.array(all_smiles, dtype=object)
    print(f"🔗 Combined total smiles: {len(combined)}")
    
    np.save(output_path, combined)
    print(f"✅ Saved combined train_smiles to {output_path}")

import numpy as np
import os

def con_train_npz(npz_path_list, output_path):
    all_names = []
    all_lig_coords = []
    all_lig_one_hot = []
    all_lig_mask = []
    all_pocket_coords = []
    all_pocket_one_hot = []
    all_pocket_mask = []
    
    lig_offset = 0
    pocket_offset = 0
    
    for path in npz_path_list:
        if not os.path.exists(path):
            print(f"⚠️ 檔案不存在: {path}")
            continue
        
        data = np.load(path, allow_pickle=True)
        print(f"✅ Loaded {path}")
        print(f"   number of samples in names: {len(data['names'])}")
        print(f"   lig_coords shape: {data['lig_coords'].shape}")
        print(f"   pocket_coords shape: {data['pocket_coords'].shape}")
        
        all_names.extend(data["names"].tolist())
        
        all_lig_coords.append(data["lig_coords"])
        all_lig_one_hot.append(data["lig_one_hot"])
        all_lig_mask.append(data["lig_mask"] + lig_offset)
        
        all_pocket_coords.append(data["pocket_coords"])
        all_pocket_one_hot.append(data["pocket_one_hot"])
        all_pocket_mask.append(data["pocket_mask"] + pocket_offset)
        
        # update offsets
        if len(data["lig_mask"]) > 0:
            lig_offset += data["lig_mask"].max() + 1
        if len(data["pocket_mask"]) > 0:
            pocket_offset += data["pocket_mask"].max() + 1
    
    if len(all_names) == 0:
        print("🚫 沒有任何 train.npz 檔案被讀到，無法合併。")
        return
    
    # concatenate all arrays
    lig_coords = np.concatenate(all_lig_coords, axis=0)
    lig_one_hot = np.concatenate(all_lig_one_hot, axis=0)
    lig_mask = np.concatenate(all_lig_mask, axis=0)
    pocket_coords = np.concatenate(all_pocket_coords, axis=0)
    pocket_one_hot = np.concatenate(all_pocket_one_hot, axis=0)
    pocket_mask = np.concatenate(all_pocket_mask, axis=0)
    
    np.savez(
        output_path,
        names=np.array(all_names, dtype=object),
        lig_coords=lig_coords,
        lig_one_hot=lig_one_hot,
        lig_mask=lig_mask,
        pocket_coords=pocket_coords,
        pocket_one_hot=pocket_one_hot,
        pocket_mask=pocket_mask
    )
    
    print(f"✅ Saved combined train.npz to {output_path}")
    print(f"   total names: {len(all_names)}")
    print(f"   lig_coords shape: {lig_coords.shape}")
    print(f"   pocket_coords shape: {pocket_coords.shape}")
