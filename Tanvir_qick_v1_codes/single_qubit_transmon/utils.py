# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 21:09:52 2025

@author: Tanvir
"""

import h5py
import json
import os
import time
import numpy as np
import matplotlib.pyplot as plt

def save_experiment_data(data_dict, config_dict, fig_handle, prefix, base_dir=r'C:\_Data'):
    """
    Saves Data (HDF5), Metadata (JSON), and Image (PNG) in structured folders.
    
    Args:
        data_dict (dict): Keys are dataset names (str), Values are numpy arrays.
        config_dict (dict): The experiment configuration (metadata).
        fig_handle (plt.Figure): The matplotlib figure object to save.
        prefix (str): A name for the file (e.g., 'T1rho_Gain1000').
        base_dir (str): The root directory (e.g., C:\_Data).
    """
    
    # 1. Generate Timestamps and Directory Paths
    t_struct = time.localtime()
    date_str = time.strftime('%Y%m%d', t_struct) # e.g., 20251125
    time_str = time.strftime('%H%M%S', t_struct) # e.g., 143005
    
    # Define the three target directories
    dir_images = os.path.join(base_dir, 'images', date_str)
    dir_datas = os.path.join(base_dir, 'datas', date_str)
    dir_meta = os.path.join(base_dir, 'metadata', date_str)
    
    # Create them if they don't exist
    for d in [dir_images, dir_datas, dir_meta]:
        os.makedirs(d, exist_ok=True)
        
    base_filename = f"{time_str}_{prefix}"
    
    # ======================================================
    # 2. SAVE IMAGE (.png)
    # ======================================================
    if fig_handle is not None:
        img_fn = os.path.join(dir_images, base_filename + ".png")
        fig_handle.savefig(img_fn, dpi=150, bbox_inches='tight')
        print(f"[Saved] Image:    {img_fn}")

    # ======================================================
    # 3. SAVE DATA (.h5)
    # ======================================================
    data_fn = os.path.join(dir_datas, base_filename + ".h5")
    with h5py.File(data_fn, 'w') as f:
        # Create a group for data
        grp = f.create_group("data")
        for key, val in data_dict.items():
            # Save as compressed datasets
            try:
                grp.create_dataset(key, data=val, compression="gzip")
            except:
                # Fallback for scalars or strings
                grp.create_dataset(key, data=val)
                
        # OPTIONAL: Save config as attributes in HDF5 too (for convenience)
        # We stringify complex types to avoid HDF5 errors
        f.attrs['creation_time'] = time.asctime(t_struct)
        for k, v in config_dict.items():
            try:
                f.attrs[k] = v
            except:
                f.attrs[k] = str(v)
    print(f"[Saved] HDF5:     {data_fn}")

    # ======================================================
    # 4. SAVE METADATA (.json) - Separate Folder
    # ======================================================
    meta_fn = os.path.join(dir_meta, base_filename + ".json")
    
    # Helper to convert numpy types to Python types for JSON serialization
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer): return int(obj)
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super(NumpyEncoder, self).default(obj)
            
    with open(meta_fn, 'w') as f:
        json.dump(config_dict, f, cls=NumpyEncoder, indent=4)
        
    print(f"[Saved] Metadata: {meta_fn}")
    return