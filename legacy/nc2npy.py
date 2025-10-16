import xarray as xr
import numpy as np
import os
from tqdm import tqdm


def convert_nc_to_npy(nc_path, output_dir):
    """
    读取 NetCDF 文件并将其中的数据变量保存为单独的 .npy 文件。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    print(f"Opening NetCDF file: {nc_path}")
    try:
        with xr.open_dataset(nc_path) as ds:
            print("Dataset opened successfully. Variables to be converted:")
            data_vars = list(ds.data_vars)
            print(data_vars)
            
            for var_name in tqdm(data_vars, desc="Converting variables to .npy"):
                output_path = os.path.join(output_dir, f"{var_name}.npy")
                
                print(f"\nProcessing '{var_name}'...")
                data_array = ds[var_name].values
                
                print(f"  - Data shape: {data_array.shape}")
                print(f"  - Data type: {data_array.dtype}")
                
                np.save(output_path, data_array)
                print(f"  - Saved to: {output_path}")
                
    except FileNotFoundError:
        print(f"Error: The file {nc_path} was not found.")
        return
    except Exception as e:
        print(f"An error occurred: {e}")
        return

    print("\nConversion complete!")
    print(f"All .npy files are saved in: {output_dir}")

if __name__ == '__main__':
    SOURCE_NC_FILE = "./test_data/E2EWaveDataset.nc"
    NPY_OUTPUT_DIR = "./test_data/E2EWaveDataset_train_npy/"

    convert_nc_to_npy(SOURCE_NC_FILE, NPY_OUTPUT_DIR)