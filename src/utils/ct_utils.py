import os
from collections import Counter
from glob import glob
from typing import List, Dict, Any, Union

import numpy as np
import pandas as pd
from natsort import natsorted

from .multiprocess_agent import multiprocess_agent

# Constants
UNAFFECTED = 0
AFFECTED = 1
LEFT = 0
RIGHT = 1
MALE = 0
FEMALE = 1

# Info Key Constants
KL_UNAFFECTED = "KL_Unaffected"
KL_AFFECTED = "KL_Affected"
CROWE_UNAFFECTED = "Crowe_Unaffected"
CROWE_AFFECTED = "Crowe_Affected"


def disease_category_to_int(disease_cat: str, name: str) -> int:
    if disease_cat == "SIF" or disease_cat == "FAI":
        disease_cat = 3
    elif disease_cat == "S":
        disease_cat = 2
    elif disease_cat == "P":
        disease_cat = 1
    elif disease_cat == "N":
        disease_cat = 0
    else:
        raise ValueError(f"Unknown disease category: {disease_cat}, name: {name}")

    return disease_cat


def get_info(name: str, affection_status: int, info_df: pd.DataFrame) -> (int, int, int):
    """Retrieve KL and Crowe information based on affection status."""
    keys = {
        UNAFFECTED: (KL_UNAFFECTED, CROWE_UNAFFECTED),
        AFFECTED: (KL_AFFECTED, CROWE_AFFECTED)
    }
    kl_key, crowe_key = keys.get(affection_status)
    if not kl_key:
        raise ValueError(f"Unknown aff value: {affection_status}")

    disease_cat = info_df.loc[name, "Disease category (PS)"]
    disease_cat = disease_category_to_int(disease_cat, name)

    return info_df.loc[name, kl_key], info_df.loc[name, crowe_key], disease_cat


def extract_worker(*args) -> Dict[str, Any]:
    path, file_df, domain_name, structure_names, fold, info_df = args
    fname = os.path.basename(path)
    xlsx_particle_fname = fname.replace(domain_name, structure_names[0])

    temp_name = fname.split('_')[-3]
    if temp_name[-1].isalpha():
        name_idx = 0
    elif temp_name[-1].isdigit():
        name_idx = int(temp_name[-1])
    else:
        raise ValueError(f"Unknown file name: {temp_name}")

    idx = file_df.index[
        file_df[f'local_particles_{structure_names[0]}'] == fr"{domain_name}_{fold}_particles\{xlsx_particle_fname}"][0]

    name, aff_state_str = file_df.loc[idx, "name"].split('_')
    aff_state = UNAFFECTED if aff_state_str == "unaffected" else AFFECTED
    side = LEFT if file_df.loc[idx, "group_side"] == "left" else RIGHT
    sex = MALE if info_df.loc[name, "PatientSex"] == 'M' else FEMALE

    patient_info = info_df.loc[name]
    age, height, weight = patient_info["PatientAge"], patient_info["Height"], patient_info["Weight"]

    try:
        kl, crowe, disease_cat = get_info(name, aff_state, info_df)
    except ValueError as e:
        print(e)

    return {
        'name': name,
        'pid': name_idx,
        'age': age,
        'sex': sex,
        'side': side,
        'height': height,
        'weight': weight,
        'kl': kl,
        'crowe': crowe,
        'disease_cat': disease_cat,
        'aff_state': aff_state,
        'particle_path': path
    }


def extract_data_from_paths(file_df: pd.DataFrame,
                            info_df: pd.DataFrame,
                            domain_name: str,
                            structure_names: List[str],
                            fold: str,
                            data_root: str) -> Dict[str, Dict[int, Dict[str, Any]]]:
    shape_pairs = {}
    particle_pattern = os.path.join(
        data_root,
        f"{domain_name}_{fold}_particles",
        f"{domain_name}*local.particles"
    )

    args = []
    for path in natsorted(glob(particle_pattern)):
        args.append([path, file_df, domain_name, structure_names, fold, info_df])

    results = multiprocess_agent(extract_worker, args, n_workers=4, show_progress=True)

    print(len(results))

    for result in results:
        name = result["name"]
        aff_state = result["aff_state"]
        if name not in shape_pairs:
            shape_pairs[name] = {}
        shape_pairs[name][aff_state] = result

    return shape_pairs


def extract_worker_v2(*args) -> Dict[str, Any]:
    path, file_df, domain_name, fold, name_idx_map = args

    name = path.split(os.sep)[-2]
    aff_state_str = path.split(os.sep)[-3]
    check_name = f"{name}_{aff_state_str}"

    # check info
    name_idx = name_idx_map[name]
    aff_state = UNAFFECTED if aff_state_str == "unaffected" else AFFECTED
    side = LEFT if file_df.loc[check_name, "side"] == "left" else RIGHT
    sex = MALE if file_df.loc[check_name, "sex"] == 'M' else FEMALE
    patient_info = file_df.loc[check_name]
    age = patient_info["age"]
    try:
        height, weight = patient_info["height"], patient_info["weight"]
    except KeyError:
        height, weight = None, None
    kl, crowe, disease_cat = patient_info["kl"], patient_info["crowe"], patient_info["disease_cat"]
    disease_cat = disease_category_to_int(disease_cat, name)

    return {
        'name': name,
        'pid': name_idx,
        'age': age,
        'sex': sex,
        'side': side,
        'height': height,
        'weight': weight,
        'kl': kl,
        'crowe': crowe,
        'disease_cat': disease_cat,
        'aff_state': aff_state,
        'particle_path': path
    }


def extract_data_from_df(file_df: pd.DataFrame,
                         domain_name: str,
                         fold: str,
                         data_root: str,
                         train_names: List,
                         test_names: List) -> Dict[str, Dict[int, Dict[str, Any]]]:
    shape_pairs = {}
    patient_names = [os.path.basename(r) for r in natsorted(glob(os.path.join(data_root, "*", "K*")))]
    patient_names = [element for element, count in Counter(patient_names).items() if count == 2 and element in train_names + test_names]
    name_idx_map = {patients: i for i, patients in enumerate(patient_names)}
    mesh_pattern = os.path.join(data_root, "*", "*", f"{domain_name}_rreg.txt")
    meshes = [p for p in glob(mesh_pattern) if os.path.basename(os.path.dirname(p)) in patient_names]
    assert len(meshes) == len(patient_names) * 2, f"Number of mesh files: {len(glob(mesh_pattern))}, " \
                                                              f"Number of patients: {len(patient_names)}"

    args = []
    for path in natsorted(meshes):
        args.append([path, file_df, domain_name, fold, name_idx_map])

    results = multiprocess_agent(extract_worker_v2, args, n_workers=8, show_progress=True)

    print(len(results))

    for result in results:
        name = result["name"]
        aff_state = result["aff_state"]
        if name not in shape_pairs:
            shape_pairs[name] = {}
        shape_pairs[name][aff_state] = result

    return shape_pairs


def split_train_test(train_names: Union[List, np.ndarray],
                     test_names: Union[List, np.ndarray],
                     shape_pairs: Dict[str, Dict[int, Dict[str, Any]]]) -> \
        (np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray):
    x_train_info, y_train_info, x_test_info, y_test_info = [], [], [], []
    x_test_names = []
    for name, info in shape_pairs.items():
        # If there is only one dictionary within shape_pairs, it is a test shape
        if name not in train_names and name in test_names:
            x_test_info.append(info[UNAFFECTED])
            y_test_info.append(info[AFFECTED])
            x_test_names.append(name)
        elif name in train_names and name not in test_names:
            x_train_info.append(info[UNAFFECTED])
            y_train_info.append(info[AFFECTED])

    return np.array(x_train_info), np.array(y_train_info), np.array(x_test_info), np.array(y_test_info), np.array(
        x_test_names)


if __name__ == '__main__':
    import pandas as pd

    root = r"/Your/Path/To/ShapeDataset"
    data_root = r"/Your/Path/To/DataRoot/registered"
    file_df = pd.read_excel(os.path.join(root, r"femur.xlsx"), sheet_name=0, index_col=0)

    shape_pairs = extract_data_from_df(file_df, "femur", "fold0", data_root)
    print(len(shape_pairs))
    print(shape_pairs.keys())
    print(shape_pairs["xxx"][0])
