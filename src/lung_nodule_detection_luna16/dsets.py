import os
import copy
import csv
import functools
import logging
import math
import random
from collections import namedtuple
from pathlib import Path

import diskcache
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from lung_nodule_detection_luna16.utils import XyzTuple, xyz2irc

DEFAULT_MHD_DATA_FOLDER = Path(
    os.environ.get(
        "LUNA_DATA_DIR",
        "/kaggle/input/datasets/avc0706/luna16/",
    )
)
RAW_CACHE_DIR = Path(
    os.environ.get(
        "LUNA_CACHE_DIR",
        "data-unversioned/cache/luna_raw",
    )
)
RAW_CACHE_SIZE_GB = int(os.environ.get("LUNA_CACHE_SIZE_GB", "20"))
if RAW_CACHE_SIZE_GB <= 0:
    raise ValueError("LUNA_CACHE_SIZE_GB must be greater than zero")

raw_cache = diskcache.FanoutCache(
    str(RAW_CACHE_DIR),
    size_limit=RAW_CACHE_SIZE_GB * 1024**3,
    eviction_policy="least-recently-used",
)
log = logging.getLogger(__name__)


def getCtAugmentedCandidate(
        augmentation_dict,
        series_uid,
        center_xyz,
        width_irc,
        use_cache=True,
):
    if use_cache:
        ct_chunk, center_irc = getCtRawCandidate(series_uid, center_xyz, width_irc)
    else:
        ct = getCt(series_uid)
        ct_chunk, center_irc = ct.getRawCandidate(center_xyz, width_irc)

    ct_t = torch.tensor(ct_chunk).unsqueeze(0).unsqueeze(0).to(torch.float32)

    transform_t = torch.eye(4)

    for i in range(3):
        if 'flip' in augmentation_dict:
            if random.random() > 0.5:
                transform_t[i, i] *= -1

        if 'offset' in augmentation_dict:
            offset_float = augmentation_dict['offset']
            random_float = (random.random() * 2 - 1)
            transform_t[i, 3] = offset_float * random_float

        if 'scale' in augmentation_dict:
            scale_float = augmentation_dict['scale']
            random_float = (random.random() * 2 - 1)
            transform_t[i, i] *= 1.0 + scale_float * random_float

    if 'rotate' in augmentation_dict:
        angle_rad = random.random() * math.pi * 2
        s = math.sin(angle_rad)
        c = math.cos(angle_rad)

        rotation_t = torch.tensor([
            [c, -s, 0, 0],
            [s, c, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        transform_t @= rotation_t

    affine_t = F.affine_grid(
        transform_t[:3].unsqueeze(0).to(torch.float32),
        ct_t.size(),
        align_corners=False,
    )

    augmented_chunk = F.grid_sample(
        ct_t,
        affine_t,
        padding_mode="border",
        align_corners=False,
    ).to('cpu')

    if 'noise' in augmentation_dict:
        noise_t = torch.randn_like(augmented_chunk)
        noise_t *= augmentation_dict['noise']
        augmented_chunk += noise_t

    return augmented_chunk[0], center_irc





CandidateInfoTuple = namedtuple(
    "CandidateInfoTuple",
    "isNodule_bool, diameter_mm, series_uid, center_xyz",
)
DATA_FOLDER = DEFAULT_MHD_DATA_FOLDER


@functools.lru_cache(maxsize=1)
def getCandidateInfoList(
    require_on_disk=True,
    mhd_data_folder=DEFAULT_MHD_DATA_FOLDER,
    annotations_csv=Path(f"{DEFAULT_MHD_DATA_FOLDER}/annotations.csv"),
    candidates_csv=Path(f"{DEFAULT_MHD_DATA_FOLDER}/candidates.csv"),
):
    data_directory = Path(mhd_data_folder)
    mhd_files = list(data_directory.rglob("subset*/*.mhd"))
    if not mhd_files:
        print(f"Warning: No .mhd files found under {data_directory}")

    present_on_disk_set = {path.stem for path in mhd_files}
    diameter_dict = {}

    with open(annotations_csv, "r", newline="") as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            annotationCenter_xyz = tuple(float(x) for x in row[1:4])
            annotationDiameter_mm = float(row[4])
            diameter_dict.setdefault(series_uid, []).append(
                (annotationCenter_xyz, annotationDiameter_mm)
            )

    candidateInfo_list = []
    with open(candidates_csv, "r", newline="") as f:
        for row in list(csv.reader(f))[1:]:
            series_uid = row[0]
            if require_on_disk and series_uid not in present_on_disk_set:
                continue

            isNodule_bool = bool(int(row[4]))
            candidateCenter_xyz = tuple(float(x) for x in row[1:4])
            candidateDiameter_mm = 0.0

            for annotationCenter_xyz, annotationDiameter_mm in diameter_dict.get(
                series_uid, []
            ):
                within_bounds = all(
                    abs(candidateCenter_xyz[i] - annotationCenter_xyz[i])
                    <= annotationDiameter_mm / 4
                    for i in range(3)
                )
                if within_bounds:
                    candidateDiameter_mm = annotationDiameter_mm
                    break

            candidateInfo_list.append(
                CandidateInfoTuple(
                    isNodule_bool,
                    candidateDiameter_mm,
                    series_uid,
                    candidateCenter_xyz,
                )
            )

    candidateInfo_list.sort(reverse=True)
    return candidateInfo_list


class Ct:
    def __init__(self, series_uid, mhd_data_folder=DEFAULT_MHD_DATA_FOLDER):
        data_directory = Path(mhd_data_folder)
        matches = list(data_directory.rglob(f"subset*/{series_uid}.mhd"))
        if not matches:
            raise FileNotFoundError(
                f"No .mhd file found for series_uid={series_uid!r} under {data_directory}"
            )

        ct_mhd = sitk.ReadImage(str(matches[0]))
        self.series_uid = series_uid
        ct_a = np.array(sitk.GetArrayFromImage(ct_mhd), dtype=np.float32)
        ct_a.clip(-1000, 1000, out=ct_a)
        self.hu_a = ct_a
        self.origin_xyz = XyzTuple(*ct_mhd.GetOrigin())
        self.vxSize_xyz = XyzTuple(*ct_mhd.GetSpacing())
        self.direction_a = np.array(ct_mhd.GetDirection()).reshape(3, 3)

    def getRawCandidate(self, center_xyz, width_irc):
        center_irc = xyz2irc(
            center_xyz,
            self.origin_xyz,
            self.vxSize_xyz,
            self.direction_a,
        )

        slice_list = []
        pad_list = []
        for axis, center_val in enumerate(center_irc):
            start_ndx = int(round(center_val - width_irc[axis] / 2))
            end_ndx = int(start_ndx + width_irc[axis])

            # Clamp to valid array bounds and record required padding
            pad_before = max(0, -start_ndx)
            pad_after = max(0, end_ndx - self.hu_a.shape[axis])

            clamped_start = max(0, start_ndx)
            clamped_end = min(self.hu_a.shape[axis], end_ndx)

            slice_list.append(slice(clamped_start, clamped_end))
            pad_list.append((pad_before, pad_after))

        ct_chunk = self.hu_a[tuple(slice_list)]
        if any(before > 0 or after > 0 for before, after in pad_list):
            ct_chunk = np.pad(
                ct_chunk,
                pad_width=pad_list,
                mode="constant",
                constant_values=-1000.0,
            )

        return ct_chunk, center_irc


@functools.lru_cache(maxsize=2, typed=True)
def getCt(series_uid):
    return Ct(series_uid)


@raw_cache.memoize(typed=True)
def getCtRawCandidate(series_uid, center_xyz, width_irc):
    ct = getCt(series_uid)
    ct_chunk, center_irc = ct.getRawCandidate(center_xyz, width_irc)
    return ct_chunk, center_irc


class LunaDataset(Dataset):
    def __init__(self,
                 val_stride=0,
                 isValSet_bool=None,
                 series_uid=None,
                 sortby_str='random',
                 ratio_int=0,
                 augmentation_dict=None,
                 candidateInfo_list=None,
                 ):
        self.ratio_int = ratio_int
        self.augmentation_dict = augmentation_dict

        if candidateInfo_list:
            self.candidateInfo_list = copy.copy(candidateInfo_list)
            self.use_cache = False
        else:
            self.candidateInfo_list = copy.copy(
                getCandidateInfoList(mhd_data_folder=DEFAULT_MHD_DATA_FOLDER)
            )
            self.use_cache = True

        if series_uid:
            self.candidateInfo_list = [
                x for x in self.candidateInfo_list if x.series_uid == series_uid
            ]

        if isValSet_bool:
            assert val_stride > 0, val_stride
            self.candidateInfo_list = self.candidateInfo_list[::val_stride]
            assert self.candidateInfo_list
        elif val_stride > 0:
            del self.candidateInfo_list[::val_stride]
            assert self.candidateInfo_list

        if sortby_str == 'random':
            random.shuffle(self.candidateInfo_list)
        elif sortby_str == 'series_uid':
            self.candidateInfo_list.sort(key=lambda x: (x.series_uid, x.center_xyz))
        elif sortby_str == 'label_and_size':
            pass
        else:
            raise Exception("Unknown sort: " + repr(sortby_str))

        self.negative_list = [
            nt for nt in self.candidateInfo_list if not nt.isNodule_bool
        ]
        self.pos_list = [nt for nt in self.candidateInfo_list if nt.isNodule_bool]

        log.info("{!r}: {} {} samples, {} neg, {} pos, {} ratio".format(
            self,
            len(self.candidateInfo_list),
            "validation" if isValSet_bool else "training",
            len(self.negative_list),
            len(self.pos_list),
            '{}:1'.format(self.ratio_int) if self.ratio_int else 'unbalanced'
        ))

    def shuffleSamples(self):
        if self.ratio_int:
            random.shuffle(self.negative_list)
            random.shuffle(self.pos_list)

    def __len__(self):
        # i will hard code but change because am not using full dataset for now;
        #if self.ratio_int:
        #    return 200000  # change later
        return len(self.candidateInfo_list)

    def __getitem__(self, ndx):
        if self.ratio_int:
            pos_ndx = ndx // (self.ratio_int + 1)

            if ndx % (self.ratio_int + 1):
                neg_ndx = ndx - 1 - pos_ndx
                neg_ndx %= len(self.negative_list)
                candidateInfo_tup = self.negative_list[neg_ndx]
            else:
                pos_ndx %= len(self.pos_list)
                candidateInfo_tup = self.pos_list[pos_ndx]
        else:
            candidateInfo_tup = self.candidateInfo_list[ndx]

        width_irc = (32, 48, 48)

        if self.augmentation_dict:
            candidate_t, center_irc = getCtAugmentedCandidate(
                self.augmentation_dict,
                candidateInfo_tup.series_uid,
                candidateInfo_tup.center_xyz,
                width_irc,
                self.use_cache,
            )
        elif self.use_cache:
            candidate_a, center_irc = getCtRawCandidate(
                candidateInfo_tup.series_uid,
                candidateInfo_tup.center_xyz,
                width_irc,
            )
            candidate_t = torch.from_numpy(candidate_a).to(torch.float32)
            candidate_t = candidate_t.unsqueeze(0)
        else:
            ct = getCt(candidateInfo_tup.series_uid)
            candidate_a, center_irc = ct.getRawCandidate(
                candidateInfo_tup.center_xyz,
                width_irc,
            )
            candidate_t = torch.from_numpy(candidate_a).to(torch.float32)
            candidate_t = candidate_t.unsqueeze(0)

        pos_t = torch.tensor(
            [not candidateInfo_tup.isNodule_bool, candidateInfo_tup.isNodule_bool],
            dtype=torch.long,
        )

        return candidate_t, pos_t, candidateInfo_tup.series_uid, torch.tensor(center_irc)
