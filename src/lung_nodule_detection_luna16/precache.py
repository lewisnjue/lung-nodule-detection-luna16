# src/lung_nodule_detection_luna16/prepcache.py
from torch.utils.data import DataLoader
from tqdm import tqdm
from lung_nodule_detection_luna16.dsets import LunaDataset

if __name__ == "__main__":
    ds = LunaDataset(sortby_str="series_uid")  # no augmentation, sorted by scan
    dl = DataLoader(ds, batch_size=64, num_workers=4)
    for _ in tqdm(dl):
        pass
