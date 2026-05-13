import os
from PIL import Image
import torch
import pandas as pd
from torch.utils.data import Dataset

class ImageDataset(Dataset):
    def __init__(self,df, data_dir, img_transform, label_transform):
        self.df = df
        self.data_dir = data_dir
        self.img_dir = self.df['filepath']
        self.label = self.df['label']
        self.img_transform = img_transform
        self.label_transform = label_transform

    def __len__(self):
        return len(self.label)
    
    def __getitem__(self,idx):
        img_path = os.path.join(self.data_dir,self.img_dir.iloc[idx])
        label = self.label.iloc[idx]
        image = Image.open(img_path).convert("RGB")
        if self.img_transform:
            image = self.img_transform(image)
        if self.label_transform:
            label = self.label_transform(label)
        return image, label
        
            


