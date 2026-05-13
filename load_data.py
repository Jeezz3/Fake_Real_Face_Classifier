from dataloader import ImageDataset
import pandas as pd
from torch.utils.data import DataLoader

def load_data(metadata):
    df = pd.read_csv(metadata)
    return df

def sort_class(df):
    positive_df = df.loc[df['label'] == 'real']
    negative_df = df.loc[df['label'] == 'fake']

    return positive_df, negative_df

def split_data(df,test_size, valid_size = 0):
    train_size = 1 - test_size
    training_set = df.sample(frac=train_size)
    testing_set = df.drop(training_set.index)
    return training_set, testing_set

def create_dataloader(df,data_dir,img_transform,label_transform, batch_size = 64, shuffle = True):
    dataset = ImageDataset(df,data_dir,img_transform,label_transform)
    return DataLoader(dataset,batch_size, shuffle)
    
def label_transform(label):
    return 0 if label == 'fake' else 1

