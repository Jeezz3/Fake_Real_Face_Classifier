from mobilenetv3 import mobilenetv3_large
from load_data import *
from image_transform import img_transform


import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import json
import os

def data_preparation(csv_file,data_dir, val_ratio, test_ratio, batch):
    df = load_data(csv_file)

    pos_df, neg_df = sort_class(df)

    pos_training_set, pos_testing_set = split_data(pos_df,test_ratio)
    neg_training_set, neg_testing_set = split_data(neg_df,test_ratio)

    pos_training_set, pos_validation_set = split_data(pos_training_set,val_ratio/(1-test_ratio))
    neg_training_set, neg_validation_set = split_data(neg_training_set,val_ratio/(1-test_ratio))

    print("Dataset size")
    print("Positve: ")
    print(f"Train: {len(pos_training_set)}")
    print(f"valid: {len(pos_validation_set)}")
    print(f"Test: {len(pos_testing_set)}")

    print("Negative ")
    print(f"Train: {len(neg_training_set)}")
    print(f"valid: {len(neg_validation_set)}")
    print(f"Test: {len(neg_testing_set)}")


    training_set = pd.concat([pos_training_set,neg_training_set])
    validation_set = pd.concat([pos_validation_set,neg_validation_set])
    testing_set = pd.concat([pos_testing_set,neg_testing_set])

    train_loader = create_dataloader(training_set, data_dir, img_transform, label_transform, batch, True)
    valid_loader = create_dataloader(validation_set, data_dir, img_transform, label_transform, batch, False)
    test_loader = create_dataloader(testing_set, data_dir, img_transform, label_transform, 1, False)

    return train_loader, valid_loader, test_loader

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    running_loss = 0
    running_corrects = 0
    total_samples = 0

    for images, labels in tqdm(dataloader,desc="Training", unit="batch"):
        images = images.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = (torch.sigmoid(outputs) > 0.5).int()
        running_loss += loss.item() * images.size(0)
        running_corrects += torch.sum(preds == labels).item()
        total_samples += labels.size(0)
    
    avg_loss = running_loss / total_samples
    avg_acc = running_corrects / total_samples

    return avg_loss, avg_acc

def eval_model(model,dataloader,criterion,device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader,desc="validation",unit='batch'):
            images, labels = images.to(device), labels.to(device).float().unsqueeze(1)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            preds = (torch.sigmoid(outputs) > 0.5).int()
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels).item()
            total_samples += labels.size(0)
    
    avg_loss = running_loss / total_samples
    avg_acc = running_corrects / total_samples
    
    return avg_loss, avg_acc


def freeze_layers(model,freeze_layers):
    for idx,layer in enumerate(model.features):
        if idx in freeze_layers:
            for param in layer.parameters():
                param.requires_grad = False
    
    for param in model.classifier.parameters():
        param.requires_grad = True

    return model

def transfer_learning(num_classes,
                      metadata, base_dir, validation_ratio, test_ratio,
                      pretrained_dir, lr, momentum, decay, batch, epoch, unfreeze_layers,
                      save_dir,
                      device):
    
    os.makedirs(save_dir,exist_ok=True )
    
    model = mobilenetv3_large(num_classes=1000)
    model.load_state_dict(torch.load(pretrained_dir))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,num_classes)
    model = freeze_layers(model,unfreeze_layers) #0 -- 15
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum,weight_decay=decay)
    criterion = nn.BCEWithLogitsLoss()

    train_loader, val_loader, test_loader = data_preparation(metadata,base_dir,validation_ratio,test_ratio,batch)


    for i in range(epoch):
        print(f"Epoch: {i}")
        train_loss, train_acc = train_one_epoch(model,train_loader,optimizer,criterion,device)
        val_loss, val_acc = eval_model(model,val_loader,criterion,device)
        print(f"train loss: {train_loss}, train acc: {train_acc}")
        print(f"val loss: {val_loss}, val acc: {val_acc}")

        model_name = f"mobilenet_epoch_{i}.pth"
        torch.save(model.state_dict(),os.path.join(save_dir,model_name))

        checkpoint = {
            'epoch': i,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss
        }
        checkpoint_name = f"checkpoint_mobilenet_epoch_{i}.pth"
        torch.save(checkpoint,os.path.join(save_dir,checkpoint_name))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_file_name = 'config.json'

    with open(config_file_name, 'r') as f:
        config = json.load(f)
    
    data_setting = config['data_setting']
    train_setting = config['training_setting']
    save_setting = config['save_setting']



    transfer_learning(1,data_setting['metadata'],data_setting['base_dir'],data_setting['val_ratio'],data_setting['test_ratio'],
                      train_setting['pretrained_model'],train_setting['learning_rate'],train_setting['momentum'],
                      train_setting['weight_decay'],train_setting['batch_size'],train_setting['epoch'],train_setting['unfreeze_layers'],
                      os.path.join(save_setting['save_dir'],config_file_name[:-5]),
                      device)




