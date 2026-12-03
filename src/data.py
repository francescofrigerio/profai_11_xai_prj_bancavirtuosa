"""
     Here we load dataset and dataloader
     
     The function load_dataset implements this utility.
     
     The load_dataset function return datataset_dict , loaders_dict transorm_dict 
     for train val test data.
     
     So in the project we can access anywhere to train , val and test data
     for both lr and cnn . The format of x_data is different between lr(1,28x28) and cnn (3,128,128)
     so we need a different structiure as datataset , loaders transorm.
     datataset_lr and datataset_cnn 
     loaders_lr and loaders_cnn 
     transorm_lr and transorm_cnv 
     
     The detail of the structure is as next:
     1. For example val_lr is a TransformedDataset constructed using Subset(trainval_base, val_idx), 
     with original_indices set to val_idx.
     
     2. The validation DataLoader has shuffle=False, so it returns samples in the order specified by val_idx.
    
     3. The function data_to_input_lr copies images and labels into X_input and y_input�maintaining 
     the order of the batches and concatenates the IDs (idx) in that same order.

     Consequently, X_val_lr[i], y_val_lr[i], and idx_val_lr[i] all correspond 
     to the same sample. train_idx is not involved in this loading process.
"""
import json
from pathlib import Path

# pytorch
import torch

# preprocessd dataset with pytorch
from IPython.utils.io import capture_output
from torchvision import datasets , transforms 

# computer vision with pytorch
from torch.utils.data import Subset , Dataset , DataLoader

from sklearn.model_selection import train_test_split
from logger import LOGGER
from config import CONFIG
from constants import IMAGENET_MEAN_TRANSFORM , IMAGENET_STD_TRANSFORM

class TransformedDataset(Dataset):
    """
        Here we Transform Data for DataLoader
        and wrap Dataset to save index of the images
    """
    def __init__(self, dataset, transform, original_indices=None):
        self.dataset = dataset
        self.transform = transform
        self.original_indices = original_indices

    def __len__(self):
        """
        """
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        if self.transform:
            image = self.transform(image)

        if self.original_indices is not None:
            # get original idx from idx of subset
            original_idx = int(self.original_indices[idx])
        else:
            original_idx = idx

        return image, label, original_idx

    def idx_dataset_position_old(self):
        idx_position = {  int(original_idx): position
                            for position, original_idx in enumerate(self.original_indices)
                        }
        return idx_position
        
    def idx_dataset_position(self):
        """
            original idx -> position inside this dataset

            - id_dataset: the original identifier of the image within the dataset.
            - position: the position of the image within the current dataset.(Subset)
            
            They are both needed because the images will be selected and saved 
            using their original identifiers. 
            To retrieve them from the current dataset, we must convert the identifier 
            into the actual position.

            Example:
            idx_to_pos = dataset.idx_dataset_position()
            position = idx_to_pos[original_idx]

        """
        dict_result = {}
        if self.original_indices is None:
            dict_result = {i: i for i in range(len(self))}
        else:
            dict_result = {
                           int(original_idx):
                           position for position, original_idx in enumerate(self.original_indices)
                          }
        return dict_result
        

def load_datasets(cfg=CONFIG,logger=LOGGER):
    """
       The transform (x - mean) / std (mean and std of ImageNet) is mandatory 
       to pass images at DenseNet model . 
       DenseNet expect pixels are passed  
       with this specify media/std to calc correctly logit and gradients.
       
       return idx on DataLoader
       For test_lr and test_cnn, idx corresponds to the original index from `test_base`, 
       because both use `test_base` directly, without a `Subset`.

       For train_lr, val_lr, `train_cnn`, and `val_cnn`, however, `idx` 
       is relative to the `Subset`. If you wish to save the original indices 
       for the training and validation sets as well, we will need 
       to handle this case separately.

       """
    transform_lr = transforms.Compose([ transforms.Grayscale(num_output_channels=1),
                                        # Transform to tensor
                                        transforms.ToTensor(),
                                      ])

    transform_cnn = transforms.Compose([ # Increase the size image
                                         transforms.Resize((128, 128)),
                                         # Convert to tensors
                                         transforms.ToTensor(),
                                        # expand channels 
                                        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x), # Espande a 3 canali
                                        # normalize img
                                        transforms.Normalize(
                                        # mean=   [0.485, 0.456, 0.406],
                                        # std=[0.229, 0.224, 0.225]
                                        mean  =  IMAGENET_MEAN_TRANSFORM,
                                        std  =IMAGENET_STD_TRANSFORM
                                        )
                                        ])

    with capture_output():
        trainval_base = datasets.MNIST(root="./data",
                                       train=True,
                                       download=True,
                                       transform=None
                                      )

        test_base = datasets.MNIST(root="./data",
                                   train=False,
                                   download=True,
                                   transform=None
                                    )

    # (dataset Torch standard function as MNIST)
    targets = trainval_base.targets
    
    # split size (ex. 6000 su 54000 = ~11.1%)
    val_fraction = cfg.VAL_SIZE / len(trainval_base)
    
    # get stratify indexes for train and validation
    # stratify=targets: scikit-learn set the % for every class
    #  (from '0' to '9') as same as train_indices and val_indices.
    train_idx, val_idx = train_test_split( range(len(trainval_base)),
                                                test_size=val_fraction,
                                                stratify=targets,
                                                random_state=cfg.SEED
                                         )
    
    # Regressione Logistic View
    # When we use Subset(trainval_base, train_idx), 
    # the idx parameter on the SubSet builder
    # refers to the position 
    # within the Subset, not the original index 
    # from trainval_base.
    train_lr = TransformedDataset(Subset(trainval_base, 
                                         train_idx), 
                                         transform_lr,
                                         train_idx)
    
    val_lr = TransformedDataset(Subset(trainval_base, 
                                       val_idx), 
                                       transform_lr,
                                       val_idx)
    
    test_lr = TransformedDataset(test_base, 
                                 transform_lr)

    # DenseNet View
    train_cnn = TransformedDataset(Subset(trainval_base, 
                                          train_idx), 
                                          transform_cnn,
                                          train_idx)
    
    val_cnn = TransformedDataset(Subset(trainval_base, 
                                        val_idx), 
                                        transform_cnn,
                                        val_idx )
    
    test_cnn = TransformedDataset(test_base, 
                                  transform_cnn)

    # DataLoader distinti
    datasets_dict = { "trainval": trainval_base,
                      "test": test_base,
                      "train_idx": train_idx,
                      "val_idx": val_idx,
                    }


    transform_cnn_dict = { "train": train_cnn,
                           "val": val_cnn,
                           "test": test_cnn  
                        }
    
    loaders_dict = { "lr": {
                "train": DataLoader(train_lr, batch_size=cfg.BATCH_SIZE, shuffle=True),
                "val": DataLoader(val_lr, batch_size=cfg.BATCH_SIZE, shuffle=False),
                "test": DataLoader(test_lr, batch_size=cfg.BATCH_SIZE, shuffle=False
                 )
            },
        "cnn": {
            "train": DataLoader(train_cnn, batch_size=cfg.BATCH_SIZE, shuffle=True),
            "val": DataLoader(val_cnn, batch_size=cfg.BATCH_SIZE, shuffle=False),
            "test": DataLoader(test_cnn, batch_size=cfg.BATCH_SIZE, shuffle=False)
        }
    }

    return datasets_dict , loaders_dict , transform_cnn_dict

      
def data_to_input_lr( dataloader_ , 
                      channels , 
                      w , 
                      h ):
    """
        load data from dataset 
        to input struct for lr
    """
    # Alloc tensors 1, 28, 28
    X_input = torch.empty((len(dataloader_.dataset),  channels , w , h),
                dtype=torch.float32)
    y_input = torch.empty((len(dataloader_.dataset),),
                dtype=torch.int64)
    idx_list = []

    start = 0
    # for images, labels in dataloader_:
    for images, labels, idx in dataloader_:
        # images shape (64, 1, 28, 28) -> X
        # labels shape (64,)           -> y
        n = images.size(0)

        if tuple(images.shape[1:]) != (channels, w, h):
            raise ValueError(
                f"Forma immagini inattesa: {tuple(images.shape[1:])}; "
                f"attesa {(channels, w, h)}"
            )
        
        X_input[start:start+n].copy_(images)
        y_input[start:start+n].copy_(labels)
        idx_list.append(idx)

        start += n

    if start != len(dataloader_.dataset):
        raise ValueError(
            f"Sample Number: {start}; "
            f"Sample Expected: {len(dataloader_.dataset)}"
        )

    # flat the tensor only for baseline
    X_input = X_input.reshape(X_input
                              .shape[0], -1).numpy()
    y_input = y_input.numpy()
    # idx = torch.cat(idx_list, dim=0)
    idx = torch.cat(idx_list, dim=0).cpu().numpy()
    
    return X_input , y_input , idx

def debug_iter_dataloader(dataloader_):
    """
        Number elements batch: 3
        Type batch: <class 'list'>
        Element 0: shape=torch.Size([64, 3, 128, 128]), dtype=torch.float32
        Element 1: shape=torch.Size([64]), dtype=torch.int64
        Element 2: shape=torch.Size([64]), dtype=torch.int64
    """
    batch = next(iter(dataloader_))
            
    print("Numero elementi nel batch:", len(batch))
    print("Tipo batch:", type(batch))
            
    for i, item in enumerate(batch):
        print(f"Elemento {i}: shape={item.shape}, dtype={item.dtype}")
        
def get_images_labels(dataset_,flag_data_loader=True,idx_dataset=0,
                      cfg=CONFIG,logger=LOGGER):
    """
         load image from idx
    """
    if flag_data_loader:
        # once
        dataloader = DataLoader(dataset_, batch_size=32, shuffle=True)
        logger.debug(len(dataset_), "Images,", len(dataset_.class_to_idx), "identity")
        dataiter = iter(dataloader)
        # images and labels are pytorch tensors 
        images_, labels_ = next(dataiter)
    else:
        image, label = dataset_[idx_dataset]
        # images_ = [image]
        # labels_ = [label]
        # torch.stack() takes an input list of tensor and stack along new dimension.
        images_ = torch.stack([image])
        # builds a new tensor starting by list
        labels_ = torch.tensor([label])
    return images_, labels_
