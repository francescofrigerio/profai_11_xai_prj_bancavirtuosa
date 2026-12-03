
"""

    Test to verify that load_datasets and data_to_input_lr keep the original indices 
    and the data for the same image aligned between the LR branch and the CNN branch in the validation set.

    What the test specifically verifies:
    Consistency of original indices (`original_idx`): 
    data_to_input_lr(loaders_dict["lr"]["val"], ...) returns X_val, y_val, and idx_val. 
    When iterating over `loaders_dict["cnn"]["val"]`, 
    each element yields `(img_cnn, label_cnn, orig_idx_cnn)`, 
    where `orig_idx_cnn` is derived from `original_indices (val_idx)` and thus corresponds to the original index in `trainval_base` (0–59,999).

    Selection of a validation image with an ID < 6000: 
    The test searches for the first sample in the validation set whose original index is strictly less than 6000 
    (if no such sample exists—for instance, due to a different `SEED` or `VAL_SIZE`—it triggers an explicit `pytest.skip`).

    Association via `idx_dataset_position()` and data verification: 
    The test uses `val_cnn.idx_dataset_position()[target_orig_idx]` to retrieve the internal position within `val_cnn`, 
    extracts the image and label from the CNN `DataLoader`, and verifies that:

    orig_idx_cnn == target_orig_idx

    label_lr == label_cnn

    The LR image (reshaped to `(1, 28, 28)` and scaled to the `[0, 255]` `uint8` range) 
    must correspond to the same original image found in `datasets_dict["trainval"][target_orig_idx]`, 
    and the CNN image (with shape `(3, 128, 128)`) must originate from that exact same sample.

"""

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from constants import IMAGENET_MEAN_TRANSFORM , IMAGENET_STD_TRANSFORM
from config import CONFIG
from logger import LOGGER
from data import data_to_input_lr, load_datasets


def _find_cnn_sample_by_original_idx(cnn_loader, target_orig_idx: int):
    """
        Iter on Dataloader Cnn until found the sample with original_idx to find
    """
    for images, labels, orig_idxs in cnn_loader:
        print(f"start {images.size(0)}")
        for i in range(images.size(0)):
            print(f"search {i} {orig_idxs[i].item()} {target_orig_idx}")
            if int(orig_idxs[i].item()) == target_orig_idx:
                print(f"found {target_orig_idx}")
                return images[i], int(labels[i].item()), int(orig_idxs[i].item())
        print(f"end {images.size(0)}")
        
    raise AssertionError(f"Indice originale {target_orig_idx} non trovato in cnn_loader")


def test_val_single_image_alignment_lr_and_cnn(cfg=CONFIG,logger=LOGGER):
    datasets_dict, loaders_dict, transform_cnn_dict = load_datasets(cfg=CONFIG,logger=LOGGER)

    val_lr_loader = loaders_dict["lr"]["val"]
    val_cnn_loader = loaders_dict["cnn"]["val"]
    val_cnn_dataset = transform_cnn_dict["val"]
    trainval_base = datasets_dict["trainval"]

    # Extract X_val, y_val e idx_val 
    X_val, y_val, idx_val = data_to_input_lr( val_lr_loader,
                                              channels=1,
                                              w=28,
                                              h=28,
                                             )

    
    logger.info(f"[LR] shapes: X={X_val.shape}, y={y_val.shape}, idx={len(idx_val)}")
    assert X_val.shape[0] == len(idx_val)
    
    assert y_val.shape[0] == len(idx_val)

    # select a single image of val set with idx original < 6000
    candidate_positions = np.where(idx_val < 6000)[0]
    
    logger.info( f"[FILTER] candidati con orig_idx < 6000: count={len(candidate_positions)}, "
                f"first_5_pos={candidate_positions[:5].tolist()}"
                )
    
    if len(candidate_positions) == 0:
        pytest.skip("Nessun campione di validation con indice originale < 6000 per questo split")

    pos_in_val = int(candidate_positions[0])
    
    logger.info(f"pos_in_val {pos_in_val}")
    target_orig_idx = int(idx_val[pos_in_val])
    
    logger.info( f"[TARGET] selezionato pos_in_val={pos_in_val} ->"
                 f" target_orig_idx={target_orig_idx}"
               )
    
    assert target_orig_idx < 6000

    x_single_flat = X_val[pos_in_val]
    y_single_lr = int(y_val[pos_in_val])
    x_single_lr_img = torch.from_numpy(x_single_flat).reshape(1, 28, 28)

    # Verify that idx_dataset_position maps correctly original_idx -> position in val_cnn
    idx_to_pos_cnn = val_cnn_dataset.idx_dataset_position()
    
    # logger.info(f"target_orig_idx {target_orig_idx} into idx_to_pos_cnn ")
    logger.info( f"[MAP] verifico presenza di orig_idx={target_orig_idx} in"
                f" idx_to_pos_cnn (size={len(idx_to_pos_cnn)})"
               )
    
    assert target_orig_idx in idx_to_pos_cnn

    cnn_subset_pos = idx_to_pos_cnn[target_orig_idx]
    _, subset_label, subset_orig_idx = val_cnn_dataset[cnn_subset_pos]
    assert subset_orig_idx == target_orig_idx
    assert int(subset_label) == y_single_lr

    # Recovery the same image trough dataloader cnn and test che aligment
    img_cnn, label_cnn, orig_idx_cnn = _find_cnn_sample_by_original_idx(val_cnn_loader, target_orig_idx)

    logger.info( f"[RECOVERY IMG IDX] verifico uguaglianza orig_idx_cnn={orig_idx_cnn} in"
                 f" orig_idx_cnn (size={orig_idx_cnn})"
               )
               
    assert orig_idx_cnn == target_orig_idx
    
    logger.info( f"[RECOVERY IMG LABEL] verifico uguaglianza label_cnn={label_cnn} in"
                 f" orig_idx_cnn (size={y_single_lr})"
               )
               
    assert label_cnn == y_single_lr
    
    logger.info( f"[RECOVERY IMG SHAPE] verifico uguaglianza img_cnn shape={img_cnn.shape} ")
               
    assert tuple(img_cnn.shape) == (3, 128, 128)
    assert torch.isfinite(img_cnn).all()

    # Controllo incrociato sul dataset base MNIST: il tensore LR ricostruito
    # deve combaciare con la trasformazione LR applicata all'immagine originale
    
    # Cross Check on dataset mnist base :
    # the rebuild tensor have to has aligment with LR trasform apply to original image
    raw_pil_img, raw_label = trainval_base[target_orig_idx]
    
    logger.info( f"[CROSS CHECK LR CNN] verifico uguaglianza raw_label of dataset={raw_label} "
                 f"  (y_single_lr={y_single_lr})"
               )
    assert int(raw_label) == y_single_lr

    expected_lr_tensor = transforms.Compose([ transforms.Grayscale(num_output_channels=1),
                                              transforms.ToTensor(),
                                          ])(raw_pil_img)

    torch.testing.assert_close(x_single_lr_img, expected_lr_tensor, atol=1e-6, rtol=1e-6)

    # test also that the original image resized to 128x128 gray scale
    # has the same spatial shape and value is aligment compare to cnn channel
    resized_gray = transforms.ToTensor()(raw_pil_img.resize((128, 128), Image.BILINEAR))
    assert resized_gray.shape == (1, 128, 128)
    
    logger.info( f"[CROSS CHECK LR CNN] verifico uguaglianza img_cnn 0 1 ")
        
    # mean e std hanno 3 valori distinti per ImageNet
    # dopo la Normalize i 3 canali non sono più uguali tra loro (img_cnn[0] != img_cnn[1]), 
    # ma ciascun canale c corrisponde alla versione normalizzata di resized_gray[0] con i relativi mean[c] e std[c]
    # per cui le seguenti assert vanno in errore        
    # assert not torch.equal(img_cnn[0], img_cnn[1]) or torch.equal(img_cnn[0], img_cnn[1])  # canali ripetuti da 1 canale
    # torch.testing.assert_close(img_cnn[0], img_cnn[1])
    # torch.testing.assert_close(img_cnn[1], img_cnn[2])
    resized_gray = transforms.ToTensor()(raw_pil_img.resize((128, 128), Image.BILINEAR))
    
    assert resized_gray.shape == (1,128,128,), f"Shape resized_gray inattesa: {resized_gray.shape}"
    assert img_cnn.shape == (3,128,128,), f"Shape img_cnn inattesa: {img_cnn.shape}"
    assert torch.isfinite(img_cnn).all(), "img_cnn contiene NaN o Inf"

    # torch.testing.assert_close(actual, expected, ...) verifica che due tensori (o oggetti simili a tensori, come array/scalari) 
    # siano numericamente abbastanza vicini entro certe tolleranze, 
    # sollevando un AssertionError con un report dettagliato delle differenze se non lo sono.
    # A differenza di torch.equal (che richiede uguaglianza esatta bit a bit, spesso troppo rigida 
    # per numeri in virgola mobile), assert_close tiene conto delle piccole imprecisioni numeriche tipiche del calcolo 
    # in floating point (float32, float16, bfloat16) e delle operazioni GPU/CPU.
    for c in range(3):
        expected_channel = (resized_gray[0] - IMAGENET_MEAN_TRANSFORM[c]) / IMAGENET_STD_TRANSFORM[c]
        torch.testing.assert_close(img_cnn[c], expected_channel, atol=1e-5, rtol=1e-5)
      



