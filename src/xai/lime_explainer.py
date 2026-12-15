"""
    Lime Explainer
"""
import os
os.environ["TQDM_DISABLE"] = "1"
import tqdm as _tqdm_pkg
import tqdm.auto as _tqdm_auto

import time
import inspect
import numpy as np
import torch
import torch.nn.functional as F
from lime import lime_image
from skimage.segmentation import quickshift # pylint: disable=no-name-in-module
from skimage.segmentation import relabel_sequential # pylint: disable=no-name-in-module
from skimage.transform import resize # pylint: disable=no-name-in-module

from utility import denormalize_imagenet, normalize_imagenet , normalize_imagenet_np
from xai.explainer import Explainer

def _silent_tqdm(iterable=None, *args, **kwargs):
    kwargs["disable"] = True
    return _tqdm_pkg.tqdm(iterable, *args, **kwargs)

_tqdm_pkg.tqdm = _silent_tqdm
_tqdm_auto.tqdm = _silent_tqdm

def grid_segments(size: int, cells: int) -> np.ndarray:
    """
        Segment labels of a cells x cells grid over a size x size image.
        This function divides the image into a regular grid of cells × cells 
        squares and assigns a numerical ID (0 .. cells**2-1) to each square.
        size : image matrix size
        cell : block grid cell size

        LIME creates perturbed versions of an image by deactivating certain regions and observing how the model's prediction changes.

        defines which pixels belong to the same region. 
        So, each region is simply a square within a grid, 
        rather than a region identified by a segmentation algorithm.
    """
    if size % cells:
        raise ValueError(f"size {size} is not a multiple of {cells} cells")

    step = size // cells
    rows = np.arange(size) // step
    # The function return an size × size matrix 
    # in which each cells × cells block has a label:
    return (rows[:, None] * cells + rows[None, :]).astype(np.int64)


class LimeExplainer(Explainer):
    """
        Lime Explainer
    """
    name = "lime"
    # NB:
    # indicates that the map can contain positive and negative values, 
    # but does not define what the sign represents
    signed = True
    output_space = "probability"
    debug_time = False

    def attribute(self, input_img, input_label):
        """
             run lime explanations.
             It measures time to verify performance with different NUM_SAMPLES = 100,500,1000
             
             both function for different lime method (quickshift or grid)
             run classifier_fn to invoke DenseNet for each batch of perturbed images. 
             Increasing the number of samples from 100 , 500 , 1000 multiplies 
             the inference workload for each explanation by approximately ten. 
             It is therefore advisable to also measure the average time per image, 
             in order to strike a reasonable balance between quality and computational cost.
        """
        start_time = time.perf_counter() if self.debug_time else None

        if self.debug_time and input_img.is_cuda:
            torch.cuda.synchronize(input_img.device)

        if self.cfg.LIME_METHOD == "quickshift":
            result = self.attribute_quickshift(input_img, input_label)
        elif self.cfg.LIME_METHOD == "grid":
            result = self.attribute_grid(input_img, input_label)
        else:
            raise ValueError(f"Unknown LIME method: {self.cfg.LIME_METHOD}")

        if self.debug_time and input_img.is_cuda:
            torch.cuda.synchronize(input_img.device)

        if self.debug_time and start_time is not None:
            elapsed_time = time.perf_counter() - start_time
            print(f"LIME | method={self.cfg.LIME_METHOD} | time={elapsed_time:.4f} seconds")

        return result
    
    def attribute_old(self, input_img, input_label):
        """
             run lime explanations.
             It measures time to verify performance with different NUM_SAMPLES = 100,500,1000
             
             both function for different lime method (quickshift or grid)
             run classifier_fn to invoke DenseNet for each batch of perturbed images. 
             Increasing the number of samples from 100 , 500 , 1000 multiplies 
             the inference workload for each explanation by approximately ten. 
             It is therefore advisable to also measure the average time per image, 
             in order to strike a reasonable balance between quality and computational cost.
             
              LIME seconds grid 1.4488362020000523
              LIME seconds grid 1.3308130240000082
              LIME seconds grid 1.320721608000099
              LIME seconds grid 1.5959160889999566
              LIME seconds grid 1.3260020359999771
              LIME seconds grid 1.580944086000045
              LIME seconds grid 1.3178725020000002
              LIME seconds grid 1.359396361999984
              LIME seconds grid 1.451725404000058
              LIME seconds grid 1.337222980999968
              LIME seconds grid 1.7554948020000438
              LIME seconds grid 1.3417928060000577
              LIME seconds grid 1.3831216280000262
              LIME seconds grid 1.340353438999955
              LIME seconds grid 1.3603000349999093
              LIME seconds grid 1.7834155719999671
              LIME seconds grid 1.3736744240000007
              LIME seconds grid 1.3284989169999335
              LIME seconds grid 1.3388849689999915
              LIME seconds grid 1.3645886790000077
              LIME seconds grid 1.7881218479999461
        """

        # Sincronicty GPU before measure time
        if input_img.is_cuda:
             torch.cuda.synchronize(input_img.device)

        if self.debug_time:
            start_time = time.perf_counter()
    
        if self.cfg.LIME_METHOD == "quickshift":
            # return self.attribute_quickshift(input_img, input_label)
            result = self.attribute_quickshift(input_img, input_label)

        elif self.cfg.LIME_METHOD == "grid":
            # return self.attribute_grid(input_img, input_label)
            result = self.attribute_grid(input_img, input_label)
        else:
            raise ValueError(f"Unknown LIME method: {self.cfg.LIME_METHOD}")
            
        # Sincronizzazione GPU dopo la misurazione
        if input_img.is_cuda:
            torch.cuda.synchronize(input_img.device)

        if self.debug_time:
            elapsed_time = time.perf_counter() - start_time
            print("LIME | method=%s | time=%.4f seconds",self.cfg.LIME_METHOD,elapsed_time)
        
        return result

    def attribute_quickshift_old(self, input_img, input_label):
        """
            LIME processing workflow
            DenseNet input (1, 3, 128, 128) ImageNet-normalized

            Denormalization PyTorch tensor → NumPy image (HWC format, [0, 1] range)

            LIME Generation of perturbed images

            classifier_fn
            NumPy (NHWC format) → Tensor (NCHW format) → ImageNet normalization

            DenseNet121 Class probabilities with Softmax
        """

        cfg, model, device = self.cfg, self.model, input_img.device
        size = input_img.shape[-1] # width = 128
        
        # Extract NumPy Image in the format (H, W, 3)
        img = denormalize_imagenet(input_img)[0].permute(1, 2, 0).clamp(0, 1).detach().cpu().numpy().astype(np.float64)
        
        print("Input shape: %s", input_img.shape)
        print("Denorm shape: %s", img.shape)
        print("Denorm range: %.4f - %.4f",img.min().item(),img.max().item())

        segments = grid_segments(size, cfg.LIME_GRID_CELLS)
        
        def classifier_fn(batch):
            norm_images = normalize_imagenet_np(batch)
            # Permute into (B, C, H, W) and send to device
            tensor_in = torch.tensor(norm_images, dtype=torch.float32).permute(0, 3, 1, 2).to(device)

            with torch.no_grad():
                logits = model(tensor_in)
                probs = F.softmax(logits, dim=1)

            return probs.cpu().numpy()

        explainer = lime_image.LimeImageExplainer(random_state=cfg.SEED)

        # default segemnt based on Quickshift to generate superpixel.
        # generate num_samples sample perturbet .
        # labels=(input_label,): explain selected class.
        # hide_color=0: superpixel disable will be sostitute with 0=black 
        # (zero in the visible image).   
        # top_labels=None: not work with top classes. We work with single class, 
        explanation = explainer.explain_instance(image=img,
        
                                                classifier_fn=classifier_fn,
                                                labels=(int(input_label),),
                                                top_labels=None,
                                                hide_color=0,
                                                num_samples=cfg.LIME_NUM_SAMPLES,
                                                random_seed=cfg.SEED,
                                            )

        segments = explanation.segments
        weights = dict(explanation.local_exp[int(input_label)])

        out = np.zeros(segments.shape, dtype=np.float32)

        for segment_id, weight in weights.items():
            out[segments == segment_id] = weight

        return out

  
    def inspect_lime_segments( self , segments, image_28):
        """
        check for quickshift
        segments: segment matrix 128x128
        image_28: original image MNIST 28x28
        
        We want know if the segments has the same figure of the digit
        or if they produce regions thta merge too much digit or too much background.
        The issue is when they became mayority and they are not interpretable by vision.
        """
        

        foreground = image_28 > 0.1

        foreground_128 = resize( foreground.astype(float),
                            segments.shape,
                            order=0,
                            preserve_range=True,
                            anti_aliasing=False
                        ) > 0.5

        segment_ids = np.unique(segments)

        informative = 0
        background_only = 0
        mixed = 0

        for segment_id in segment_ids:
            region = segments == segment_id

            digit_fraction = foreground_128[region].mean()

            if digit_fraction == 0:
                background_only += 1
            elif digit_fraction == 1:
                informative += 1
            else:
                mixed += 1

        return { "n_segments": len(segment_ids),
              "digit_only": informative,
              "background_only": background_only,
              "mixed": mixed
              }
      
    def attribute_quickshift(self, input_img, input_label):
        """ 
        Adaptive algoritm 
        """
        cfg, model, device = self.cfg, self.model, input_img.device

        # Denormalize: (1, 3, 128, 128) -> (128, 128, 3)
        img = ( denormalize_imagenet(input_img)[0]
                    .permute(1, 2, 0)
                    .clamp(0, 1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

        # Quickshift explicit: segmentation adaptive
        # kernel_size e max_dist ha an impact on segment size
        # while ratio balance color and spacial similarity  
        # The image has 3 channels but are three copy of the same image with different grey scale
        # so convert2lab=False avoid 
        # a trasformation that not add cromatic information.
        qs_kwargs = dict( kernel_size=4,
                      max_dist=200,
                      ratio=0.2,
                      sigma=0,
                      convert2lab=False,
                      channel_axis=-1
                  )

        # different version for scikit-image:
        # recently version: rng; 
        # old version : random_seed
        if "rng" in inspect.signature(quickshift).parameters:
            qs_kwargs["rng"] = cfg.SEED
        else:
            qs_kwargs["random_seed"] = cfg.SEED

        segments = quickshift(img, **qs_kwargs)

        # make labels continuos : 0, 1, 2, ...
        segments, _, _ = relabel_sequential(segments)

        def classifier_fn(batch):
            # Input LIME: NHWC, RGB, values [0,1]
            norm_images = normalize_imagenet_np(batch)

            tensor_in = ( torch.from_numpy(norm_images)
                      .float()
                      .permute(0, 3, 1, 2)
                      .to(device)
                  )

            outputs = []
            with torch.no_grad():
                for i in range(0, len(tensor_in), 64):
                    logits = model(tensor_in[i:i + 64])
                    outputs.append(F.softmax(logits, dim=1).cpu())

            return torch.cat(outputs).numpy()

        explainer = lime_image.LimeImageExplainer(random_state=cfg.SEED)

        explanation = explainer.explain_instance( image=img,
                                              classifier_fn=classifier_fn,
                                              labels=(int(input_label),),
                                              top_labels=None,
                                              hide_color=0,
                                              num_samples=cfg.LIME_NUM_SAMPLES,
                                              batch_size=64,
                                              segmentation_fn=lambda im: segments,
                                              random_seed=cfg.SEED
                                          )

        # rebuild map pixel-level from weights to superpixels
        segments = explanation.segments
        weights = dict(explanation.local_exp[int(input_label)])

        out = np.zeros(segments.shape, dtype=np.float32)

        for segment_id, weight in weights.items():
            out[segments == segment_id] = weight

        return out
    
    def attribute_grid(self, input_img, input_label):
        """
            get Captum Lime map
        """
        from tqdm.auto import tqdm
        cfg, model, device = self.cfg, self.model, input_img.device
        size = input_img.shape[-1] # width = 128

        # Extract NumPy Image in the format (H, W, 3)
        img = denormalize_imagenet(input_img)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy().astype(np.float64)
        # It don't work on every pixel but on cell of grid
        segments = grid_segments(size, cfg.LIME_GRID_CELLS)

        def classifier_fn(batch): 
            """
                Predict Function for LIME:
                Receive perturbate images from LIME (in [0, 1]), 
                and apply ImageNet norm before pass the image to DenseNet
            """                  
            # LIME works on images in the ORIGINAL [0, 1] domain
            t = normalize_imagenet(torch.from_numpy(batch).float().permute(0, 3, 1, 2)).to(device)
            out = []
            with torch.no_grad():
                for i in range(0, len(t), 64):
                    out.append(F.softmax(model(t[i:i + 64]), dim=1).cpu())
            return torch.cat(out).numpy()

        explainer = lime_image.LimeImageExplainer(random_state=cfg.SEED)
        kwargs = dict(labels=(input_label,), 
                      top_labels=None, 
                      hide_color=0, 
                      num_samples=cfg.LIME_NUM_SAMPLES,
                      batch_size=64, 
                      segmentation_fn=lambda im: segments, random_seed=cfg.SEED)
        
        if "progress_bar" in inspect.signature(explainer.explain_instance).parameters:
            kwargs["progress_bar"] = False    
        # Generate cloud predict with perturbate img       
        explanation = explainer.explain_instance(img, classifier_fn, **kwargs)
        out = np.zeros((size, size))
        # LIME build a linear model and associate
        # to every segment a weight/coefficient:
        for segment, weight in dict(explanation.local_exp[input_label]).items():
            out[segments == segment] = weight
        return out
