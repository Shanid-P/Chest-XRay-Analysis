"""
Grad-CAM (Selvaraju et al., ICCV 2017) for ChestXrayDenseNet.
(File is named gradcam_utils.py on purpose: a module called 'gradcam' can clash with pip packages.)

    alpha_k = (1/Z) * sum_ij  d y^c / d A^k_ij          (channel importance)
    L^c     = ReLU( sum_k alpha_k * A^k )                (class activation map)

A^k are the feature maps of the last DenseNet block (7x7x1024).
DenseNet's forward pass is re-implemented step by step here so the feature maps
can be differentiated (torchvision applies an in-place ReLU that breaks hooks).
"""
import torch
import torch.nn.functional as F


def compute_gradcam(model, x, target=None):
    """
    model  : ChestXrayDenseNet (eval mode)
    x      : tensor (1, 1, H, W) in [0, 1], on the model's device
    target : class index to explain (default: the predicted class)

    returns (cam (H, W) numpy array in [0,1], predicted class, probabilities (3,))
    """
    model.eval()
    x3 = x.repeat(1, 3, 1, 1)
    x3 = (x3 - model.mean) / model.std

    feats = model.backbone.features(x3)                 # (1, 1024, 7, 7)
    feats.retain_grad()
    out = F.relu(feats)
    pooled = F.adaptive_avg_pool2d(out, (1, 1)).flatten(1)
    logits = model.backbone.classifier(pooled)
    probs = logits.softmax(1)

    cls = int(logits.argmax(1)) if target is None else int(target)
    model.zero_grad()
    logits[0, cls].backward()

    weights = feats.grad.mean(dim=(2, 3), keepdim=True)             # alpha_k
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))        # (1, 1, 7, 7)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), int(probs.argmax(1)), probs.detach().cpu()[0].numpy()
