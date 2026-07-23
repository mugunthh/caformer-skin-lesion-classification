import torch
import cv2
import numpy as np


def generate_gradcam(
        model,
        image_tensor,
        class_idx=None
):
    
    device = next(
        model.parameters()

    ).device

    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(device)

    model.eval()

    output = model(image_tensor)

    if class_idx is None:

        class_idx = output.argmax(
            dim=1
        ).item()

    model.zero_grad()

    output[0, class_idx].backward()

    gradients = model.gradients

    feature_maps = model.feature_maps

    weights = gradients.mean(
        dim=(2,3),
        keepdim=True
    )

    cam = (
        weights * feature_maps
    ).sum(dim=1)

    cam = cam.squeeze()

    cam = torch.relu(cam)

    cam -= cam.min()

    cam /= (
        cam.max() + 1e-8
    )

    cam = cam.detach().cpu().numpy()

    return cam