from PIL import Image
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch


dataset_path = Path("./dataset/atrain")

classes = "covid"

inpath = dataset_path / classes
    
files = list(inpath.glob("*"))

image_path = files[0]

image = Image.open(image_path)

resized_image = image.resize((224, 224))

# print(resized_image)
# print(resized_image.size)
# print(resized_image.mode)

un_normalized_arr = np.array(resized_image)
image_array = un_normalized_arr/255

# print(image_array.shape)
# print(image_array.min())
# print(image_array.max())
# print(image_array.dtype)


tensor = torch.from_numpy(image_array)
tensor = tensor.float()
tensor = tensor.unsqueeze(0)

print("Shape:", tensor.shape)
print("Data type:", tensor.dtype)
print("Minimum:", tensor.min())
print("Maximum:", tensor.max())

plt.imshow(image_array, cmap="gray")
plt.show()