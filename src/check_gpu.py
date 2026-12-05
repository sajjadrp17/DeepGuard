import torch

if torch.cuda.is_available():

    print("GPU is available!")

    print("GPU Name:", torch.cuda.get_device_name(0))

    print("CUDA Version:", torch.version.cuda)

else:

    print("GPU is not available. Using CPU.")