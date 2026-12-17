import torch

tensor = torch.arange(12).reshape(2, 2, 3)

permuted = tensor.permute(2, 0, 1)
contiguous = permuted.contiguous()

for t in (tensor, permuted, contiguous):
    print("Shape:", t.shape)
    print("Stride:", t.stride())
    print("Address:", t.data_ptr())
    print("Contiguous:", t.is_contiguous())
    print("----------------")