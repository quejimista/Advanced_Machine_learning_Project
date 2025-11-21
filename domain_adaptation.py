import torch
import torch.nn as nn

#implementation of the coral loss. In the project to compute the total loss of the model 
#is the segmentation loss + the coral loss * lambda parameter.

#it is meant to be used after global pooling i believe, so for example when shape is (8, 128)
#because calculating the covariance with matrix shape (batch, channels, width, height) is VERY expensive
class CoralLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self,f_source: torch.Tensor, f_target: torch.Tensor):
        d = f_source.shape[1] #feature dimension
        
        f_source_centered = f_source-(f_source.mean(dim=0, keepdim=True)) #centering (substracting the mean)
        f_target_centered = f_target-(f_target.mean(dim=0, keepdim=True))

        #compute covariance matrices (1/n-1 * ())
        cov_s = (1/(f_source.shape[0]-1))*((f_source_centered.T)@(f_source_centered)) 
        cov_t = (1/(f_target.shape[0]-1))*((f_target_centered.T)@(f_target_centered))
        #cov difference
        diff = cov_s-cov_t

        #frobenius norm, and regularization term (1/4d^2)
        loss = torch.norm(diff, p = "fro")**2 / (4 * d * d)

        
        return loss 




f_s = torch.randn(8, 128) #example source batch
f_t = torch.randn(8, 128) #example target batch


loss_fn = CoralLoss()
loss_value = loss_fn(f_s, f_t)
print("CORAL loss:", loss_value.item())