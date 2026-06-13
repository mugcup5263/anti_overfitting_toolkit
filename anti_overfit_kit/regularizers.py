import torch
import torch.nn as nn

class Regularizer(nn.Module):
    """
    A regularizer that applies L1 or L2 regularization to a model.
    """
    def __init__(self, model, lambda_reg=0.01, p=2):
        """
        :param model: The model to regularize.
        :param lambda_reg: The regularization strength.
        :param p: The norm to use (1 for L1, 2 for L2).
        """
        super().__init__()
        self.model = model
        self.lambda_reg = lambda_reg
        self.p = p

    def forward(self, loss):
        """
        Adds the regularization term to the loss.
        """
        reg = torch.tensor(0., device=loss.device)
        for param in self.model.parameters():
            if param.requires_grad:
                reg = reg + torch.norm(param, self.p)
        loss = loss + self.lambda_reg * reg
        return loss

class L1_Regularizer(Regularizer):
    """
    Applies L1 regularization to a model.
    """
    def __init__(self, model, lambda_l1=0.01):
        super().__init__(model, lambda_reg=lambda_l1, p=1)


class L2_Regularizer(Regularizer):
    """
    Applies L2 regularization to a model.
    """
    def __init__(self, model, lambda_l2=0.01):
        super().__init__(model, lambda_reg=lambda_l2, p=2)
