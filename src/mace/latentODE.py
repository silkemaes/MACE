'''
This script builds the latent ordinary differential equation (ODE).

Two different options exist:
    - G: ODE without neural network, but with adjustable/trainable elements (C, A, B)
    - Gnn: ODE with neural networks that constructs the tensors A and B from the output layer, starting from the physical input of the chemistry model.

Version 2.1

TODO: Fix neural ABC
TODO: Fix neural initscales
'''


import torch.nn     as nn
import torch    
import numpy        as np

type C_A_B = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class C(nn.Module):
    """
    Neural network that constructs a matrix C from the output layer, 
    starting from the physical input of the chemistry model.
    """
    def __init__(self, input_dim:int, z_dim:int, scale:float):
        super(C, self).__init__()

        self.z_dim = z_dim

        hidden_dim1 = z_dim
        out_dim = z_dim

        self.layer_in = nn.Linear(input_dim, hidden_dim1)
        self.layer_out = nn.Linear(hidden_dim1, out_dim)
        
        self.LeakyReLU = nn.LeakyReLU(0.2)
        
    def forward(self, p:torch.Tensor) -> torch.Tensor:
        h = self.LeakyReLU(self.layer_in(p))
        h = self.LeakyReLU(self.layer_out(h))
        return h.reshape(self.z_dim) ## lijn


class A(nn.Module):
    """
    Neural network that constructs a matrix A from the output layer, 
    starting from the physical input of the chemistry model.
    """
    def __init__(self, input_dim:int, z_dim:int, scale:float):
        super(A, self).__init__()

        self.z_dim = z_dim

        hidden_dim1 = z_dim
        out_dim = z_dim**2
        hidden_dim2 = out_dim//2

        self.layer_in = nn.Linear(input_dim, hidden_dim1)
        self.layer_hidden = nn.Linear(hidden_dim1,hidden_dim2)
        self.layer_out = nn.Linear(hidden_dim2, out_dim)
        
        self.LeakyReLU = nn.LeakyReLU(0.2)
        
    def forward(self, p:torch.Tensor) -> torch.Tensor:
        h = self.LeakyReLU(self.layer_in(p))
        h = self.LeakyReLU(self.layer_hidden(h))
        h = self.LeakyReLU(self.layer_out(h))
        return h.reshape(self.z_dim,self.z_dim) ## vierkant
    

class B(nn.Module):
    """
    Neural network that constructs a tensor B from the output layer, 
    starting from the physical input of the chemistry model.
    """
    def __init__(self, input_dim:int, z_dim:int, scale:float):
        super(B, self).__init__()

        self.z_dim = z_dim

        hidden_dim1 = z_dim
        out_dim = z_dim**3
        hidden_dim2 = int(np.sqrt(out_dim))
        hidden_dim3 = out_dim//2

        self.layer_in = nn.Linear( input_dim, hidden_dim1)
        self.layer_hidden1 = nn.Linear(hidden_dim1,hidden_dim2)
        self.layer_hidden2 = nn.Linear(hidden_dim2,hidden_dim3)
        self.layer_out = nn.Linear(hidden_dim3, out_dim)
        
        self.LeakyReLU = nn.LeakyReLU(0.2)
        
    def forward(self, p:torch.Tensor) -> torch.Tensor:
        h = self.LeakyReLU(self.layer_in(p))
        h = self.LeakyReLU(self.layer_hidden1(h))
        h = self.LeakyReLU(self.layer_hidden2(h))
        h = self.LeakyReLU(self.layer_out(h))
        return h.reshape(self.z_dim,self.z_dim,self.z_dim)      ## kubus
    

class Gnn(nn.Module):
    '''
    g(z,p) is a function. 
    '''
    def __init__(self, z_dim:int, p_dim:int, scale:float, hidden:int=32):
        super(Gnn, self).__init__()
        self.z_dim = z_dim

        self.process = nn.Sequential(nn.Linear(p_dim,  hidden), nn.LeakyReLU(0.2),
                                   nn.Linear(hidden, hidden), nn.LeakyReLU(0.2))
        
        self.scale  = nn.Linear(hidden, z_dim + z_dim**2 + z_dim**3)
        with torch.no_grad():                  # Best equivalent to G(scale)
            self.scale.weight.mul_(scale)    
            self.scale.bias.normal_(0, scale)
        
    def coefficients(self, p:torch.Tensor) -> C_A_B:
        z = self.z_dim

        CAB = self.scale(self.process(p))
        C, A, B = CAB.split([z, z**2, z**3], dim=-1)
        return C, A.reshape(-1, z, z), B.reshape(-1, z, z, z)

    def forward(self,t, z, CAB:C_A_B) -> torch.Tensor:
        C,A,B = CAB
        return C + torch.einsum("bij, bj -> bi", A, z) + torch.einsum("bijk, bj, bk -> bi", B, z, z)  ## b is de index vd batchsize


class G(nn.Module):
    '''
    The G class gives the evolution in latent space.
        
        g(z:t)_i = C_i  + A_ij * z_j(t) + B_ijk * z_j(t) * z_k(t)
        with einstein summation.
        
            Here 
                - z(t) are the encoded species + physical parameters
                - C is a vector with adjustable/trainable elements (1D), constant term
                - A is a matrix with adjustable/trainable elements (2D)
                - B is a tensor with adjustable/trainable elements (3D)
    '''
    def __init__(self, z_dim:int, scale:float):
        '''
        Initialising the tensors C, A and B.
        '''
        super(G, self).__init__()
        self.C = nn.Parameter(scale * torch.randn(z_dim).requires_grad_(True))
        self.A = nn.Parameter(scale * torch.randn(z_dim, z_dim).requires_grad_(True))
        self.B = nn.Parameter(scale * torch.randn(z_dim, z_dim, z_dim).requires_grad_(True))

    def forward(self,t, z):     ## t has also be given to the forward function, in order that the ODE solver can read it properly
        '''
        Forward function of the G class, einstein summations over indices.
        '''
        return self.C + torch.einsum("ij, bj -> bi", self.A, z) + torch.einsum("ijk, bj, bk -> bi", self.B, z, z)  ## b is the index of the batchsize
        



