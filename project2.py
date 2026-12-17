import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class BC(object):
    def __init__(self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Neumann(BC):
    def __init__(self, value):
        BC.__init__(self, value)

class Robin(BC):
    def __init__(self, value):
        BC.__init__(self, value)


#Skapar numerisk approximation av andraderivatan
#BCleft:randvillkor vid x=0, BCright:randvillkor vid x=L
def FDMd2dx2 (L, BCleft, BCright, N = 1000):
    #Dirichlet + Dirichlet
    if isinstance(BCleft, Dirichlet) and isinstance(BCright, Dirichlet):
        #Skapar själva approximationen enl. definition för approx. av andraderivatan
        dx = L / (N+1)
        grid = np.linspace(dx, L-dx, N)
        main = -2*np.ones(N)
        sub = np.ones(N-1)
        sup = np.ones(N-1)
        #Skapa matrisen A, diagonalen nedanför mittendiagonalen är y_i-1 och ovanför är y_i+1 enligt formeln:
        #y''(x_i) = (y_i-1 - 2y_i + y_i+1) / deltax^2
        A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)

    #Korrigerar för randvillkoren
        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = BCright.value / dx**2

    # Dirichlet + Neumann
    elif isinstance(BCleft, Dirichlet) and isinstance(BCright, Neumann):
        dx = L/N
        grid = np.linspace(dx, L, N)

        main = -2*np.ones(N)
        sub = np.ones(N-1)
        sup = np.ones(N-1)
        #Ändrar sista elementet i undre diagonalen från 1 till 2 ty Neumann
        sub[-1] = 2

        A = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)
        #Ta hänsyn till Dirichlet och Neumann villkoren
        BCcorr = np.zeros(N)
        BCcorr[0] = BCleft.value / dx**2
        BCcorr[-1] = 2*BCright.value / dx

    else:
        raise NotImplementedError("Boundary condition not supported")
    #Matrisen som approximerar andraderivatan
    A = A / dx**2
    return dx, grid, A, BCcorr

def FDMddx(L, BCleft, BCright, N=100):
    dx = L/(N+1)
    grid = np.linspace(dx, L-dx, N)
    #Diagonalerna i matrisen
    sub = -np.ones(N-1)/(2*dx)
    main=np.zeros(N)
    sup=np.ones(N-1)/(2*dx)
    #Skapa matrisen
    S = np.diag(sub, -1) + np.diag(main, 0) + np.diag(sup, 1)
    #Korrigera för boundary conditions
    BCcorr = np.zeros(N)
    BCcorr[0] = -BCleft.value/(2*dx)
    BCcorr[-1] = BCright.value/(2*dx)
    return dx, grid, S, BCcorr

def y_exact(x):
    #y=sin(x)+sin(2x)
    return np.sin(x) + np.sin(2*x)
#Derivera två gånger för att få högerledet i diffekv. y''(x)=f(x)
def f(x):
    return -np.sin(x) - 4*np.sin(2*x)

def FDMSturmLiouville(L, q, N=1000, BCleft=Dirichlet(0), BCright=Dirichlet(0)):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)
    Q = np.diag(q(grid))
    T=A-Q
    return dx, grid, T

def q_zero(x):
    return np.zeros_like(x)