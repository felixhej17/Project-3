import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from project0 import IVP, LTE, ExplicitEuler, TrapezoidalRule, Solver
from project2 import FDMd2dx2, Dirichlet, FDMddx
from matplotlib.widgets import Slider

#För plot med tids-slider
def plot_single_timestep_and_show(tt, xx, U):
        _, ax = plt.subplots()
        plt.subplots_adjust(bottom=0.25)
        plt.xlim(0, xx[-1])
        plt.ylim(1.2 * U.min(), 1.2 * U.max())
        plt.xlabel("x")
        plt.ylabel("u")


        (plot,) = plt.plot(xx, U[:,0], lw=3, color="green")
        plt.title("T=0")
        # Set the frequency and amplitude axis
        slider_axis = plt.axes(
            [0.15, 0.08, 0.65, 0.03],
        )

        # Set the slider for frequency and amplitude
        slider = Slider(slider_axis, "Time", 0, len(tt)-1, valstep=1)

        def update(val):
            index = slider.val
            ax.set_title(f"T={tt[index]:.3f}")

            plot.set_ydata(U[:,index])

        slider.on_changed(update)
        plt.show()


#2.5 (se längre ner)
class CrankNicolson(TrapezoidalRule):
    pass

#2.1
def f21():
    #Explicit Euler => kan skriva U'=T_deltax*U som 
    #U^n+1 = U^n + deltat*T_deltax*U^n
    #Väljer begynnelsevillkoret g(x)=sin(pi*x) + 0.5sin(2pi*x)
    #Ty den uppfyller randvillkoren
    #Parametrar
    L = 1
    T = 0.1
    N = 100 #Inre rumspositioner
    M = 2500 #Antal tidssteg
    #Diskretiserar rummet: dx är avstånd mellan rumspositionerna, grid innehåller de inre rumspositionerna, A är matrisen som approximerar andraderivatan och BCcorr korrigerar för randvillkoren
    dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    #Begynnelsevillkoret
    def g(x):
        return np.sin(np.pi*x)+0.5*np.sin(2*np.pi*x)
    y0 = g(grid)
    #Skapa IVP
    ivp = LTE(t0=0, T=T, y0=y0, A=A)
    #Lös med explicit euler
    solver = ExplicitEuler(ivp, M)
    tt, us = solver.integrate()
    #Beräkna tidssteget
    dt = solver.h
    print("dx = ", dx)
    print("dt = ", dt)
    print("Antal tidssteg = ", M)
    #Lägger till randpunkterna
    U = np.zeros((N+2, M+1))
    U[1:-1,:] = us
    #Skapar matriser
    xx = np.linspace(0, L, N+2)
    TT, XX = np.meshgrid(tt, xx)
    #Skapar plot
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    ax.set_xlabel("Tid t")
    ax.set_ylabel("Position x")
    ax.set_zlabel("u(t,x)")
    ax.set_title("Diffusionsekvationen - Explicit Euler")
    plt.show()
    #Kunna förklara varför blir ett ODE system från en PDe genom diskretisering, och varför vi då kan använda explicit euler
    #Förklara om grafen är rimlig


#2.2 Undersök hur stort tidssteg deltat vi kan använda när löser diffusionsekvationen med explicit euler
def f22():
    #CFL-villkoret innebär deltat <= (deltax^2)/2
    #Om deltat är tillräckligt litet får vi en stabil lösning
    #Om för stort => numerisk instabilitet
    #Använder begynnelsevillkoret g(x)=x(1-x)(1+0.5x) som uppfyller randvillkoren
    L=1
    T=.01
    N=100
    dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    def g(x):
        return x*(1-x)*(1+0.5*x)
    y0=g(grid)
    #Testar olika antal tidssteg
    M_values = [140, 160, 180, 190, 200, 204, 205, 210, 220, 250]
    max_values = []
    dt_values = []
    for M in M_values:
        ivp = LTE(t0=0, T=T, y0=y0, A=A)
        solver = ExplicitEuler(ivp, M)
        tt, us = solver.integrate()
        dt = solver.h
        #största absolutbeloppet under hela beräkningen
        max_u = np.max(np.abs(us))
        dt_values.append(dt)
        max_values.append(max_u)
        print("M =", M, "dt = ", dt, "Max |u| = ", max_u)
    #Sortera M i stigande ordning
    order = np.argsort(M_values)
    M_sorted = np.array(M_values)[order]
    max_sorted = np.array(max_values)[order]
    #CFL villkoret
    dt_CFL = dx**2 / 2
    print("dx =", dx)
    print("Teoretiskt kritiskt dt = ", dt_CFL)
    plt.figure()
    plt.semilogy(M_sorted, max_sorted, 'o-')
    plt.xlabel("Antal tidssteg M")
    plt.ylabel("Maximalt |u(t,x)|")
    plt.title("Stabilitet för Explicit Euler")
    plt.grid()
    plt.show()
    print("Teoretiskt kritiskt dt =", dt_CFL)
    print("Teoretiskt kritiskt M =", T/dt_CFL)
    #Kan se lösningen är väldigt instabil för M=140 och minskar sen till är stabil vid ca M=200 vilket stämmer överens med teorin och utskriften

#2.3 skapa två 3D grafer av diffusionsekvationen där en uppfyller CFL villkoret och en gör inte det så att man ser numerisk instabilitet
def f23():
    L = 1
    T = 0.01
    N = 100
    dx, grid, A , BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    def g(x):
        return x*(1-x)*(1+0.5*x)
    y0 = g(grid)
    #Två simuleringar
    M_stable = 210
    M_unstable = 196
    M_values = [M_stable, M_unstable]
    for M in M_values: 
        ivp = LTE(t0=0, T=T, y0=y0, A=A)
        solver =ExplicitEuler(ivp, M)
        tt, us = solver.integrate()
        dt = solver.h
        print("M= ", M)
        print("dt = ", dt)
        print("Max |u| = ", np.max(np.abs(us)))
        #Lägg till randpunkterna
        U = np.zeros((N+2, M+1))
        U[1:-1, :] = us
        #Skapa koordinatmatriser
        xx = np.linspace(0, L, N+2)
        TT, XX = np.meshgrid(tt, xx)
        fig = plt.figure(figsize=(9,6))
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
        ax.set_xlabel("Tid t")
        ax.set_ylabel("Position x")
        ax.set_zlabel("u(t,x)")
        if M == M_stable:
            ax.set_title("Stabil lösning Explicit Euler")
        else:
            ax.set_title("Instabil lösning Explicit Euler")
        plt.show()
    #Rimlig graf ty för stabil => lösningen jämnas ut med tiden ty Explicit Euler dämpar den numeriska lösningens fel
    #För instabil uppstår numeriska oscillationer och lösningen växer istället för att jämnas ut


#2.4 lägg till trapezoidal rule efter Explicit Euler i project0
def f24():
    #Testar funkar
    ivp = LTE(t0=0, T=1, y0=np.array([2]), A=np.array([[-1]]))
    solver = TrapezoidalRule(ivp, 100)
    tt, us = solver.integrate()
    plt.plot(tt, us[0,:])
    plt.grid()
    plt.show()
    #Funkar ty är som u(t)=2e^-t vilket var målet

#2.5 Modifiera koden från 2.1 så att använder trapezoidal istället för explicit euler
def f25():
    #Kallas crank-nicolson. se högst upp

    L=1
    T=0.1
    N=100
    dx, grid, A, BCcorr=FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    def g(x):
        return np.sin(np.pi*x) + 0.5*np.sin(2*np.pi*x)

    y0=g(grid)
    ivp = LTE(t0=0, T=T, y0=y0, A=A)
    #Lös med crank nicolson
    solver = CrankNicolson(ivp, M)
    tt, us = solver.integrate()
    dt = solver.h

    print("dx = ", dx)
    print("dt = ", dt)
    print("Antal tidssteg = ", M)

    U = np.zeros((N+2, M+1))
    U[1:-1, :] = us
    xx = np.linspace(0, L, N+2)
    TT, XX = np.meshgrid(tt, xx)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    ax.set_xlabel("Tid t")
    ax.set_ylabel("Position x")
    ax.set_zlabel("u(t,x)")
    ax.set_title("Diffussionsekvationen Crank-Nicolson")
    plt.show()
    #Blir typ samma graf ty löser samma diffussionsekvation med samma begynnelsevillkor och randvillkor
    #Skillnaden är att denna metod är implicit och A-stabil med ett icke-linjärt ekvationssystem


def f26():
    #2.6 undersök om Crank-Nicolson kan lösa diffusionsekvationen stabilt även om CFL villkoret överskrids
    #Undersök om ger stabil lösning då explicit euler blev instabil
    #Undersök om kan använda större tidssteg än explicit euler
    #Undersök om fortfarande stabil när byter begynnelsevillkor
    L = 1
    T = 0.01
    N=100
    dx, grid, A, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    def g(x):
        return x*(1-x)*(1+0.5*x) #Använder samma begynnelsevillkor som i 2.2
    y0=g(grid)
    #Testar olika tidssteg, M=50 är ca 4ggr så stort som när blev stabil så är verkligen vara instabilt enligt explicit euler
    M_values = [210, 180, 50]
    #Teoretisk CFL-gräns
    dt_CFL = dx**2 / 2
    print("dx = ", dx)
    print("Teoretisk CFL-gräns = ", dt_CFL)
    for M in M_values:
        ivp = LTE(t0=0, T=T, y0=y0, A=A)
        solver = CrankNicolson(ivp, M)
        tt, us = solver.integrate()
        dt = solver.h
        max_u = np.max(np.abs(us))
        print("M= ", M)
        print("dt = ", dt)
        print("Max |u| = ", max_u)

        U = np.zeros((N+2, M+1))
        U[1:-1, :] = us
        xx = np.linspace(0, L, N+2)
        TT, XX = np.meshgrid(tt, xx)
        fig = plt.figure(figsize=(9, 6))
        ax = fig.add_subplot(projection='3d')
        ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
        ax.set_xlabel("Tid t")
        ax.set_ylabel("Position x")
        ax.set_zlabel("u(t,x)")
        ax.set_title(f"Crank-Nicolson, M = {M}")
        plt.show()
        #Funkar ty stabila lösningar för alla M trots M <= 200 vilket inte går för explicit euler
        #Testar annat beygennelsevillkor
        #g(x)=sin(pi*x)+0.5sin(2pi*x)
    def g2(x):
        return np.sin(np.pi*x) + 0.5*np.sin(2*np.pi*x)
    y0=g2(grid)
    #Använder stort tidssteg
    M=50
    ivp = LTE(t0=0, T=T, y0=y0, A=A)
    solver = CrankNicolson(ivp, M)

    tt, us = solver.integrate()

    print("Alternativt begynnelsevillkor")
    print("M = ", M)
    print("dt = ", solver.h)
    print("Max |u| = ", np.max(np.abs(us)))

    U = np.zeros((N+2, M+1))
    U[1:-1, :] = us

    xx = np.linspace(0, L, N+2)
    TT, XX = np.meshgrid(tt, xx)

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection='3d')

    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])

    ax.set_xlabel("Tid t")
    ax.set_ylabel("Position x")
    ax.set_zlabel("u(t,x)")
    ax.set_title("Crank-Nicolson - Alternativt begynnelsevillkor")

    plt.show()
    #Funkar även nu med annat begynnelsevillkor



#3.1 skapa FDMddx enligt u'(x_i)=(u_i+1 - u_i-1)/2*deltax
#Gör detta i project2
def f31():
    #Testar så funkar
    L=1
    N=100
    dx, grid, S, BCcorr = FDMddx(L, Dirichlet(0), Dirichlet(0), N)
    #Testfunktion
    def f(x):
        return np.sin(np.pi*x)
    def df_exact(x):
        return np.pi*np.cos(np.pi*x)

    u = f(grid)
    #Numerisk approx. av derivatan
    du_num = S @ u + BCcorr
    #Exakt derivata
    du_exact = df_exact(grid)

    plt.figure()
    plt.plot(grid, du_num, label="Numerisk derivata")
    plt.plot(grid, du_exact, "--", label="Exakt derivata")
    plt.xlabel("Position x")
    plt.ylabel("u'(x)")
    plt.title("Test av FDMddx")
    plt.legend()
    plt.grid()
    plt.show()

    print("Maximalt fel:", np.max(np.abs(du_num-du_exact)))
    #Funkar bra ty följer exakta kurvan bra


#3.2 Solver for convection-diffusion with FDMddx and FDMd2dx2

#Lös u_t + au_x = du_xx med homogena DIrichletvillkoret
#u(t,0)=u(t,1)=0
#Med finita differenser får vi ekvationen:
#U^prick = (d*T_deltax - a*S_deltax)*U
#T_deltax approximerar 2:a derivatan u_xx
#S_deltax approximerar 1:a derivatan u_x
#a är koncektionshastigheten
#d är diffusiviteten
#Definierar matrisen A = d*T_deltax - a*S_deltax
#Med trapetsregeln ger detta ett ekvationssystem för varje tidssteg som ska lösas

#Skapa matrisen A med Tmat som approx. 2:a derivatan och Smat den som approx. 1:a derivatan

class ConvDiffIVP(LTE):
    def __init__(self,t0, T, a, d, L, N, g):
                #Randvillkor
        BCleft = Dirichlet(0)
        BCright = Dirichlet(0)

        dx, grid, Tmat, BCcorrT = FDMd2dx2(L, BCleft, BCright, N)
        dx, grid, Smat, BCcorrS = FDMddx(L, BCleft, BCright, N)
            
        #Skapar systemmatrisen A
        A = d*Tmat - a*Smat

        y0= g(grid)

        super().__init__(t0, T, y0, A)
        self.grid = grid
        self.dx = dx

#Skapa convdiffsolver
class ConvDiffSolver(TrapezoidalRule):
    pass


def f32():
    #Testa med pulsinitialvillkoret g(x)=exp(-100(x-0.5)^2)
    def g(x):
        return np.exp(-100*(x-0.5)**2)

    ivp = ConvDiffIVP(t0=0, T=0.1, a=1, d=0.1, L=1, N=100, g=g)
    solver = ConvDiffSolver(ivp, 1000)
    tt, U = solver.integrate()
    xx = ivp.grid
    
    
    plot_single_timestep_and_show(tt, xx, U)

    #Grafen visar numeriska lösningen till konvektions diffusionskevationen med slider fram till T=0.1
    #Dvs beskriver hur en initial koncentration eller puls förändras över tid genom konvektion och diffusion
    #Konvektion: pulsen transporteras åt höger med hastigheten a=1.
    #Diffusion: pulsen breder ut sig ty ämnet sprids från områden med hög koncentration till ställen med låg koncentration
    #Kan beräkna teoretiska toppen och var den är och det stämmer överens


#3.3 Testa olika parametrar och varför måste d >= 0?

def f33():

    L=1
    T=0.1
    N=100
    M=1000

    dx, grid, Tmat, BCcorr = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
    #Tar ett asymmetriskt begynnelsevillkor
    def g(x):
        return x*(1-x)*(1+2*x)
    #Olika typer av a respektive d
    parameters = [(1, 0.1), (-1,0.1), (1, 0.5), (1, 0.01)]
    fig, axes = plt.subplots(2, 2, figsize=(12,8))
    axes = axes.flatten()

    for i, (a,d) in enumerate(parameters):
        #Skapa IVP och lösaren
        ivp = ConvDiffIVP(t0=0, T=T, a=a, d=d, L=L, N=N, g=g)
        solver = ConvDiffSolver(ivp, M)
        tt, U = solver.integrate()

        #Beräknar Peclet-talet
        Pe = abs(a)*dx/(2*d)

        #Rita begynnelsevillkoret och lösningen vid sluttiden
        axes[i].plot(grid, g(grid), "--", label="Begynnelsevillkor")
        axes[i].plot(grid, U[:, -1], label="Lösning vid T")

        axes[i].set_xlabel("Position x")
        axes[i].set_ylabel("u(t,x)")
        axes[i].set_title(
            f"a = {a}, d = {d}, Pe = {Pe:.3f}"
        )
        axes[i].legend()
        axes[i].grid()

        print("a =", a, "d =", d)
        print("Mesh Peclet =", Pe)
        print("Max |u(T,x)| =", np.max(np.abs(U[:, -1])))
        print()

    plt.tight_layout()
    plt.show()
    #Rimliga ty för a=1, d=0.1 => konvektionen transporterar profilen åt höger och diffusionen att den breder ut sig och blir jämnare
    #a=-1, d=0.1 => profilen transporteras åt vänster ist.
    #a=1, d=0.5 => diffusionen blir starkare => profilen sprids mer/jämnas ut snabbare och max amplitud minskar
    #a=1, d=0.01 => a dominerar => betydligt mindre utbredning från diffusionen
    #Peclet tal ska vara mindre än 1 vilket det är
    #d>=0 ty om d>0 => får antidiffusion => gör problemet instabilt ty små variationer förstärks istället för att jämnas ut

#3.4 vad sker om d=0?
#Då blir ekvationen u_t+au_x=0 dvs konvektionsekvationen/advektionsekvationen
#=>funktionen breder ej ut sig och jämnas ej ut genom diffusion

def f34():
    L=1
    T=0.1
    N=100
    M=1000
    a=1

    def g(x):
        return x*(1-x)*(1+2*x)

    #Jämför både d=0 och d=0.1
    d_values = [0, 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, d in enumerate(d_values):
        ivp = ConvDiffIVP(t0=0, T=T, a=a, d=d, L=L, N=N, g=g)
        solver = ConvDiffSolver(ivp, M)
        tt, U = solver.integrate()

        #Plotta begynnelsevillkor och lösning vid sluttiden
        axes[i].plot(ivp.grid, g(ivp.grid), "--", label="Begynnelsevillkor")
        axes[i].plot(ivp.grid, U[:, -1], label="Lösning vid T")

        axes[i].set_xlabel("Position x")
        axes[i].set_ylabel("u(t,x)")
        axes[i].set_title(f"a = {a}, d = {d}")
        axes[i].legend()
        axes[i].grid()

    plt.tight_layout()
    plt.show()
    #Rimliga grafer ty ingen diffusion sker för d=0. vi har bara en förstaderivata -> ett randvillkor men vi ger två randvillkor vilket gör ekvationen överbestämd därav felet

#4.1 

# Varje U(t)_d = U(t)_(d+N*m) där m är ett heltal.
# Dvs U(t)_0 = U(t)_N = U(t)_2N etc

#4.2, 4.3
# g(0) = g(1) och g'(0)=g'(1) ger oss en möjlig startfunktion  g(x)= x^2(1-x)

def AdvectionStep(Un, mu, a):
    return (a*mu/2 * (1 + a*mu) * np.roll(Un, 1) + (1 - a**2*mu**2) * Un - a*mu/2 * (1 - a*mu) * np.roll(Un, -1))

class AdvectionIVP(IVP):
    def __init__(self, t0, T, a, N, g):
        self.a = a
        self.dx = 1/N
        self.grid = np.arange(N) * self.dx
        super().__init__(t0, T, g(self.grid))

class LaxWendroff(Solver):
    def step(self, tn, un):
        mu = self.h / self.ivp.dx
        return AdvectionStep(un, mu, self.ivp.a)

#4.4

def f44():
    def g(x):
        return np.exp(-100*(x - 0.5)**2)

    N = 100
    T = 12 
    #abs(a)*T = 6, pulsen korsar randen 6 gånger
    M = 1000
    a_values = [-0.5, 0.5]

    fig = plt.figure(figsize=(14, 10))

    for i, a in enumerate(a_values):
        ivp = AdvectionIVP(t0=0, T=T, a=a, N=N, g=g)
        solver = LaxWendroff(ivp, M)
        tt, us = solver.integrate()                 
        # us: (N, M+1)
        print("a =", a, " CFL =", a*solver.h/ivp.dx)

        #Lägger till u(t,1) = u(t,0) bara för plotten
        xx = np.append(ivp.grid, 1.0)
        U = np.vstack([us, us[0:1, :]])             
        # (N+1, M+1)
        TT, XX = np.meshgrid(tt, xx)
            
        ax = fig.add_subplot(1, 2, i+1, projection='3d')
        ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
        ax.view_init(90, 180)
        ax.set_xlabel("Tid t")
        ax.set_ylabel("Position x")
        ax.set_zlabel("u(t,x)")
        ax.set_title(f"a = {a}")

    plt.show()

#4.5
def f45():
    def g(x):
        return np.exp(-100*(x - 0.5)**2)

    N = 180
    T = 5
    M_values = [900, 1000]
    a = 1

    for i, M in enumerate(M_values):
        ivp = AdvectionIVP(t0=0, T=T, a=a, N=N, g=g)
        solver = LaxWendroff(ivp, M)
        tt, us = solver.integrate()
        #us: (N, M+1)
        cfl = a*solver.h/ivp.dx
        print("M =", M, " CFL =", cfl)
        #CFL = a * dt/dx = a*(T*N) / M
        rms = np.sum(np.abs(us)**2/N,axis=0)**(1./2)
        plt.plot(tt, rms/rms[0], label=f"CFL = {cfl:.2f}  (M = {M})")
    plt.xlabel("Tid t")
    plt.ylabel("RMS (normerad)")
    plt.title("RMS vs tid")
    plt.legend()
    plt.grid()
    plt.show()
    #not conserving the norm, CFL below 1 leads to damped norm

#5.1

#u_tt = 2*u*u_x^2 + u^2*u_xx

#5.2

#u(t+Dt, x) = u(t, x) - Dt * u*u_x + (Dt)^2/2! * (2*u*u_x^2+u^2*u_xx)
#U^(n+1) = U^n - Dt * U^n*S_(Dx)*U^n + (Dt)^2/2! * (2*U^n*(S_(Dx)*U^n)^2 + (U^n)^2*T_(Dx)*U^n)

#5.3
def LW(Un, mu):
    U_prime = (np.roll(Un, -1) - np.roll(Un, 1))
    U_biss = (np.roll(Un, -1) - 2*Un + np.roll(Un, 1))
    U_new = Un - 1/2 * mu * Un * U_prime + 1/2 * mu**2 * (1/2*Un*U_prime**2 + Un**2*U_biss)
    return U_new



#5.4

def periodicT(N, dx):
    T = np.diag(-2*np.ones(N)) + np.diag(np.ones(N-1), 1) + np.diag(np.ones(N-1), -1)
    T[0, -1] = 1       
    T[-1, 0] = 1          
    return T / dx**2


class ViscousBurgerIVP(IVP):
    def __init__(self, t0, T, d, N, g):
        self.d = d
        self.dx = 1/N
        self.grid = np.arange(N) * self.dx
        self.A = periodicT(N, self.dx)
        super().__init__(t0, T, g(self.grid))

class ViscousBurgerSolver(Solver):
    def __init__(self, ivp, M):              
        super().__init__(ivp, M)                   
        I = np.eye(len(ivp.y0))
        Ad = ivp.d * ivp.A
        self.B = I - self.h/2 * Ad
        self.C = I + self.h/2 * Ad

    def step(self, tn, un):
        U_lw = LW(un, self.h / self.ivp.dx)
        return scipy.linalg.solve(self.B, self.C @ U_lw)

#5.5

def f55():
    def g(x):
        return 2*np.exp(-100*(x-0.5)**2)

    N = 300
    T = 2
    M = 2000
    d = 0.01

    ivp = ViscousBurgerIVP(t0=0, T=T, d=d, N=N, g=g)
    solver = ViscousBurgerSolver(ivp, M)
    print("mu*max(abs(u0)) =", solver.h/ivp.dx * np.max(np.abs(ivp.y0))) 
    #ska vara <1
    tt, us = solver.integrate()                                       

    #Lägger till u(t,1) = u(t,0) för plotten
    xx = np.append(ivp.grid, 1.0)
    U = np.vstack([us, us[0:1, :]])
    TT, XX = np.meshgrid(tt, xx)

    #3D-yta
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(projection='3d')
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    ax.set_xlabel("Tid t")
    ax.set_ylabel("Position x")
    ax.set_zlabel("u(t,x)")
    ax.set_title(f"Viscous Burgers, d = {d}, N = {N}, M = {M}")
    
    plt.show()
    
    plot_single_timestep_and_show(tt, xx, U)