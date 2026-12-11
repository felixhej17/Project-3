import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from project0 import Solver, IVP, LTE, Evaluator, LotkaVolterra
from scipy.integrate import solve_ivp

class RK4(Solver): 
    def step(self, tn, un):
        Y1 = self.ivp.f(tn, un)
        Y2 = self.ivp.f(tn+ self.h/2, un + self.h*Y1/2)
        Y3 = self.ivp.f(tn + self.h/2, un + self.h*Y2/2)
        Y4 = self.ivp.f(tn + self.h, un + self.h*Y3)

        return un + self.h/6 * (Y1 + 2*Y2 + 2*Y3 + Y4)


ivp = LTE(
    t0=0,
    T=1,
    y0=np.array([2.0]),
    A=np.array([[-1.0]])
)

evaluator = Evaluator(ivp, RK4)

Ns = 2**np.arange(3, 11)

hs, errs = evaluator.errvsh(Ns)


##2.2 plot
plt.figure()

plt.loglog(hs, errs, "o-", label="RK4")

## Referenslinje med lutning 4
plt.loglog(
    hs,
    errs[-1] * (hs / hs[-1])**4,
    "--",
    label="O(h^4)"
)

plt.xlabel("Steglängd h")
plt.ylabel("Globalt fel")
plt.title("RK4: Globalt fel som funktion av steglängden")
plt.legend()
plt.grid()
plt.show()



class RK34(Solver):

    def __init__(self, ivp, N, tol=1e-6, adaptive=False):
         super().__init__(ivp, N, tol, adaptive)
         self.k = 4
         self.errest = None
         self.errestold = tol

    def step(self, tn, un):
            Y1 = self.ivp.f(tn, un)
            Y2 = self.ivp.f(tn+ self.h/2, un + self.h*Y1/2)
            Y3 = self.ivp.f(tn + self.h/2, un + self.h*Y2/2)
            Z3 = self.ivp.f(tn + self.h, un - self.h*Y1 + 2*self.h*Y2)
            Y4 = self.ivp.f(tn + self.h, un + self.h*Y3)
            self.errest = self.h/6 * (2*Y2 + Z3 - 2*Y3 -Y4)
            return un + self.h/6 * (Y1 + 2*Y2 + 2*Y3 + Y4)


## Avsnitt 3 Lotka-Volterra. Gör sen så varje uppgift har kod så kan testa att funkar på redovisningen

## 3.2

ivp = LotkaVolterra(
    t0=0,
    T=15,
    y0=np.array([1.0, 1.0]),
    a=3,
    b=9,
    c=15,
    d=15
)

solver = RK34(ivp, N=10, tol=1e-6, adaptive=True)
grid, us = solver.integrate()
print("Antal steg: ", len(grid)-1)
print("Sista tidpunkten: ", grid[-1])

x= us[0,:]
y = us[1, :]

plt.figure()
plt.plot(grid, x, label="Kaniner (x)")
plt.plot(grid, y, label="Rävar (y)")

plt.xlabel("Tid")
plt.ylabel("Population")
plt.title("Lotka-Volterra")
plt.legend()
plt.grid()
plt.show()

plt.figure()
plt.plot(x,y)
plt.xlabel("Kaniner (x)")
plt.ylabel("Rävar (y)")
plt.title("Fasporträtt")
plt.grid()
plt.show()



## 3.3

initial_values = [[1.0, 1.0], [1.2, 1/3], [0.8, 0.5]]

plt.figure()

for y0 in initial_values:
     ivp = LotkaVolterra(t0=0, T=15, y0=np.array(y0), a=3, b=9, c=15, d=15)
     solver = RK34(ivp, N=10, tol=1e-6, adaptive=True)
     grid, us= solver.integrate()

     x = us[0,:]
     y = us[1,:]

     plt.plot(x, y, label="Startvärde (y0)")

plt.xlabel("Kaninpopulation (x)")
plt.ylabel("Rävpopulation (y)")
plt.title("Fasporträtt med olika begynnelsevärden")
plt.legend()
plt.grid()
plt.show()     

##3.4

ivp = LotkaVolterra(t0=0, T=120, y0=np.array([1.0,1.0]), a=3, b=9, c=15, d=15)

solver = RK34(ivp, N=10, tol=1e-6, adaptive=True)
grid, us = solver.integrate()

x = us[0,:]
y = us[1,:]

H = 15*x + 9*y -15*np.log(x) - 3*np.log(y)
H0 = H[0]
H_fel = np.abs(H/H0 -1)

plt.figure()
plt.semilogy(grid, H_fel)
plt.xlabel("Tid")
plt.ylabel("(H(x,y) / H(x0,y0)) - 1")
plt.title("Numeriskt fel")
plt.grid()
plt.show()

##4.1, 4.2
class VanDerPol(IVP):
     def __init__(self, t0, T, y0, mu):
          super().__init__(t0, T, y0)
          self.mu=mu

     def f(self, t, y):
          y1 = y[0]
          y2 = y[1]
          return np.array([y2, self.mu * (1 - y1**2) * y2 - y1])

mu = 100

ivp = VanDerPol(t0=0, T=2*mu, y0=np.array([2.0, 0.0]), mu=mu)
solver = RK34(ivp, N=10, tol=1e-6, adaptive=True)

grid,us = solver.integrate()
steps = np.diff(grid)
print("Minsta steglängd:", np.min(steps))
print("Största steglängd:", np.max(steps))
print("Antal steg:", len(steps))

plt.figure()
plt.semilogy(grid[:-1], steps)
plt.xlabel("t")
plt.ylabel("Steglängd h")
plt.title("Steglängder för Van der Pol")
plt.grid()
plt.show()
print("Antal steg: ", len(grid)-1)
print("Sista tidpunkten: ", grid[-1])

y1 = us[0,:]
y2 = us[1,:]
plt.figure()
plt.plot(grid, y2)
plt.xlabel("t")
plt.ylabel("y2(t)")
plt.title("Van Der Pol: y2(t), mu=100")
plt.grid()
plt.show()

plt.figure()
plt.plot(y1, y2)
plt.xlabel("y1")
plt.ylabel("y2")
plt.title("Fasporträtt för Van Der Pol, mu=100")
plt.grid()
plt.show()

##4.3
mu_values = [10, 15, 22, 33, 47, 68, 100, 150, 220, 330]
N_values = []
for mu in mu_values:
     ivp = VanDerPol(
          t0=0, T=0.7*mu, y0=np.array([2.0,0.0]), mu=mu
    )
     solver = RK34(ivp, N=10, tol=1e-6, adaptive=True)
     grid, us = solver.integrate()
     N= len(grid) - 1
     N_values.append(N)

     print("mu = ", mu, "Antal steg= ", N)

plt.figure()
plt.loglog(mu_values, N_values, 'o-')
plt.xlabel("mu")
plt.ylabel("Antalsteg N")
plt.title("Antal steg som funktion av mu")
plt.grid(True)
plt.show()

##4.4
mu_values = [10, 15, 22, 33, 47, 68, 100, 150, 220, 330]
BDF_N_values = []
for mu in mu_values:
     ivp = VanDerPol(
          t0=0, T=0.7*mu, y0=np.array([2.0,0.0]), mu=mu
    )
     sol = solve_ivp(ivp.f, [ivp.t0,ivp.T], ivp.y0, method='BDF', atol=1e-6, rtol=1e-6)
     N = len(sol.t) - 1
     BDF_N_values.append(N)
     print("mu= ", mu, "Antal steg: ", N)
     print("Antal funktionsanrop: ", sol.nfev)

plt.figure()
plt.loglog(mu_values, BDF_N_values, 'o-')
plt.xlabel("mu")
plt.ylabel("Antal steg N")
plt.title("BDF: Antal steg som funktion av mu")
plt.grid(True)
plt.show()

large_mu_values = [1000, 10000, 100000]

for mu in large_mu_values:

    ivp = VanDerPol(
        t0=0,
        T=0.7*mu,
        y0=np.array([2.0, 0.0]),
        mu=mu
    )

    sol = solve_ivp(
        ivp.f,
        [ivp.t0, ivp.T],
        ivp.y0,
        method='BDF',
        atol=1e-6,
        rtol=1e-6
    )

    print(
        "mu =", mu,
        "Antal steg =", len(sol.t)-1,
        "Funktionsanrop =", sol.nfev,
        "Lyckades =", sol.success
    )

##4.5
mu_values = [10, 15, 22, 33, 47, 68, 100, 150, 220, 330, 470, 680, 1000]
RK45_N_values = []
for mu in mu_values:

    ivp = VanDerPol(
        t0=0,
        T=0.7*mu,
        y0=np.array([2.0, 0.0]),
        mu=mu
    )

    sol = solve_ivp(
        ivp.f,
        [ivp.t0, ivp.T],
        ivp.y0,
        method='RK45',
        atol=1e-6,
        rtol=1e-6
    )

    print(
        "mu =", mu,
        "Antal steg =", len(sol.t)-1,
        "Funktionsanrop =", sol.nfev,
        "Lyckades =", sol.success
    )