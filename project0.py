import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt



class IVP:
    def __init__(self, t0, T, y0):
        self.t0 = t0
        self.T = T
        self.y0 = y0

    def f(self, t, y):
        raise NotImplementedError("The function f(t, y) must be implemented in the subclass.")

class LTE(IVP):
    def __init__(self, t0, T, y0, A):
            super().__init__(t0, T, y0)
            self.A = A

    def f(self, t, y):
        return self.A @ y

    def exact(self,t):
        return scipy.linalg.expm((t- self.t0) * self.A) @ self.y0

class LotkaVolterra(IVP):
     def __init__(self, t0, T, y0, a, b, c, d):
          super().__init__(t0, T, y0)
          self.a = a
          self.b = b
          self.c = c
          self.d = d

     def f(self, t, u):
          x = u[0]
          y = u[1]

          return np.array([self.a*x - self.b*x*y, self.c*x*y - self.d*y])
     
class Solver:
     def __init__(self, ivp, N, tol = 1e-6, adaptive=False):
          self.ivp = ivp
          self.u = ivp.y0
          self.N = N
          self.tol = tol
          self.adaptive = adaptive

          if adaptive:
               self.grid = [ivp.t0]
          else:
               self.grid = np.linspace(ivp.t0, ivp.T, N + 1) 
               self.h = (ivp.T - ivp.t0) / N

     def step(self, tn, un):
           raise NotImplementedError("The step method must be implemented in the subclass.")

     def newstep(self):
          rn = scipy.linalg.norm(self.errest)
          rold = self.errestold

          self.h = ((self.tol / rn)**(2/(3*self.k)) * (self.tol / rold)**(-1/(3*self.k)) * self.h)
          self.errestold = rn

          return self.h
     def integrate(self): 

          if not self.adaptive: 
             self.us = np.zeros((len(self.u), self.N + 1))
             self.us[:, 0] = self.u  

             for i in range(self.N):
                 self.u = self.step(self.grid[i], self.u)
                 self.us[:, i + 1] = self.u
             return self.grid, self.us
          else:  
               t = self.ivp.t0
               T = self.ivp.T
               direction = np.sign(T - t)

               self.h = (abs(T - t) * self.tol**(1/self.k) / (100 * (1 + scipy.linalg.norm(self.ivp.f(t, self.u)))))
               self.h = direction * self.h

               self.grid = [t]
               us = [self.u.copy()]

               while direction * (T - t) > 0:

                    if abs(self.h) >= abs(T - t):
                         self.h = T - t
                         t_new = T
                    else:
                         t_new = t + self.h

                    self.u = self.step(t, self.u)
                    t = t_new
                    self.grid.append(t)
                    us.append(self.u.copy())
          
                    if t != T:
                         self.newstep()
     
               self.us = np.array(us).T

               return self.grid, self.us

     



class ExplicitEuler(Solver): 
     def __init__(self, ivp, N):
          super().__init__(ivp, N)
     def step(self, tn, un):
          return un + self.h * self.ivp.f(tn, un)    

class TrapezoidalRule(Solver):
     #Definierar trapezoidal rule enligt teorin
     def __init__(self, ivp, N):
          super().__init__(ivp,N)
     def step(self, tn, un):
          A = self.ivp.A
          I = np.eye(A.shape[0])
          B = I - (self.h/2)*A
          C = I + (self.h/2)*A
          return scipy.linalg.solve(B, C @ un)
          

class Evaluator:
     def __init__(self, ivp, solver_type):
          self.ivp = ivp
          self.solver_type = solver_type

     def errvstime(self, N):
         solver = self.solver_type(self.ivp, N)
         grid, us = solver.integrate()

         errs = np.zeros(N+1)

         for k in range(N+1):
              error = us[:,k] - self.ivp.exact(grid[k])
              errs[k] = scipy.linalg.norm(error)

         return grid, errs

     def errvsh(self, Ns):
         hs = np.zeros(len(Ns))
         errs = np.zeros(len(Ns))

         for i, N in enumerate(Ns):
              solver = self.solver_type(self.ivp,N)
              grid,us = solver.integrate()

              hs[i] = solver.h
              error = us[:,-1] - self.ivp.exact(self.ivp.T)
              errs[i] = scipy.linalg.norm(error)

         return hs, errs       