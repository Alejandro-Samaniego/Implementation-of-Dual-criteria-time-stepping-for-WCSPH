from dataclasses import dataclass, field
import time

import os

import numpy as np
import numba as nb
from numba import njit, prange

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# 1. Parameters
# ----------------------------------------------------------------------------
@dataclass
class Params:
    # geometry
    dp: float = 0.01                 # initial space between particles
    h: float = 0.0                   # smoothing size (paper: 1.3*dp)
    cutoff: float = 0.0              # cutoff radius (paper: 2*h)
    box: tuple = (1.0, 1.0)          # (Lx, Ly) domain
    periodic: tuple = (False, False)  # periodicity (x, y)
    riem_lim: float = 3.0
    use_reinit: bool = False

    # fisica
    p0: float = 0.0
    rho0: float = 1.0
    c0: float = 10.0                 # artificial sound speed (~10*Umax)
    eta: float = 0.0                  # kinematic viscosity
    nu:float = 0.0
    g: float = 0.0                   # gravity
    free_surface: bool = False     
    tvf: bool = True

    # tiempo
    cfl_ad: float = 0.25
    cfl_ac: float = 0.6
    t_end: float = 1.0
    mode: str = "dual"               # "dual" | "baseline"

    def finalize(self):
        self.h = 1.3*self.dp
        self.cutoff = 2*self.h
        self.eta = self.nu*self.rho0
        if self.tvf == True:
            self.p0 = self.rho0*self.c0**2
        #self.p0 = 0

        if self.mode == "baseline":
            self.cfl_ac = 0.25



class Particles:
    def __init__(self, n: int):
        self.n = n
        self.x = np.zeros(n)
        self.y = np.zeros(n)
        self.vx = np.zeros(n)
        self.vy = np.zeros(n)
        self.rho = np.zeros(n)
        self.p = np.zeros(n)
        self.m = np.zeros(n)
        self.is_wall = np.zeros(n, dtype=np.bool_)
        self.dvx = np.zeros(n)
        self.dvy = np.zeros(n)
        self.drho = np.zeros(n)
        self.sumW0 = np.zeros(n)     # sum_j W_ij initial 
    
        


# ----------------------------------------------------------------------------
# 2. Kernel (Wendland 5o order, support 2h, 2D)
# ----------------------------------------------------------------------------


@njit(cache=True, inline="always")
def kernel_W(r, h):
    q = r/h
    alpha_d = 7/(4*np.pi*h**2)

    W = np.zeros_like(r)
    mask = q < 2.0
    W[mask] = alpha_d*(1+2*q[mask])*(1-q[mask]/2)**4

    return W

@njit(cache=True, inline="always")
def kernel_dWdr(r, h):
    q = r/h
    alpha_d = 7/(4*np.pi*h**2)

    grad_w = np.zeros_like(r)
    mask = (r > 1e-6) & (q < 2.0)

    grad_w[mask] = (
        alpha_d/h
        * (-5*q[mask]*(1-q[mask]/2)**3)
        / r[mask]
    )

    return grad_w



# ----------------------------------------------------------------------------
# 3. Interaction configuration: Verlet list
# ----------------------------------------------------------------------------
class InteractionList:
    def __init__(self, skin_depth, R_list, l_cell, nx, ny):
        self.offsets = None   
        self.offsets_neighbour = None
        self.nbr_j = None     
        self.W = None         
        self.dWx = None       
        self.dWy = None       
        self.dWdr = None       
        self.skin_depth = skin_depth # in the paper even though using verlet we dont recompute the list nor the kernels until the advection step so it does not make sense.
        self.R_list = R_list
        self.l_cell = l_cell
        self.nx:int = nx
        self.ny:int = ny

    def build_interaction_list(self, pa: Particles, prm: Params):

        if prm.periodic[0]: pa.x = np.mod(pa.x, prm.box[0])
        if prm.periodic[1]: pa.y = np.mod(pa.y, prm.box[1])
        cx = np.minimum(np.floor(pa.x/self.l_cell).astype(np.int32), self.nx - 1)
        cy = np.minimum(np.floor(pa.y/self.l_cell).astype(np.int32), self.ny - 1)


        # cx = np.floor(pa.x/self.l_cell).astype(np.int32)
        # cy = np.floor(pa.y/self.l_cell).astype(np.int32)

        c = cx + self.nx*cy

        n_cells = self.nx*self.ny
        cell_counts = np.zeros(n_cells, dtype=np.int32)

        for i in range(pa.n):
            cell_counts[c[i]] += 1

        offsets = np.zeros(n_cells+1, dtype=np.int32)

        for i in range(n_cells):
            offsets[i+1] = offsets[i] + cell_counts[i]

        particle_indices = np.zeros(pa.n, dtype=np.int32)

        cell_cursor = offsets[:-1].copy()

        for i in range(pa.n):
            cell = c[i]

            pos = cell_cursor[cell]
            particle_indices[pos] = i

            cell_cursor[cell] += 1

        counts_neighbour = np.zeros(pa.n, dtype=np.int32)
        if prm.periodic == (False, False):
            for i in range(pa.n):
                # cell = c[i]
                cx_part = cx[i]
                cy_part = cy[i]
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        nx_part = cx_part + dx
                        ny_part = cy_part + dy
                        if 0 <= nx_part < self.nx and 0 <= ny_part < self.ny:
                            c_candidate = nx_part + self.nx*ny_part
                            for j in range(offsets[c_candidate], offsets[c_candidate+1]):
                                part_j = particle_indices[j]
                                rij2 = d2(pa, i, part_j, prm)
                                if rij2 <= self.R_list**2:
                                    counts_neighbour[i] += 1

            self.offsets_neighbour = np.zeros(pa.n+1, dtype=np.int32)

            for i in range(pa.n):
                self.offsets_neighbour[i+1] = self.offsets_neighbour[i] + counts_neighbour[i]

            n_pairs = self.offsets_neighbour[-1]
            self.nbr_j = np.empty(n_pairs, dtype=np.int32)

            for i in range(pa.n):
                    # cell = c[i]
                    cx_part = cx[i]
                    cy_part = cy[i]
                    k = 0

                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            nx_part = cx_part + dx
                            ny_part = cy_part + dy
                            if 0 <= nx_part < self.nx and 0 <= ny_part < self.ny:
                                c_candidate = nx_part + self.nx*ny_part
                                for j in range(offsets[c_candidate], offsets[c_candidate+1]):
                                    part_j = particle_indices[j]
                                    rij2 = d2(pa, i, part_j, prm)
                                    if rij2 <= self.R_list**2:
                                        self.nbr_j[self.offsets_neighbour[i] + k] = part_j
                                        k += 1
        elif prm.periodic == (True, True):
            for i in range(pa.n):
                # cell = c[i]
                cx_part = cx[i]
                cy_part = cy[i]
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        nx_part = (cx_part + dx)%self.nx
                        ny_part = (cy_part + dy)%self.ny
                        c_candidate = nx_part + self.nx*ny_part
                        for j in range(offsets[c_candidate], offsets[c_candidate+1]):
                            part_j = particle_indices[j]
                            rij2 = d2(pa, i, part_j, prm)
                            if rij2 <= self.R_list**2:
                                counts_neighbour[i] += 1

            self.offsets_neighbour = np.zeros(pa.n+1, dtype=np.int32)

            for i in range(pa.n):
                self.offsets_neighbour[i+1] = self.offsets_neighbour[i] + counts_neighbour[i]

            n_pairs = self.offsets_neighbour[-1]
            self.nbr_j = np.empty(n_pairs, dtype=np.int32)

            for i in range(pa.n):
                    # cell = c[i]
                    cx_part = cx[i]
                    cy_part = cy[i]
                    k = 0

                    for dx in range(-1, 2):
                        for dy in range(-1, 2):
                            nx_part = (cx_part + dx)%self.nx
                            ny_part = (cy_part + dy)%self.ny
                            c_candidate = nx_part + self.nx*ny_part
                            for j in range(offsets[c_candidate], offsets[c_candidate+1]):
                                part_j = particle_indices[j]
                                rij2 = d2(pa, i, part_j, prm)
                                if rij2 <= self.R_list**2:
                                    self.nbr_j[self.offsets_neighbour[i] + k] = part_j
                                    k += 1

        else:
            raise NotImplementedError


        

        
        self.W = np.zeros(n_pairs)
        self.dWx = np.zeros(n_pairs)
        self.dWy = np.zeros(n_pairs)
        self.dWdr = np.zeros(n_pairs)

        for i in range(pa.n):
            xi = pa.x[i]
            yi= pa.y[i]
            sl = slice(self.offsets_neighbour[i], self.offsets_neighbour[i+1])
            xj = pa.x[self.nbr_j[sl]]
            yj = pa.y[self.nbr_j[sl]]
            dxv = xi - pa.x[self.nbr_j[sl]]
            dyv = yi - pa.y[self.nbr_j[sl]]
            if prm.periodic[0]: dxv = dxv - prm.box[0]*np.round(dxv/prm.box[0])
            if prm.periodic[1]: dyv = dyv - prm.box[1]*np.round(dyv/prm.box[1])
            r = np.sqrt(dxv**2 + dyv**2)
            # r = norm_r(xi, yi, xj, yj)
            self.W[sl] = kernel_W(r, prm.h)
            self.dWdr[sl] = kernel_dWdr(r, prm.h)
            self.dWx[sl] = self.dWdr[sl]*dxv
            self.dWy[sl] = self.dWdr[sl]*dyv




# ----------------------------------------------------------------------------
# 4. Interaction (read, no modification)
# ----------------------------------------------------------------------------
@njit(cache=True)
def eos(rho, rho0, c0):
    p = c0**2*(rho-rho0)
    return p

@njit(cache=True)
def norm_r(xi, yi, xj, yj):
    r = np.sqrt((xi-xj)**2+(yi-yj)**2)
    return r

def d2(pa, i, j, prm):
    dx = pa.x[i] - pa.x[j]
    dy = pa.y[i] - pa.y[j]
    if prm.periodic[0]: dx -= prm.box[0]*np.round(dx/prm.box[0])
    if prm.periodic[1]: dy -= prm.box[1]*np.round(dy/prm.box[1])
    return dx*dx + dy*dy


@njit(cache=True, parallel=True)
def reinit_density(rho, offsets_neighbour, W, sumW0, rho0, free_surface):
    if free_surface == True:
        for i in range(len(rho)):
            rho[i] = max(rho[i], rho0*np.sum(W[offsets_neighbour[i]:offsets_neighbour[i+1]])/sumW0[i])
    else:
        for i in range(len(rho)):
            rho[i] = rho0*np.sum(W[offsets_neighbour[i]:offsets_neighbour[i+1]])/sumW0[i]



@njit(cache=True, parallel=True)
def compute_viscous_accel(x, y, vx, vy, rho, drho, dvx, dvy, m, offsets_neighbour, nbr_j, dWx, dWy, dWdr, rho0, c0, eta, p0, riem_lim):
    for i in range(len(x)):
        xi = x[i]
        yi= y[i]
        xj = x[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]
        yj = y[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]
        vijx = vx[i]-vx[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]
        vijy = vy[i]-vy[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]
        vijx_mean = (vx[i]+vx[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]])/2
        vijy_mean = (vy[i]+vy[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]])/2
        dWxi = dWx[offsets_neighbour[i]:offsets_neighbour[i+1]]
        dWyi = dWy[offsets_neighbour[i]:offsets_neighbour[i+1]]
        dWdri = dWdr[offsets_neighbour[i]:offsets_neighbour[i+1]]

        mj = m[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]

        rij = norm_r(xi, yi, xj, yj)

        gn = np.sqrt(dWxi**2 + dWyi**2)
        gn_safe = np.where(gn > 0, gn, 1.0)
        eijx = np.where(gn > 0, dWxi/gn_safe, 0.0)
        eijy = np.where(gn > 0, dWyi/gn_safe, 0.0)

        rhoL = rho[i]
        rhoR = rho[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]
        rho_bar = (rhoL + rhoR)/2

        PL = eos(rhoL, rho0, c0)
        PR = eos(rhoR, rho0, c0)
        P_bar = (PL + PR)/2

        UL = vx[i]*eijx+vy[i]*eijy
        UR = vx[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]*eijx+vy[nbr_j[offsets_neighbour[i]:offsets_neighbour[i+1]]]*eijy
        U_ced = vijx_mean*eijx+vijy_mean*eijy

        beta = np.minimum(riem_lim*np.maximum(UL-UR,0), c0)
        P_riemann = P_bar + 0.5*rho_bar*beta*(UL-UR)
        U_riemann = (UL + UR)/2 + 0.5*(PL-PR)/(rho_bar*c0)

        vijx_mean = U_riemann*eijx + (vijx_mean-U_ced*eijx)
        vijy_mean = U_riemann*eijy + (vijy_mean-U_ced*eijy)


        prod_dot = (vx[i]-vijx_mean)*dWxi + (vy[i]-vijy_mean)*dWyi


        dvix = -2*np.sum(mj*P_riemann/(rho[i]*rhoR)*dWxi)
        dviy = -2*np.sum(mj*P_riemann/(rho[i]*rhoR)*dWyi)

        dvix_visc = 2*np.sum(mj*eta/(rho[i]*rhoR)*vijx*dWdri) #no rij dividing because it is already inside dwdr
        dviy_visc = 2*np.sum(mj*eta/(rho[i]*rhoR)*vijy*dWdri)

        drho[i] = 2*rho[i]*np.sum(mj/rhoR*prod_dot)
        dvx[i] = dvix + dvix_visc #- 2*np.sum(mj*p0/(rho[i]*rhoR)*dWxi)
        dvy[i] = dviy + dviy_visc #- 2*np.sum(mj*p0/(rho[i]*rhoR)*dWyi)

        pij_end = P_riemann


@njit(cache=True)
def tvf_shift_csr(x, y, rho, m,
    offsets_neighbour, nbr_j,
    h, box_x, box_y,
    periodic_x, periodic_y,
    p0, c0, cfl_ac, dt):
    n = len(rho)

    a0x = np.zeros(n)
    a0y = np.zeros(n)

    drx = np.zeros(n)
    dry = np.zeros(n)
    drho = np.zeros(n)

    dt_ref = cfl_ac*h/c0

    for i in range(n):

        for k in range(
            offsets_neighbour[i],
            offsets_neighbour[i+1]
        ):

            j = nbr_j[k]

            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if periodic_x:
                dx -= box_x*np.round(dx/box_x)

            if periodic_y:
                dy -= box_y*np.round(dy/box_y)

            r = np.sqrt(dx*dx + dy*dy)

            coeff = kernel_dWdr(r, h)

            gradWx = coeff*dx
            gradWy = coeff*dy

            factor = -2.0*m[j]*p0/(rho[i]*rho[j])

            a0x[i] += factor*gradWx
            a0y[i] += factor*gradWy

    for i in range(n):
        drx[i] = 0.5*dt_ref*dt*a0x[i]
        dry[i] = 0.5*dt_ref*dt*a0y[i]

    for i in range(n):

        accum = 0.0

        for k in range(
            offsets_neighbour[i],
            offsets_neighbour[i+1]
        ):

            j = nbr_j[k]

            dx = x[i] - x[j]
            dy = y[i] - y[j]

            if periodic_x:
                dx -= box_x*np.round(dx/box_x)

            if periodic_y:
                dy -= box_y*np.round(dy/box_y)

            r = np.sqrt(dx*dx + dy*dy)

            coeff = kernel_dWdr(r, h)

            gradWx = coeff*dx
            gradWy = coeff*dy

            delta_vx = drx[i] - drx[j]
            delta_vy = dry[i] - dry[j]

            dot = delta_vx*gradWx + delta_vy*gradWy

            accum += m[j]/rho[j]*dot

        drho[i] = rho[i]*accum
    for i in range(n):

        x[i] += drx[i]
        y[i] += dry[i]
        rho[i] += drho[i]

        if periodic_x:
            x[i] = x[i] % box_x

        if periodic_y:
            y[i] = y[i] % box_y



# ----------------------------------------------------------------------------
# 5.  Time steps
# ----------------------------------------------------------------------------

def norm_2d(vx, vy):
    v = np.sqrt((vx)**2+(vy)**2)
    return v

def dt_advection(pa, prm):
    vmax = np.max(norm_2d(pa.vx, pa.vy))
    candidates = []
    if vmax > 1e-12:
        candidates.append(prm.h / vmax)
    if prm.nu > 0.0:
        candidates.append(prm.h**2 / prm.nu)
    if not candidates:
        candidates.append(prm.h / prm.c0)  
    return prm.cfl_ad * min(candidates)


def dt_acoustic(pa: Particles, prm: Params) -> float:
    vmax = max(norm_2d(pa.vx, pa.vy))
    dt = prm.cfl_ac*prm.h/(prm.c0+vmax)
    return dt


def acoustic_step(pa: Particles, il: InteractionList, prm: Params, dt: float):
    vi_half_x = pa.vx + 0.5*dt*pa.dvx
    vi_half_y = pa.vy + 0.5*dt*pa.dvy

    pa.x = pa.x + dt*vi_half_x
    pa.y = pa.y + dt*vi_half_y

    if prm.mode == "baseline":
        il.build_interaction_list(pa, prm)

    drho_mid = np.zeros_like(pa.rho)
    ax_tmp = np.zeros_like(pa.rho); ay_tmp = np.zeros_like(pa.rho)
    compute_viscous_accel(pa.x, pa.y, vi_half_x, vi_half_y, pa.rho, drho_mid, ax_tmp, ay_tmp,
        pa.m, il.offsets_neighbour, il.nbr_j, il.dWx, il.dWy, il.dWdr,
        prm.rho0, prm.c0, prm.eta, prm.p0, prm.riem_lim)
    
    pa.rho = pa.rho + dt*drho_mid

    drho_unused = np.zeros_like(pa.rho)
    compute_viscous_accel(pa.x, pa.y, vi_half_x, vi_half_y, pa.rho, drho_unused, pa.dvx, pa.dvy,
        pa.m, il.offsets_neighbour, il.nbr_j, il.dWx, il.dWy, il.dWdr,
        prm.rho0, prm.c0, prm.eta, prm.p0, prm.riem_lim)
    
    pa.vx = vi_half_x + 0.5*dt*pa.dvx
    pa.vy = vi_half_y + 0.5*dt*pa.dvy
    if prm.tvf:
        tvf_shift_csr(
            pa.x, pa.y, pa.rho, pa.m,
            il.offsets_neighbour, il.nbr_j,
            prm.h,
            prm.box[0], prm.box[1],
            prm.periodic[0], prm.periodic[1],
            prm.p0,
            prm.c0,
            prm.cfl_ac,
            dt
        )




def run(pa: Particles, prm: Params, il:InteractionList, callback=None):
    t = 0.0
    stats = dict(n_rebuilds=0, n_acoustic=0, t_build=0.0, t_total=0.0)
    t0 = time.perf_counter()
    n_steps = 0
    n_lists = 0

    energy_t = [0.0]
    energy_sim = [kinetic_energy_sim(pa)]
    velocity_error = [tg_error(pa, prm, 0.0)]

    drho0 = np.zeros_like(pa.rho)

    compute_viscous_accel(
        pa.x, pa.y, pa.vx, pa.vy, pa.rho,
        drho0, pa.dvx, pa.dvy, pa.m,
        il.offsets_neighbour, il.nbr_j,
        il.dWx, il.dWy, il.dWdr,
        prm.rho0, prm.c0, prm.eta, prm.p0, prm.riem_lim
    )


    print_every = 0.1
    report_energy(pa, prm, 0.0)     
    next_print = print_every

    if prm.mode == "dual":
        # compute_viscous_accel
        while t < prm.t_end:
            t_ac = 0

            if prm.use_reinit and n_lists > 0:
                reinit_density(
                    pa.rho,
                    il.offsets_neighbour,
                    il.W,
                    pa.sumW0,
                    prm.rho0,
                    prm.free_surface
                )

            drho_tmp = np.zeros_like(pa.rho)

            compute_viscous_accel(
                pa.x, pa.y, pa.vx, pa.vy, pa.rho,
                drho_tmp, pa.dvx, pa.dvy, pa.m,
                il.offsets_neighbour, il.nbr_j,
                il.dWx, il.dWy, il.dWdr,
                prm.rho0, prm.c0, prm.eta, prm.p0, prm.riem_lim
            )

            dt_ad = dt_advection(pa, prm)
            n_lists += 1


            while t_ac < dt_ad:
                dt_ac = dt_acoustic(pa, prm)
                acoustic_step(pa, il, prm, dt_ac)
                t_ac = t_ac + dt_ac
                t += dt_ac
                n_steps += 1
                energy_t.append(t)
                energy_sim.append(kinetic_energy_sim(pa))
                velocity_error.append(
                    tg_error(pa, prm, t)
                )
                if t >= next_print:
                    report_energy(pa, prm, t)
                    next_print += print_every

            il.build_interaction_list(pa, prm)

    elif prm.mode == "baseline":
        while t < prm.t_end:
            n_lists += 1
            if prm.use_reinit and n_lists > 0:
                reinit_density(pa.rho, il.offsets_neighbour, il.W, pa.sumW0, prm.rho0, prm.free_surface)                
            dt_ac = dt_acoustic(pa, prm)


            Ek_before = kinetic_energy_sim(pa)
            acoustic_step(pa, il, prm, dt_ac)

            Ek_after = kinetic_energy_sim(pa)

            power = np.sum(
                pa.m * (pa.vx*pa.dvx + pa.vy*pa.dvy)
            )

            t += dt_ac
            n_steps += 1

            energy_t.append(t)
            energy_sim.append(kinetic_energy_sim(pa))
            velocity_error.append(
                tg_error(pa, prm, t)
            )

            if n_steps % 10 == 0:
                print(
                    f"t={t:.3f} | "
                    f"power={power:.6e} | "
                    f"dEk/dt={(Ek_after-Ek_before)/dt_ac:.6e} | "
                    f"rho=[{pa.rho.min():.4f}, {pa.rho.max():.4f}]"
                )

            if t >= next_print:
                report_energy(pa, prm, t)
                next_print += print_every

    else:
        raise NotImplementedError

    # tg_error(pa, prm, t)
    stats["t_total"] = time.perf_counter() - t0
    stats["n_acoustic"] = n_steps
    stats["n_rebuilds"] = n_lists
    stats["energy_t"] = np.array(energy_t)
    stats["energy_sim"] = np.array(energy_sim)
    stats["velocity_error"] = np.array(velocity_error)


    return stats, t


# ----------------------------------------------------------------------------
# 6. Test case
# ----------------------------------------------------------------------------
def setup_taylor_green(n_side: int, mode_taylor: str, Re: float = 100.0, U: float = 1.0, L: float = 1.0):
    dL = L/n_side
    prm = Params(
        dp=dL,
        periodic = (True, True),
        box = (L, L),
        c0 = 10.0*U,
        nu = U*L/Re,
        riem_lim = 3.0,
        use_reinit = True,
        tvf = True,
        mode = mode_taylor,
        t_end = 1.0
    )
    prm.finalize()

    pa = Particles(n=n_side*n_side)

    nx = int(prm.box[0] / dL)
    ny = int(prm.box[1] / dL)

    for i in range(pa.n):
        ix = i % nx
        iy = i // nx

        pa.x[i] = ((ix+0.5)*dL)
        pa.y[i] = ((iy+0.5)*dL)

    k = 2*np.pi/L
    pa.m[:] = prm.rho0*dL*dL
    pa.rho[:] = prm.rho0
    pa.vx = -U*np.cos(k*pa.x)*np.sin(k*pa.y)
    pa.vy = U*np.cos(k*pa.y)*np.sin(k*pa.x)
    pa.p = eos(pa.rho, prm.rho0, prm.c0)

    # setup_taylor_green: tras definir pa.vx, pa.vy
    pa.p   = -0.25*prm.rho0*U**2*(np.cos(2*k*pa.x) + np.cos(2*k*pa.y))
    pa.rho = prm.rho0 + pa.p/prm.c0**2

    l_cell_taylor_green = dL*3
    skin_size = 0.0

    ncell = int(np.floor(prm.box[0]/prm.cutoff))
    assert ncell >= 3, "aumenta n_side: hacen falta >= 3 celdas por direccion"
    il = InteractionList(
        skin_depth=0.0, R_list=prm.cutoff,
        l_cell=prm.box[0]/ncell, nx=ncell, ny=ncell,
    )
    il.build_interaction_list(pa, prm)

    for i in range(pa.n):
        pa.sumW0[i] = np.sum(il.W[il.offsets_neighbour[i]:il.offsets_neighbour[i+1]])

    return pa, prm, il
    



# ----------------------------------------------------------------------------
# 7. Error and main
# ----------------------------------------------------------------------------
def tg_error(pa: Particles, prm: Params, t: float, U: float = 1.0, L: float = 1.0, Re: float = 100.0) -> float:
    """Error L2 de la velocidad frente a la solucion analitica de Taylor-Green."""
    # TODO
    k = 2*np.pi/L
    vx = -U*np.cos(k*pa.x)*np.sin(k*pa.y)*np.exp(-8*np.pi**2/Re*t)
    vy = U*np.cos(k*pa.y)*np.sin(k*pa.x)*np.exp(-8*np.pi**2/Re*t)
    error = np.sqrt(
        np.mean((pa.vx-vx)**2 + (pa.vy-vy)**2)
    ) / np.sqrt(
        np.mean(vx**2 + vy**2))
    return error

def kinetic_energy_sim(pa):
    return 0.5*np.sum(pa.m*(pa.vx**2 + pa.vy**2))

def kinetic_energy_theory(t, prm, U=1.0, L=1.0):
    k = 2*np.pi/L
    return 0.25*prm.rho0*U**2*L**2*np.exp(-4*prm.nu*k**2*t)

def report_energy(pa, prm, t, U=1.0, L=1.0):
    ek_sim = kinetic_energy_sim(pa)
    ek_th = kinetic_energy_theory(t, prm, U, L)
    print(f"t={t:6.3f} | Ek_sim={ek_sim:.6f} | Ek_teo={ek_th:.6f} | sim/teo={ek_sim/ek_th:.4f}")
    print(f"   rho in [{pa.rho.min():.4f}, {pa.rho.max():.4f}]  |p|max={np.abs(eos(pa.rho,prm.rho0,prm.c0)).max():.3f}")
    print(f"   mean rho={pa.rho.mean():.4f}  sum(m/rho)={np.sum(pa.m/pa.rho):.4f} (debe ser 1.0)")



def save_energy_velocity_csv(stats, prm, method, U=1.0, L=1.0):

    t = stats["energy_t"]
    Ek_sim = stats["energy_sim"]
    error_v = stats["velocity_error"]

    Ek_teo = kinetic_energy_theory(t, prm, U, L)
    ratio = Ek_sim / Ek_teo

    data = np.column_stack((
        t,
        Ek_sim,
        Ek_teo,
        ratio,
        error_v
    ))

    os.makedirs("results", exist_ok=True)

    filename = f"results/energy_velocity_{method}.csv"

    np.savetxt(
        filename,
        data,
        delimiter=",",
        header="time,Ek_sim,Ek_theory,Ek_ratio,velocity_error_L2",
        comments="",
        fmt="%.10e"
    )

    print(f"CSV stored: {filename}") 

def plot_energy_from_csv(results_dir="results"):

    data_dual = np.loadtxt(
        os.path.join(results_dir, "energy_velocity_dual.csv"),
        delimiter=",",
        skiprows=1,
        ndmin=2
    )

    data_base = np.loadtxt(
        os.path.join(results_dir, "energy_velocity_baseline.csv"),
        delimiter=",",
        skiprows=1,
        ndmin=2
    )

    t_dual = data_dual[:, 0]
    Ek_dual = data_dual[:, 1]
    Ek_teo = data_dual[:, 2]

    t_base = data_base[:, 0]
    Ek_base = data_base[:, 1]

    plt.figure(figsize=(9, 6))

    plt.semilogy(
        t_dual,
        Ek_teo,
        label="Theoretical",
        linewidth=2
    )

    plt.semilogy(
        t_dual,
        Ek_dual,
        label="Dual",
        linewidth=1.5
    )

    plt.semilogy(
        t_base,
        Ek_base,
        label="Classic",
        linewidth=1.5
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Kinetic Energy (J)")
    plt.title("Taylor-Green: Kinetic Energy comparison")

    plt.ylim(bottom=1e-4)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig("kinetic_energy_comparison_from_csv.png", dpi=150)
    plt.show()

def main():

    U=1.0
    L=1.0
    pa_dual, prm_dual, il_dual = setup_taylor_green(n_side = 50, mode_taylor = "dual", Re = 100)
    stats_dual, t_dual = run(pa_dual, prm_dual, il_dual)
    print(stats_dual)

    error_dual = tg_error(pa_dual, prm_dual, t_dual)
    print(error_dual)


    save_energy_velocity_csv(
        stats_dual, prm_dual, "dual", U, L
    )

    pa_base, prm_base, il_base = setup_taylor_green(n_side = 50, mode_taylor = "baseline", Re = 100)
    prm_base.use_reinit = False
    stats_base, t_base = run(pa_base, prm_base, il_base)
    print(stats_base)
    save_energy_velocity_csv(
        stats_base, prm_base, "baseline", U, L
    )
    error_base = tg_error(pa_base, prm_base, t_base)
    print(error_base)

if __name__ == "__main__":
    main()
    #plot_energy_from_csv(results_dir="results_n50_re100")
