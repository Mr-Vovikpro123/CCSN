import numpy as np
import math
from numba import prange, njit

from lane_emden import lane_emden
from sedov_taylor import sedov_taylor

POLYTROPIC_INDEX = 3
GAMMA = (POLYTROPIC_INDEX + 1) / POLYTROPIC_INDEX
CFL = 0.9
G_CONST = 6.67e-11

iterations = 500000
frame_duty_cycle = 400

#RHO, RHO_V, E - physical + ghost cells; R, VOL, G_A, M - only physical
RHO, RHO_V, E, R, VOL, DX = lane_emden()
#RHO, RHO_V, E, R, VOL, DX = sedov_taylor()

N = len(RHO)

wave_speeds = np.zeros(N-3, dtype=np.float64)
F_HLLC = np.zeros((N-3, 3), dtype=np.float64)

R_half_step_sq = (R + DX / 2) ** 2

RHO_cell_left = np.zeros(N, dtype=np.float64)
RHO_V_cell_left  = np.zeros(N, dtype=np.float64)
E_cell_left = np.zeros(N, dtype=np.float64)
RHO_cell_right = np.zeros(N, dtype=np.float64)
RHO_V_cell_right = np.zeros(N, dtype=np.float64)
E_cell_right = np.zeros(N, dtype=np.float64)
RHO_cell_left_evolved = np.zeros(N, dtype=np.float64)
RHO_V_cell_left_evolved  = np.zeros(N, dtype=np.float64)
E_cell_left_evolved = np.zeros(N, dtype=np.float64)
RHO_cell_right_evolved = np.zeros(N, dtype=np.float64)
RHO_v_cell_right_evolved = np.zeros(N, dtype=np.float64)
E_cell_right_evolved = np.zeros(N, dtype=np.float64)
RHO_intermediate  = np.zeros(N, dtype=np.float64)
RHO_V_intermediate  = np.zeros(N, dtype=np.float64)
E_intermediate = np.zeros(N, dtype=np.float64)

M = np.zeros(N-4, dtype=np.float64)
G_A = np.zeros(N-4, dtype=np.float64)

frames = iterations // frame_duty_cycle + 1
RHO_animation = np.zeros((frames, N-4), dtype=np.float64)
RHO_animation[0] = RHO[2:-2]
TIMELINE = np.zeros(frames, dtype=np.float64)
DENSITY_FLOOR = 1e-12
PRESSURE_FLOOR = 0.002
N_DAMP = 100
SIGMA = np.linspace(0, 1, N_DAMP) ** 2


@njit
def calculate_flux(rho, rho_v, e, gamma):
    return (
        rho_v,
        (rho_v ** 2) / rho + calculate_p(rho, rho_v, e, gamma),
        (e + calculate_p(rho, rho_v, e, gamma)) * (rho_v / rho)
    )


@njit(parallel=True)
def enforce_floors(rho, rho_v, e, gamma, n):
    for i in prange(n):
        if rho[i] < DENSITY_FLOOR:
            rho[i] = DENSITY_FLOOR
        p = calculate_p(rho[i], rho_v[i], e[i], gamma)
        if p < PRESSURE_FLOOR:
            p = PRESSURE_FLOOR
        e[i] = p / (gamma - 1) + 0.5 * rho_v[i] ** 2 / rho[i]



@njit
def calculate_p(rho, rho_v, e, gamma):
    return (gamma - 1) * (e - 0.5 * rho_v ** 2 / rho)


@njit
def hllc_cell(rho_L, rho_R, rho_v_L, rho_v_R, e_L, e_R, gamma):
    v_L = rho_v_L / rho_L
    v_R = rho_v_R / rho_R
    p_L = calculate_p(rho_L, rho_v_L, e_L, gamma)
    p_R = calculate_p(rho_R, rho_v_R, e_R, gamma)

    a_L = math.sqrt(gamma * p_L / rho_L)
    a_R = math.sqrt(gamma * p_R / rho_R)

    p_star = 0.5 * (p_L + p_R) - 0.5 * (v_R - v_L) * (0.5 * (rho_L + rho_R)) * (0.5 * (a_L + a_R))

    if p_star <= p_L:
        q_L = 1
    else:
        q_L = math.sqrt(1 + ((gamma + 1)/(2 * gamma)) * (p_star / p_L - 1))

    if p_star <= p_R:
        q_R = 1
    else:
        q_R = math.sqrt(1 + ((gamma + 1)/(2 * gamma)) * (p_star / p_R - 1))

    S_L = v_L - a_L * q_L
    S_R = v_R + a_R * q_R
    S_star = (p_R - p_L + rho_L * v_L * (S_L - v_L) - rho_R * v_R * (S_R - v_R)) / (rho_L * (S_L - v_L) - rho_R * (S_R - v_R))

    rho_star_L = rho_L * (S_L - v_L) / (S_L - S_star)
    rho_star_R = rho_R * (S_R - v_R) / (S_R - S_star)

    #calculate f_hllc with different conditions
    if 0 <= S_L:
        #F_L
        return (
            rho_v_L,
            rho_L * v_L ** 2 + p_L,
            (e_L + p_L) * v_L
        )

    elif S_L <= 0 <= S_star:
        #F_L + S_L * (UsL - U_L)
        return (
            rho_v_L + S_L * (rho_star_L - rho_L),
            (rho_L * v_L ** 2 + p_L) + S_L * (rho_star_L * S_star - rho_v_L),
            ((e_L + p_L) * v_L) + S_L * (
                (rho_star_L * (e_L / rho_L + (S_star - v_L) * (S_star + (p_L / (rho_L * (S_L - v_L)))))) - e_L)
        )

    elif S_star <= 0 <= S_R:
        #F_R + S_R * (UsR - U_R)
        return (
            rho_v_R + S_R * (rho_star_R - rho_R),
            (rho_R * v_R ** 2 + p_R) + S_R * (rho_star_R * S_star - rho_v_R),
            ((e_R + p_R) * v_R) + S_R * (
                (rho_star_R * (e_R / rho_R + (S_star - v_R) * (S_star + (p_R / (rho_R * (S_R - v_R)))))) - e_R)
        )

    else:
        #F_R
        return (
            rho_v_R,
            rho_R * v_R ** 2 + p_R,
            (e_R + p_R) * v_R
        )


@njit(parallel=True)
def hllc_sweep(rho_boundary_left, rho_boundary_right,
               rho_v_boundary_left, rho_v_boundary_right,
               e_boundary_left, e_boundary_right,
               gamma, F_HLLC):
    for i in prange(N-3):
        F_HLLC[i] = hllc_cell(rho_boundary_left[i], rho_boundary_right[i], rho_v_boundary_left[i], rho_v_boundary_right[i], e_boundary_left[i], e_boundary_right[i], gamma)


@njit
def van_leer_limiter(d_minus, d_plus, epsilon=1e-17):
    r = d_minus / (d_plus + epsilon)
    if r <= 0:
        return 0
    else:
        return (2 * r) / (1 + r)


@njit(parallel=True)
def muscl_plm(rho, rho_v, e,
              rho_cell_left, rho_v_cell_left, e_cell_left, rho_cell_right, rho_v_cell_right, e_cell_right,
              n):

    for i in prange(1, n - 1):
        d_rho = 0.5 * (rho[i+1] - rho[i]) * van_leer_limiter(
            d_minus=(rho[i] - rho[i-1]),
            d_plus=(rho[i+1] - rho[i]))
        d_rho_v = 0.5 * (rho_v[i+1] - rho_v[i]) * van_leer_limiter(
            d_minus=(rho_v[i] - rho_v[i-1]),
            d_plus=(rho_v[i+1] - rho_v[i]))
        d_e = 0.5 * (e[i+1] - e[i]) * van_leer_limiter(
            d_minus=(e[i] - e[i-1]),
            d_plus=(e[i+1] - e[i]))

        rho_cell_right[i] = rho[i] + d_rho
        rho_cell_left[i] = rho[i] - d_rho
        rho_v_cell_right[i] = rho_v[i] + d_rho_v
        rho_v_cell_left[i] = rho_v[i] - d_rho_v
        e_cell_right[i] = e[i] + d_e
        e_cell_left[i] = e[i] - d_e


@njit(parallel=True)
def muscl_hancock(rho_cell_left, rho_v_cell_left, e_cell_left, rho_cell_right, rho_v_cell_right, e_cell_right,
              rho_cell_left_evolved, rho_v_cell_left_evolved, e_cell_left_evolved,
              rho_cell_right_evolved, rho_v_cell_right_evolved, e_cell_right_evolved, dt, dx, gamma):

    evolution_coefficient = 0.5 * (dt / dx)
    for i in prange(1, N-1):
        f_left = calculate_flux(rho_cell_left[i], rho_v_cell_left[i], e_cell_left[i], gamma)
        f_right = calculate_flux(rho_cell_right[i], rho_v_cell_right[i], e_cell_right[i], gamma)

        rho_cell_left_evolved[i] = rho_cell_left[i] + evolution_coefficient * (f_left[0] - f_right[0])
        rho_cell_right_evolved[i] = rho_cell_right[i] + evolution_coefficient * (f_left[0] - f_right[0])
        rho_v_cell_left_evolved[i] = rho_v_cell_left[i] + evolution_coefficient * (f_left[1] - f_right[1])
        rho_v_cell_right_evolved[i] = rho_v_cell_right[i] + evolution_coefficient * (f_left[1] - f_right[1])
        e_cell_left_evolved[i] = e_cell_left[i] + evolution_coefficient * (f_left[2] - f_right[2])
        e_cell_right_evolved[i] = e_cell_right[i] + evolution_coefficient * (f_left[2] - f_right[2])


@njit
def calculate_max_s(rho, rho_v, e, gamma):
    max_speed = 0
    for j in range(N):
        #  S = |u| + a
        s_speed = abs(rho_v[j] / rho[j]) + math.sqrt(gamma * calculate_p(rho[j], rho_v[j], e[j], gamma) / rho[j])
        if max_speed < s_speed:
            max_speed = s_speed
    return max_speed


@njit(parallel=True)
def calculate_g(rho, m, g, r_half_step_sq, vol, n, G):
    m[0] = rho[2] * vol[0]
    for i in range(1, n - 4):
        m[i] = rho[i+2] * vol[i] + m[i-1]

    g[0] = 0.5 * G * m[0] / r_half_step_sq[0]
    for i in prange(1, n - 4):
        g[i] = 0.5 * G * (m[i] / r_half_step_sq[i] + m[i-1] / r_half_step_sq[i-1])


@njit
def solve_source_term(rho, rho_v, e, rho_initial, rho_v_initial, e_initial, g, r, gamma, dt):
    return (
            rho_initial + dt * (-2 * rho_v / r),
            rho_v_initial + dt * (-2 * rho_v ** 2 / (r * rho) - rho * g),
            e_initial + dt * (-2 * rho_v * (e + calculate_p(rho, rho_v, e, gamma)) / (r * rho) - rho_v * g)
    )


@njit(parallel=True)
def source_term_star(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, m, r, r_half_step_sq, g, vol, n, gamma, G, dt):

    calculate_g(rho, m, g, r_half_step_sq, vol, n, G)

    for i in prange(2, n - 2):
        rho_intermediate[i], rho_v_intermediate[i], e_intermediate[i] = solve_source_term(rho[i], rho_v[i], e[i],
                                                                                          rho[i], rho_v[i], e[i], g[i-2], r[i-2], gamma, dt/4)

    calculate_g(rho_intermediate, m, g, r_half_step_sq, vol, n, G)

    for i in prange(2, n - 2):
        rho[i], rho_v[i], e[i] = solve_source_term(rho_intermediate[i], rho_v_intermediate[i], e_intermediate[i],
                                                   rho[i], rho_v[i], e[i], g[i-2], r[i-2], gamma, dt/2)

    reflective_center(rho, rho_v, e)
    transmissive_surface(rho, rho_v, e)


@njit(parallel=True)
def source_term_sphere(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, r, n, gamma, dt):
    for i in prange(2, n - 2):
        rho_intermediate[i] = rho[i] + (dt / 4) * (-2 * rho_v[i] / r[i-2])
        rho_v_intermediate[i] = rho_v[i] + (dt / 4) * (-2 * rho_v[i] ** 2 / (r[i-2] * rho[i]))
        e_intermediate[i] = e[i] + (dt / 4) * (-2 * rho_v[i] * (e[i] + calculate_p(rho[i], rho_v[i], e[i], gamma)) / (r[i-2] * rho[i]))

    for i in prange(2, n - 2):
        rho[i] = rho[i] + (dt / 2) * (-2 * rho_v_intermediate[i] / r[i-2])
        rho_v[i] = rho_v[i] + (dt / 2) * (-2 * rho_v_intermediate[i] ** 2 / (r[i-2] * rho_intermediate[i]))
        e[i] = (e[i] + (dt / 2) *
                (-2 * rho_v_intermediate[i] * (e_intermediate[i] + calculate_p(rho_intermediate[i], rho_v_intermediate[i], e_intermediate[i], gamma)) / (r[i-2] * rho_intermediate[i])))

    reflective_center(rho, rho_v, e)
    transmissive_surface(rho, rho_v, e)


@njit
def transmissive_center(rho, rho_v, e):
    rho[0] = rho[3]
    rho[1] = rho[2]
    rho_v[0] = rho_v[3]
    rho_v[1] = rho_v[2]
    e[0] = e[3]
    e[1] = e[2]


@njit
def reflective_center(rho, rho_v, e):
    rho[0] = rho[3]
    rho[1] = rho[2]
    rho_v[0] = -rho_v[3]
    rho_v[1] = -rho_v[2]
    e[0] = e[3]
    e[1] = e[2]


@njit
def transmissive_surface(rho, rho_v, e):
    rho[-1] = rho[-4]
    rho[-2] = rho[-3]
    rho_v[-1] = rho_v[-4]
    rho_v[-2] = rho_v[-3]
    e[-1] = e[-4]
    e[-2] = e[-3]

@njit(parallel=True)
def damp_surface(rho, rho_v, sigma, n_damp, n, dt):
    start = n - n_damp - 2
    for i in prange(start, n-2):
        idx = i - start
        rho_v[i] = rho_v[i] * (1 - 0.1 * sigma[idx] * dt)
        rho[i] = rho[i] + sigma[idx] * (DENSITY_FLOOR - rho[i]) * dt

@njit(parallel=True)
def solve(
        rho, rho_v, e,
        rho_cell_left, rho_v_cell_left, e_cell_left, rho_cell_right, rho_v_cell_right, e_cell_right,
        rho_cell_left_evolved, rho_v_cell_left_evolved, e_cell_left_evolved,
        rho_cell_right_evolved, rho_v_cell_right_evolved, e_cell_right_evolved,
        rho_intermediate, rho_v_intermediate, e_intermediate, m, r, g, vol,
        fluxes_hllc, rho_animation, timeline, sigma, r_half_step_sq,
        n_iterations, gamma, n, n_damp, cfl, dx, frame_dc, G
):
    t = 0
    for it in range(n_iterations):
        if it % max(1, n_iterations // 100) == 0:
            percentage = 100 * it / n_iterations
            print(percentage)

        dt_local = cfl * dx / calculate_max_s(rho, rho_v, e, gamma)
        source_term_star(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, m, r, r_half_step_sq, g, vol, n, gamma, G, dt_local)
        #source_term_sphere(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, r, n, gamma, dt_local)
        enforce_floors(rho, rho_v, e, gamma, n)


        muscl_plm(
            rho, rho_v, e,
            rho_cell_left, rho_v_cell_left, e_cell_left, rho_cell_right, rho_v_cell_right, e_cell_right, n
        )

        muscl_hancock(
            rho_cell_left, rho_v_cell_left, e_cell_left, rho_cell_right, rho_v_cell_right, e_cell_right,
            rho_cell_left_evolved, rho_v_cell_left_evolved, e_cell_left_evolved,
            rho_cell_right_evolved, rho_v_cell_right_evolved, e_cell_right_evolved,
            dt_local, dx, gamma
        )

        enforce_floors(rho_cell_left_evolved, rho_v_cell_left_evolved, e_cell_left_evolved, gamma, n)
        enforce_floors(rho_cell_right_evolved, rho_v_cell_right_evolved, e_cell_right_evolved, gamma, n)

        hllc_sweep(
            rho_boundary_left=rho_cell_right_evolved[1:-2],
            rho_boundary_right=rho_cell_left_evolved[2:-1],
            rho_v_boundary_left=rho_v_cell_right_evolved[1:-2],
            rho_v_boundary_right=rho_v_cell_left_evolved[2:-1],
            e_boundary_left=e_cell_right_evolved[1:-2],
            e_boundary_right=e_cell_left_evolved[2:-1],
            gamma=gamma,
            F_HLLC=fluxes_hllc,
        )

        dt_dx = dt_local / dx
        for i in prange(2, N-2):
            rho[i] += dt_dx * (fluxes_hllc[i-2][0] - fluxes_hllc[i-1][0])
            rho_v[i] += dt_dx * (fluxes_hllc[i-2][1] - fluxes_hllc[i-1][1])
            e[i] += dt_dx * (fluxes_hllc[i-2][2] - fluxes_hllc[i-1][2])

        reflective_center(rho, rho_v, e)
        transmissive_surface(rho, rho_v, e)

        source_term_star(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, m, r, r_half_step_sq, g, vol, n, gamma, G, dt_local)

        #source_term_sphere(rho, rho_v, e, rho_intermediate, rho_v_intermediate, e_intermediate, r, n, gamma, dt_local)

        damp_surface(rho, rho_v, sigma, n_damp, n, dt_local)

        enforce_floors(rho, rho_v, e, gamma, n)

        t += dt_local
        if it % frame_dc == 0:
            f_n = it // frame_dc
            timeline[f_n+1] = t
            for i in prange(n-4):
                rho_animation[f_n+1, i] = rho[i+2]

solve(
        RHO, RHO_V, E,
        RHO_cell_left, RHO_V_cell_left, E_cell_left, RHO_cell_right, RHO_V_cell_right, E_cell_right,
        RHO_cell_left_evolved, RHO_V_cell_left_evolved, E_cell_left_evolved,
        RHO_cell_right_evolved, RHO_v_cell_right_evolved, E_cell_right_evolved,
        RHO_intermediate, RHO_V_intermediate, E_intermediate, M, R, G_A, VOL,
        F_HLLC, RHO_animation, TIMELINE, SIGMA, R_half_step_sq,
        iterations, GAMMA, N, N_DAMP, CFL, DX, frame_duty_cycle, G_CONST
)


np.savez(file="data_test.npz",
         density_animation=RHO_animation,
         timeline=TIMELINE,
         radius=R)
