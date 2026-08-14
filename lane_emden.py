import numpy as np
import math

central_steps = 1
step_size = 10 * 10 ** -4
ro_central = 1.6e5
R = 1 * 6.96e8
n = 3
gamma_0 = (n + 1) / n
atmosphere_radius_ratio = 0.4
density_floor = 1e-12
pressure_floor = 0.01
energy_floor = 1e8
G = 6.67e-11

def rhs(theta0, v0, ksi0):
    return (
        v0,
        -(theta0**n) - 2*v0/ksi0
    )

def lane_emden():
    ksi = [step_size / 2]
    theta = [(1 - (1 / 6) * (ksi[0] ** 2) + (n / 120) * (ksi[0] ** 4) - n * ((8 * n - 5) / 15120) * (ksi[0] ** 6))]
    d_theta = [((theta[0] - 1) / (ksi[0] - 0))]

    for i in range(1, central_steps + 1):
        ksi.append(step_size + ksi[i - 1])
        theta.append(1 - (1 / 6) * (ksi[i] ** 2) + (n / 120) * (ksi[i] ** 4) - n * ((8 * n - 5) / 15120) * (ksi[i] ** 6))
        d_theta.append((theta[i] - theta[i - 1]) / (ksi[i] - ksi[i - 1]))

    j = central_steps
    while theta[j].real > 0:
        j += 1
        ksi.append(step_size + ksi[j - 1])
        h = ksi[j] - ksi[j - 1]

        th = theta[j - 1]
        vv = d_theta[j - 1]
        x = ksi[j - 1]

        k1_th, k1_v = rhs(th, vv, x)

        k2_th, k2_v = rhs(
            th + h * k1_th / 2,
            vv + h * k1_v / 2,
            x + h / 2
        )

        k3_th, k3_v = rhs(
            th + h * k2_th / 2,
            vv + h * k2_v / 2,
            x + h / 2
        )

        k4_th, k4_v = rhs(
            th + h * k3_th,
            vv + h * k3_v,
            x + h
        )

        theta.append(th + h * (k1_th + 2 * k2_th + 2 * k3_th + k4_th) / 6)
        d_theta.append(vv + h * (k1_v + 2 * k2_v + 2 * k3_v + k4_v) / 6)


    theta[-1] = theta[-1].real

    ksi[-1] = (theta[-2] / (theta[-2] - theta[-1])) * step_size + ksi[-2]
    theta[-1] = 0
    d_theta[-1] = (theta[-1] - theta[-2]) / (ksi[-1] - ksi[-2])

    alpha = R / ksi[-1]
    K = ((4 * math.pi * G * alpha ** 2) / (n+1)) * ro_central ** ((n - 1) / n)

    M = 4 * math.pi * (alpha ** 3) * ro_central * (ksi[-1] ** 2) * (-d_theta[-1])

    dr_0 = step_size * alpha
    radius = np.array(ksi) * alpha
    n_additional = int(atmosphere_radius_ratio * len(radius))
    radius = np.append(radius, np.cumsum(np.ones(n_additional) * dr_0) + radius[-1])

    density = np.zeros(len(ksi) + 2)
    density[2:] = ro_central * np.array(theta) ** n
    density[0] = density[3]
    density[1] = density[2]
    density = np.append(density, np.ones(n_additional + 2) * density_floor)
    density[(len(ksi)-50+2):-2] = (density[(len(ksi)-50+2)] ** (gamma_0 - 1) + ((gamma_0 - 1) / (gamma_0 * K)) * G * M * (1 / radius[(len(ksi)-50):] - 1 / radius[(len(ksi)-50)])) ** n
    density[density < density_floor] = density_floor

   # m = 50
   # k = 10
   # x = (density[(len(ksi) - k)] / density_floor) ** (1/m)
   # density[(len(ksi) - k):(len(ksi) + m - k)] = density_floor * np.flip((np.ones(m) * x) ** np.arange(1, m+1))


    pressure = K * density ** ((n + 1) / n)
    #pressure[pressure < pressure_floor] = pressure_floor

    #pressure[(-n_additional - 32 - 2):-2] += np.flip(np.cumsum(np.flip(dr_0 * (G * M / (radius[(-n_additional - 32):] ** 2)) * density[(-n_additional - 32 - 2):-2])))

    energy = pressure / (gamma_0 - 1)
   # energy[energy < energy_floor] = energy_floor
    momentum = np.zeros(len(density))

    #volumes = (4 * np.pi * (radius ** 2) * dr_0 * (1 + (dr_0 ** 2) / (12 * radius ** 2)))
  #  volumes = np.zeros(len(radius))
  #  volumes[0] = (4/3) * np.pi * radius[0] ** 3
  #  for i in range(1, len(radius)):
  #      volumes[i] = (4/3) * np.pi * (radius[i] ** 3 - radius[i-1] ** 3)
    volumes = (4 * np.pi * (radius ** 2) * dr_0 * (1 + (dr_0 ** 2) / (12 * radius ** 2)))

    return density, momentum, energy, radius, volumes, dr_0