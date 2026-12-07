import numpy as np
from scipy.special import ellipk, ellipe
from scipy import signal

def field3D3_single(x, y, z, a: float, i: float, n: float = 250,
                    x0=0.0, y0=0.0, z0=0.0, sidex=False, sidey=False):
    """
    Computes the magnetic field (Bx, By, Bz) at (x, y, z) produced by a single coil
    using complete elliptic integrals. Accepts NumPy arrays (vectorized).

    Parameters:
        x, y, z : float or array_like, evaluation coordinates (m)
        a : float, coil radius (m)
        i : float, coil current (A)
        n : float, number of turns (default: 250)
        x0, y0, z0 : float, center coordinates of the coil (default: 0.0)
        sidex : bool, if True aligns the coil axis along X (default: False)
        sidey : bool, if True aligns the coil axis along Y; otherwise aligns along Z (default: False)

    Returns:
        Bx, By, Bz : ndarrays of the magnetic field components (T)
    """
    mu_0_const = 1e-7
    eps = 1e-10
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if sidex:
        r = np.maximum(eps,np.sqrt((y - y0)**2 + (z - z0)**2))
        theta = np.arctan2(z - z0, y - y0)
        m_2 = (4 * a * r) / (a**2 + (x - x0)**2 + r**2 + 2 * a * r)
        const_2z = n * mu_0_const * i * (x - x0) * np.sqrt(np.clip(m_2 / (a * r**3), 0, None))
        const_2r = n * mu_0_const * i * np.sqrt(np.clip(m_2 / (a * r**3), 0, None))
        E_2, K_2 = ellipe(m_2), ellipk(m_2)

        Br = const_2r * (((a * m_2) / (2 - 2 * m_2)) * E_2 + r * K_2 - ((2 - m_2) / (2 - 2 * m_2)) * r * E_2)
        Bz = const_2z * (((2 - m_2) / (2 - 2 * m_2)) * E_2 - K_2)

        Bx = Br
        By = Bz * np.cos(theta)
        Bz = Bz * np.sin(theta)

    elif sidey:
        r = np.maximum(eps,np.sqrt((x - x0)**2 + (z - z0)**2))
        theta = np.arctan2(z - z0, x - x0)
        m_2 = (4 * a * r) / (a**2 + (y - y0)**2 + r**2 + 2 * a * r)
        const_2z = n * mu_0_const * i * (y - y0) * np.sqrt(np.clip(m_2 / (a * r**3), 0, None))
        const_2r = n * mu_0_const * i * np.sqrt(np.clip(m_2 / (a * r**3), 0, None))
        E_2, K_2 = ellipe(m_2), ellipk(m_2)

        Br = const_2r * (((a * m_2) / (2 - 2 * m_2)) * E_2 + r * K_2 - ((2 - m_2) / (2 - 2 * m_2)) * r * E_2)
        Bz = const_2z * (((2 - m_2) / (2 - 2 * m_2)) * E_2 - K_2)

        Bx = Bz * np.cos(theta)
        By = Br
        Bz = Bz * np.sin(theta)

    else:
        r = np.maximum(eps,np.sqrt((x - x0)**2 + (y - y0)**2))
        theta = np.arctan2(y - y0, x - x0)
        m = (4 * a * r) / (a**2 + (z - z0)**2 + r**2 + 2 * a * r)
        constz = n * mu_0_const * i * np.sqrt(np.clip(m / (a * r**3), 0, None))
        constr = n * mu_0_const * i * (z - z0) * np.sqrt(np.clip(m / (a * r**3), 0, None))
        E, K = ellipe(m), ellipk(m)

        Br = constr * (((2 - m) / (2 - 2 * m)) * E - K)
        Bz = constz * (((a * m) / (2 - 2 * m)) * E + r * K - ((2 - m) / (2 - 2 * m)) * r * E)

        Bx = Br * np.cos(theta)
        By = Br * np.sin(theta)

    return Bx, By, Bz


def field_total3D(x, y, z, coil_defs, derivatives=False, d=1e-7):
    """
    Computes the total magnetic field (Bx, By, Bz) produced by multiple coils.
    Accepts 3D arrays of x, y, z (e.g., generated using np.meshgrid).

    Parameters
    ----------
    x, y, z : 3D arrays (same shape)
        Spatial coordinates where the field is evaluated.
    coil_defs : list of dict
        List of dictionaries defining each coil's geometry and parameters.
    currents : list or array-like
        Electric currents (one value per coil).
    derivatives : bool, optional
        If True, computes the spatial gradients of the field magnitude.
    d : float, optional
        Step size for finite differences (used if derivatives=True).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)


    Bx_total = np.zeros_like(x, dtype=float)
    By_total = np.zeros_like(x, dtype=float)
    Bz_total = np.zeros_like(x, dtype=float)


    for coil in coil_defs:
        a = coil["a"]
        i = coil["current"]
        kwargs = coil.get("kwargs", {})
        Bx, By, Bz = field3D3_single(x, y, z, a, i, **kwargs)
        Bx_total += Bx
        By_total += By
        Bz_total += Bz


    Bmod_total = np.sqrt(Bx_total**2 + By_total**2 + Bz_total**2)

    if not derivatives:
        return Bx_total, By_total, Bz_total, Bmod_total



    dBmod_dx = (field_total3D(x + d, y, z, coil_defs)[3] -
                field_total3D(x - d, y, z, coil_defs)[3]) / (2 * d)
    dBmod_dy = (field_total3D(x, y + d, z, coil_defs)[3] -
                field_total3D(x, y - d, z, coil_defs)[3]) / (2 * d)
    dBmod_dz = (field_total3D(x, y, z + d, coil_defs)[3] -
                field_total3D(x, y, z - d, coil_defs)[3]) / (2 * d)

    return Bx_total, By_total, Bz_total, Bmod_total, dBmod_dx, dBmod_dy, dBmod_dz