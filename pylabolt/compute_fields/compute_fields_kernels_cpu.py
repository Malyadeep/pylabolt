import numba
from numba import prange


@numba.njit(parallel=True, nogil=True)
def moment_0_density_based(
    size,
    no_of_directions,
    solid,
    ghost_node,
    density,
    pop_new
):
    """
    Kernel to compute 0th order moment for density based solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            density_sum = 0.
            pop_local = pop_new[ind]
            for k in range(no_of_directions):
                density_sum += pop_local[k]
            density[ind] = density_sum


@numba.njit(parallel=True, nogil=True)
def moment_1_density_based(
    float_min,
    size,
    cx,
    cy,
    no_of_directions,
    solid,
    ghost_node,
    density,
    velocity,
    force_field,
    pop_new
):
    """
    Kernel to compute 1st order moment for density based solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            velocity_x_sum = 0.
            velocity_y_sum = 0.
            pop_local = pop_new[ind]
            for k in range(no_of_directions):
                velocity_x_sum += cx[k] * pop_local[k]
                velocity_y_sum += cy[k] * pop_local[k]
            inv_density = 1 / (density[ind] + float_min)
            velocity[ind, 0] = velocity_x_sum * inv_density +\
                0.5 * force_field[ind, 0] * inv_density
            velocity[ind, 1] = velocity_y_sum * inv_density +\
                0.5 * force_field[ind, 1] * inv_density


@numba.njit(parallel=True, nogil=True)
def moment_0_velocity_based(
    size,
    no_of_directions,
    solid,
    ghost_node,
    pressure,
    pop_new,
    density,
    phase_field,
    density_1,
    density_2
):
    """
    Kernel to compute 0th order moment for velocity based solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            pressure_sum = 0.
            pop_local = pop_new[ind]
            for k in range(no_of_directions):
                pressure_sum += pop_local[k]
            pressure[ind] = pressure_sum
            phase_field_local = phase_field[ind]
            density[ind] = density_1 * phase_field_local +\
                density_2 * (1 - phase_field_local)


@numba.njit(parallel=True, nogil=True)
def moment_1_velocity_based(
    float_min,
    size,
    cx,
    cy,
    no_of_directions,
    solid,
    ghost_node,
    density,
    velocity,
    force_field,
    pop_new
):
    """
    Kernel to compute 1st order moment for velocity based solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            velocity_x_sum = 0.
            velocity_y_sum = 0.
            pop_local = pop_new[ind]
            for k in range(no_of_directions):
                velocity_x_sum += cx[k] * pop_local[k]
                velocity_y_sum += cy[k] * pop_local[k]
            velocity[ind, 0] = velocity_x_sum + 0.5 * force_field[ind, 0]
            velocity[ind, 1] = velocity_y_sum + 0.5 * force_field[ind, 1]
