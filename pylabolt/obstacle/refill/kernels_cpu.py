import numba
from numba import prange


# --------------------------------------------------------------------------#
""" Kernels to take snapshot """


@numba.njit(parallel=True, nogil=True)
def snapshot_single_phase(
    size,
    no_of_directions,
    surface_normals,
    solid,
    solid_id,
    solid_boundary,
    fluid_boundary,
    density,
    pop_fluid_new,
    solid_snapshot,
    solid_id_snapshot,
    solid_boundary_snapshot,
    fluid_boundary_snapshot,
    density_snapshot,
    pop_fluid_new_snapshot
):
    """
    Take snapshot of required fields before solid motion
    Args:

    Returns:

    """
    for ind in prange(size):
        solid_snapshot[ind] = solid[ind]
        solid_id_snapshot[ind] = solid_id[ind]
        solid_boundary_snapshot[ind] = solid_boundary[ind]
        fluid_boundary_snapshot[ind] = fluid_boundary[ind]
        solid[ind] = False
        solid_id[ind] = -1
        solid_boundary[ind] = False
        fluid_boundary[ind] = False
        surface_normals[ind, 0] = 0
        surface_normals[ind, 1] = 0
        density_snapshot[ind] = density[ind]
        for k in range(no_of_directions):
            pop_fluid_new_snapshot[ind, k] = pop_fluid_new[ind, k]


@numba.njit(parallel=True, nogil=True)
def snapshot_multi_phase(
    size,
    no_of_directions,
    surface_normals,
    solid,
    solid_id,
    solid_boundary,
    fluid_boundary,
    pressure,
    pop_fluid_new,
    phase_field,
    solid_snapshot,
    solid_id_snapshot,
    solid_boundary_snapshot,
    fluid_boundary_snapshot,
    pressure_snapshot,
    pop_fluid_new_snapshot,
    phase_field_snapshot
):
    """
    Take snapshot of required fields before solid motion
    Args:

    Returns:

    """
    for ind in prange(size):
        solid_snapshot[ind] = solid[ind]
        solid_id_snapshot[ind] = solid_id[ind]
        solid_boundary_snapshot[ind] = solid_boundary[ind]
        fluid_boundary_snapshot[ind] = fluid_boundary[ind]
        solid[ind] = False
        solid_id[ind] = -1
        solid_boundary[ind] = False
        fluid_boundary[ind] = False
        surface_normals[ind, 0] = 0
        surface_normals[ind, 1] = 0
        pressure_snapshot[ind] = pressure[ind]
        phase_field_snapshot[ind] = phase_field[ind]
        for k in range(no_of_directions):
            pop_fluid_new_snapshot[ind, k] = pop_fluid_new[ind, k]


# --------------------------------------------------------------------------#
""" Kernels to refill new fluid/solid nodes """


@numba.njit(parallel=True, nogil=True)
def refill_nodes_single_phase(
    float_min,
    size,
    shape,
    cx,
    cy,
    weights,
    no_of_directions,
    inv_cs_2,
    inv_cs_4,
    ghost_node,
    solid,
    solid_velocity,
    velocity,
    density,
    pop_fluid_new,
    solid_snapshot,
    density_snapshot,
    pop_fluid_new_snapshot
):
    """
    Refill fresh fluid/solid nodes for single phase
    density based fluid solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not ghost_node[ind]:
            if not solid[ind] and solid_snapshot[ind]:
                velocity[ind, 0] = solid_velocity[ind, 0]
                velocity[ind, 1] = solid_velocity[ind, 1]
                x = ind // shape[1]
                y = ind - x * shape[1]
                numerator = 0.
                denominator = 0.
                for k in range(1, no_of_directions):
                    x_nb = x + cx[k]
                    y_nb = y + cy[k]
                    ind_nb = x_nb * shape[1] + y_nb
                    if not solid_snapshot[ind_nb]:
                        numerator += (
                            weights[k] * density_snapshot[ind_nb]
                        )
                        denominator += weights[k]
                density[ind] = numerator / (denominator + float_min)
                density_local = density[ind]
                velocity_local_x = velocity[ind, 0]
                velocity_local_y = velocity[ind, 1]
                u2 = (velocity_local_x * velocity_local_x +
                      velocity_local_y * velocity_local_y)
                for k in range(no_of_directions):
                    cu = cx[k] * velocity_local_x + cy[k] * velocity_local_y
                    pop_eq = weights[k] * density_local * (
                        1 + inv_cs_2 * cu + 0.5 * inv_cs_4 * cu * cu -
                        0.5 * inv_cs_2 * u2
                    )
                    numerator = 0.
                    for m in range(1, no_of_directions):
                        x_nb = x + cx[m]
                        y_nb = y + cy[m]
                        ind_nb = x_nb * shape[1] + y_nb
                        if not solid_snapshot[ind_nb]:
                            u2_nb = (
                                velocity[ind_nb, 0] * velocity[ind_nb, 0] +
                                velocity[ind_nb, 1] * velocity[ind_nb, 1]
                            )
                            cu_nb = (
                                cx[k] * velocity[ind_nb, 0] +
                                cy[k] * velocity[ind_nb, 1]
                            )
                            density_nb = density_snapshot[ind_nb]
                            pop_eq_nb = weights[k] * density_nb * (
                                1 + inv_cs_2 * cu_nb +
                                0.5 * inv_cs_4 * cu_nb * cu_nb -
                                0.5 * inv_cs_2 * u2_nb
                            )
                            numerator += weights[m] * (
                                pop_fluid_new_snapshot[ind_nb, k] - pop_eq_nb
                            )
                    pop_fluid_new[ind, k] = pop_eq +\
                        numerator / (denominator + float_min)


@numba.njit(parallel=True, nogil=True)
def refill_nodes_multi_phase(
    float_min,
    size,
    shape,
    cx,
    cy,
    weights,
    no_of_directions,
    inv_cs_2,
    inv_cs_4,
    ghost_node,
    solid,
    solid_boundary,
    solid_velocity,
    density_1,
    density_2,
    velocity,
    density,
    pressure,
    pop_fluid_new,
    phase_field,
    pop_phase_new,
    solid_snapshot,
    solid_boundary_snapshot,
    pressure_snapshot,
    pop_fluid_new_snapshot,
    phase_field_snapshot
):
    """
    Refill fresh fluid/solid nodes for multi phase
    velocity based fluid solvers
    Args:

    Returns:

    """
    for ind in prange(size):
        if not ghost_node[ind]:
            if not solid[ind] and solid_snapshot[ind]:
                velocity[ind, 0] = solid_velocity[ind, 0]
                velocity[ind, 1] = solid_velocity[ind, 1]
                x = ind // shape[1]
                y = ind - x * shape[1]
                numerator_pressure = 0.
                numerator_phase_field = 0.
                denominator = 0.
                for k in range(1, no_of_directions):
                    x_nb = x + cx[k]
                    y_nb = y + cy[k]
                    ind_nb = x_nb * shape[1] + y_nb
                    if not solid_snapshot[ind_nb]:
                        numerator_pressure += (
                            weights[k] * pressure_snapshot[ind_nb]
                        )
                        numerator_phase_field += (
                            weights[k] * phase_field_snapshot[ind_nb]
                        )
                        denominator += weights[k]
                pressure[ind] = numerator_pressure / (denominator + float_min)
                phase_field[ind] = numerator_phase_field /\
                    (denominator + float_min)
                phase_field_local = phase_field[ind]
                pressure_local = pressure[ind]
                density[ind] = density_1 * phase_field_local +\
                    density_2 * (1 - phase_field_local)
                velocity_local_x = velocity[ind, 0]
                velocity_local_y = velocity[ind, 1]
                u2 = (velocity_local_x * velocity_local_x +
                      velocity_local_y * velocity_local_y)
                for k in range(no_of_directions):
                    cu = cx[k] * velocity_local_x + cy[k] * velocity_local_y
                    pop_fluid_eq = weights[k] * (
                        pressure_local + inv_cs_2 * cu +
                        0.5 * inv_cs_4 * cu * cu - 0.5 * inv_cs_2 * u2
                    )
                    numerator = 0.
                    for m in range(1, no_of_directions):
                        x_nb = x + cx[m]
                        y_nb = y + cy[m]
                        ind_nb = x_nb * shape[1] + y_nb
                        if not solid_snapshot[ind_nb]:
                            u2_nb = (
                                velocity[ind_nb, 0] * velocity[ind_nb, 0] +
                                velocity[ind_nb, 1] * velocity[ind_nb, 1]
                            )
                            cu_nb = (
                                cx[k] * velocity[ind_nb, 0] +
                                cy[k] * velocity[ind_nb, 1]
                            )
                            pressure_nb = pressure_snapshot[ind_nb]
                            pop_eq_nb = weights[k] * (
                                pressure_nb + inv_cs_2 * cu_nb +
                                0.5 * inv_cs_4 * cu_nb * cu_nb -
                                0.5 * inv_cs_2 * u2_nb
                            )
                            numerator += weights[m] * (
                                pop_fluid_new_snapshot[ind_nb, k] - pop_eq_nb
                            )
                    pop_fluid_new[ind, k] = pop_fluid_eq +\
                        numerator / (denominator + float_min)
                    pop_phase_eq = weights[k] * phase_field_local * (
                        1 + inv_cs_2 * cu +
                        0.5 * inv_cs_4 * cu * cu - 0.5 * inv_cs_2 * u2
                    )
                    pop_phase_new[ind, k] = pop_phase_eq
            if solid_boundary[ind] and not solid_boundary_snapshot[ind]:
                x = ind // shape[1]
                y = ind - x * shape[1]
                numerator_phase_field = 0.
                denominator = 0.
                for k in range(1, no_of_directions):
                    x_nb = x + cx[k]
                    y_nb = y + cy[k]
                    ind_nb = x_nb * shape[1] + y_nb
                    if solid_boundary_snapshot[ind_nb]:
                        numerator_phase_field += (
                            weights[k] * phase_field_snapshot[ind_nb]
                        )
                        denominator += weights[k]
                phase_field[ind] = numerator_phase_field /\
                    (denominator + float_min)
