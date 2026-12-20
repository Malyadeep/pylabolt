import numpy as np
import numba
from numba import prange
import math

from pylabolt.parallel.MPI.MPI_kernels_cpu import local_to_global

# --------------------------------------------------------------------------#
""" Kernels to compute force on obstacles """


@numba.njit(parallel=True, nogil=True)
def compute_force_torque_single_phase(
    size,
    shape,
    offset,
    grid_global_shape,
    cx,
    cy,
    inv_list,
    no_of_directions,
    x_periodic,
    y_periodic,
    solid,
    solid_id,
    fluid_boundary,
    ghost_node,
    pop,
    pop_new,
    ref_point,
    partial_force_torque,
    current_solid_id
):
    """
    Compute force acting on solid for density based
    distributions, typical of single-phase flows
    Args:

    Returns:

    """
    Nx, Ny = grid_global_shape
    for ind in prange(size):
        partial_force_torque[ind, 0] = 0.
        partial_force_torque[ind, 1] = 0.
        partial_force_torque[ind, 2] = 0.
        if (not ghost_node[ind] and fluid_boundary[ind] and
                solid_id[ind] == current_solid_id):
            x = ind // shape[1]
            y = ind - x * shape[1]
            x_global, y_global = local_to_global(
                x - 1, y - 1, offset
            )
            rx = x_global - ref_point[0]
            ry = y_global - ref_point[1]
            rx_min = rx
            ry_min = ry
            if x_periodic:
                if np.abs(rx + Nx) < np.abs(rx_min):
                    rx_min = rx + Nx
                if np.abs(rx - Nx) < np.abs(rx_min):
                    rx_min = rx - Nx
            if y_periodic:
                if np.abs(ry + Ny) < np.abs(ry_min):
                    ry_min = ry + Ny
                if np.abs(ry - Ny) < np.abs(ry_min):
                    ry_min = ry - Ny
            pop_local = pop[ind]
            pop_new_local = pop_new[ind]
            hyd_force_x = 0.
            hyd_force_y = 0.
            for k in range(no_of_directions):
                x_nb = x + cx[k]
                y_nb = y + cy[k]
                ind_nb = x_nb * shape[1] + y_nb
                if solid[ind_nb]:
                    k_inv = inv_list[k]
                    value_x = (
                        pop_local[k] * cx[k] -
                        pop_new_local[k_inv] * cx[k_inv]
                    )
                    value_y = (
                        pop_local[k] * cy[k] -
                        pop_new_local[k_inv] * cy[k_inv]
                    )
                    hyd_force_x += value_x
                    hyd_force_y += value_y
            partial_force_torque[ind, 0] = hyd_force_x
            partial_force_torque[ind, 1] = hyd_force_y
            partial_force_torque[ind, 2] = (
                rx_min * hyd_force_y - ry_min * hyd_force_x
            )

    force_sum_x = 0.
    force_sum_y = 0.
    torque_sum = 0.
    for ind in prange(size):
        force_sum_x += partial_force_torque[ind, 0]
        force_sum_y += partial_force_torque[ind, 1]
        torque_sum += partial_force_torque[ind, 2]

    return np.array([
        force_sum_x,
        force_sum_y,
        torque_sum
    ])


@numba.njit(parallel=True, nogil=True)
def compute_force_torque_multi_phase(
    float_min,
    size,
    shape,
    offset,
    grid_global_shape,
    cx,
    cy,
    inv_list,
    no_of_directions,
    x_periodic,
    y_periodic,
    solid,
    solid_id,
    fluid_boundary,
    ghost_node,
    surface_normals,
    surface_tension,
    density,
    pop,
    pop_new,
    phase_field,
    grad_phase_field,
    ref_point,
    partial_force_torque,
    current_solid_id
):
    """
    Compute force acting on solid for velocity based
    distributions, typical of multi-phase flows
    Args:

    Returns:

    """
    Nx, Ny = grid_global_shape
    for ind in prange(size):
        partial_force_torque[ind, 0] = 0.
        partial_force_torque[ind, 1] = 0.
        partial_force_torque[ind, 2] = 0.
        if (not ghost_node[ind] and fluid_boundary[ind] and
                solid_id[ind] == current_solid_id):
            x = ind // shape[1]
            y = ind - x * shape[1]
            x_global, y_global = local_to_global(
                x - 1, y - 1, offset
            )
            rx = x_global - ref_point[0]
            ry = y_global - ref_point[1]
            rx_min = rx
            ry_min = ry
            if x_periodic:
                if np.abs(rx + Nx) < np.abs(rx_min):
                    rx_min = rx + Nx
                if np.abs(rx - Nx) < np.abs(rx_min):
                    rx_min = rx - Nx
            if y_periodic:
                if np.abs(ry + Ny) < np.abs(ry_min):
                    ry_min = ry + Ny
                if np.abs(ry - Ny) < np.abs(ry_min):
                    ry_min = ry - Ny

            # Hydrodynamic force - momentum exchange
            pop_local = pop[ind]
            pop_new_local = pop_new[ind]
            density_local = density[ind]
            hyd_force_x = 0.
            hyd_force_y = 0.
            for k in range(no_of_directions):
                x_nb = x + cx[k]
                y_nb = y + cy[k]
                ind_nb = x_nb * shape[1] + y_nb
                if solid[ind_nb]:
                    k_inv = inv_list[k]
                    value_x = (
                        pop_local[k] * cx[k] -
                        pop_new_local[k_inv] * cx[k_inv]
                    )
                    value_y = (
                        pop_local[k] * cy[k] -
                        pop_new_local[k_inv] * cy[k_inv]
                    )
                    hyd_force_x += value_x * density_local
                    hyd_force_y += value_y * density_local

            # Capillary force
            lx_0 = 0
            lx_1 = 0
            ly_0 = 0
            ly_1 = 0
            counter = 0
            for k in range(1, 5):
                x_nb = x + cx[k]
                y_nb = y + cy[k]
                ind_nb = x_nb * shape[1] + y_nb
                if fluid_boundary[ind_nb]:
                    if counter == 0:
                        lx_0 = x_nb
                        ly_0 = y_nb
                    elif counter == 1:
                        lx_1 = x_nb
                        ly_1 = y_nb
                    counter += 1
            del_vector_x = (lx_1 - lx_0) * 0.5
            del_vector_y = (ly_1 - ly_0) * 0.5
            # phase_field_wall = phase_field[ind]
            # grad_phase_field_wall_x = grad_phase_field[ind, 0]
            # grad_phase_field_wall_y = grad_phase_field[ind, 1]
            phase_field_wall = bilinear_interpolate_scalar(
                ind,
                shape,
                surface_normals,
                phase_field
            )
            grad_phase_field_wall_x, grad_phase_field_wall_y =\
                bilinear_interpolate_vector(
                    ind,
                    shape,
                    surface_normals,
                    grad_phase_field
                )
            mag_grad_phase_field = np.sqrt(
                grad_phase_field_wall_x * grad_phase_field_wall_x +
                grad_phase_field_wall_y * grad_phase_field_wall_y
            )
            normal_phase_x = grad_phase_field_wall_x /\
                (mag_grad_phase_field + float_min)
            normal_phase_y = grad_phase_field_wall_y /\
                (mag_grad_phase_field + float_min)
            tangent_tmp = (
                normal_phase_x * surface_normals[ind, 1] -
                normal_phase_y * surface_normals[ind, 0]
            )
            interface_tangent_x = - normal_phase_y * tangent_tmp
            interface_tangent_y = normal_phase_x * tangent_tmp
            mag_tangent = np.sqrt(
                interface_tangent_x * interface_tangent_x +
                interface_tangent_y * interface_tangent_y
            ) + float_min
            del_phi = abs(
                grad_phase_field_wall_x * del_vector_x +
                grad_phase_field_wall_y * del_vector_y
            )
            delta_func = 6 * phase_field_wall * (1 - phase_field_wall)
            cap_force_x = surface_tension * delta_func * del_phi *\
                (interface_tangent_x / mag_tangent)
            cap_force_y = surface_tension * delta_func * del_phi *\
                (interface_tangent_y / mag_tangent)

            total_force_x = hyd_force_x + cap_force_x
            total_force_y = hyd_force_y + cap_force_y
            partial_force_torque[ind, 0] = total_force_x
            partial_force_torque[ind, 1] = total_force_y
            partial_force_torque[ind, 2] = (
                rx_min * total_force_y - ry_min * total_force_x
            )

    force_sum_x = 0.
    force_sum_y = 0.
    torque_sum = 0.
    for ind in prange(size):
        force_sum_x += partial_force_torque[ind, 0]
        force_sum_y += partial_force_torque[ind, 1]
        torque_sum += partial_force_torque[ind, 2]

    return np.array([
        force_sum_x,
        force_sum_y,
        torque_sum
    ])


@numba.njit(inline="always")
def bilinear_interpolate_scalar(
    ind,
    shape,
    surface_normals,
    field
):
    Ny = shape[1]
    x = ind // Ny
    y = ind - x * Ny
    x_nb = x - 0.5 * surface_normals[ind, 0]
    y_nb = y - 0.5 * surface_normals[ind, 1]
    x_prev, y_prev = math.floor(x_nb), math.floor(y_nb)
    x_next, y_next = x_prev + 1, y_prev + 1
    diff_x = x_nb - x_prev
    diff_y = y_nb - y_prev
    field_wall = (
        (1 - diff_x) * (1 - diff_y) *
        field[x_prev * Ny + y_prev] +
        diff_x * (1 - diff_y) *
        field[x_next * Ny + y_prev] +
        (1 - diff_x) * diff_y *
        field[x_prev * Ny + y_next] +
        diff_x * diff_y *
        field[x_next * Ny + y_next]
    )
    return field_wall


@numba.njit(inline="always")
def bilinear_interpolate_vector(
    ind,
    shape,
    surface_normals,
    field
):
    Ny = shape[1]
    x = ind // Ny
    y = ind - x * Ny
    x_nb = x - 0.5 * surface_normals[ind, 0]
    y_nb = y - 0.5 * surface_normals[ind, 1]
    x_prev, y_prev = math.floor(x_nb), math.floor(y_nb)
    x_next, y_next = x_prev + 1, y_prev + 1
    diff_x = x_nb - x_prev
    diff_y = y_nb - y_prev
    field_wall_x = (
        (1 - diff_x) * (1 - diff_y) *
        field[x_prev * Ny + y_prev, 0] +
        diff_x * (1 - diff_y) *
        field[x_next * Ny + y_prev, 0] +
        (1 - diff_x) * diff_y *
        field[x_prev * Ny + y_next, 0] +
        diff_x * diff_y *
        field[x_next * Ny + y_next, 0]
    )
    field_wall_y = (
        (1 - diff_x) * (1 - diff_y) *
        field[x_prev * Ny + y_prev, 1] +
        diff_x * (1 - diff_y) *
        field[x_next * Ny + y_prev, 1] +
        (1 - diff_x) * diff_y *
        field[x_prev * Ny + y_next, 1] +
        diff_x * diff_y *
        field[x_next * Ny + y_next, 1]
    )
    return field_wall_x, field_wall_y


# --------------------------------------------------------------------------#
""" Kernels to compute force on boundary """


@numba.njit(parallel=True, nogil=True)
def compute_boundary_force_single_phase(
    cx,
    cy,
    solid,
    pop,
    pop_new,
    boundary_nodes,
    out_list,
    inv_list
):
    """
    Compute force acting on domain boundary for density based
    distributions, typical of single-phase flows
    Args:

    Returns:

    """
    force_sum_x = 0.
    force_sum_y = 0.
    for itr in prange(boundary_nodes.shape[0]):
        ind = boundary_nodes[itr]
        if not solid[ind]:
            pop_local = pop[ind]
            pop_new_local = pop_new[ind]
            for k in range(out_list.shape[0]):
                k_out = out_list[k]
                k_inv = inv_list[k]
                value_x = (
                    pop_local[k_out] * cx[k_out] -
                    pop_new_local[k_inv] * cx[k_inv]
                )
                value_y = (
                    pop_local[k_out] * cy[k_out] -
                    pop_new_local[k_inv] * cy[k_inv]
                )
                force_sum_x += value_x
                force_sum_y += value_y
    return np.array([
        force_sum_x,
        force_sum_y
    ])


@numba.njit(parallel=True, nogil=True)
def compute_boundary_force_multi_phase(
    cx,
    cy,
    solid,
    density,
    pop,
    pop_new,
    boundary_nodes,
    out_list,
    inv_list
):
    """
    Compute force acting on domain boundary for velocity based
    distributions, typical of multi-phase flows
    Args:

    Returns:

    """
    force_sum_x = 0.
    force_sum_y = 0.
    for itr in prange(boundary_nodes.shape[0]):
        ind = boundary_nodes[itr]
        if not solid[ind]:
            pop_local = pop[ind]
            pop_new_local = pop_new[ind]
            density_local = density[ind]
            for k in range(out_list.shape[0]):
                k_out = out_list[k]
                k_inv = inv_list[k]
                value_x = (
                    pop_local[k_out] * cx[k_out] -
                    pop_new_local[k_inv] * cx[k_inv]
                )
                value_y = (
                    pop_local[k_out] * cy[k_out] -
                    pop_new_local[k_inv] * cy[k_inv]
                )
                force_sum_x += value_x * density_local
                force_sum_y += value_y * density_local
    return np.array([
        force_sum_x,
        force_sum_y
    ])
