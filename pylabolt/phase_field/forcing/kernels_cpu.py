import math
import numba
from numba import prange


""" Phase field forcing """


@numba.njit(parallel=True)
def force_phase(
    float_min,
    size,
    cs_2,
    solid,
    ghost_node,
    interface_width,
    phase_field,
    grad_phase_field,
    force_field_phase
):
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            phase_field_local = phase_field[ind]
            grad_phase_field_local_x = grad_phase_field[ind, 0]
            grad_phase_field_local_y = grad_phase_field[ind, 1]
            mag_grad_phi = math.sqrt(
                grad_phase_field_local_x * grad_phase_field_local_x +
                grad_phase_field_local_y * grad_phase_field_local_y
            )
            constant = cs_2 * (
                1 - 4 * (phase_field_local - 0.5) *
                (phase_field_local - 0.5)
            ) / interface_width
            force_field_phase[ind, 0] = constant *\
                grad_phase_field_local_x / (mag_grad_phi + float_min)
            force_field_phase[ind, 1] = constant *\
                grad_phase_field_local_y / (mag_grad_phi + float_min)


""" Fluid forcing """


@numba.njit(inline="always")
def equilibrium_second_order(
    cx_k,
    cy_k,
    weights_k,
    inv_cs_2,
    inv_cs_4,
    u2,
    velocity_local_x,
    velocity_local_y,
    pressure_local
):
    cu = cx_k * velocity_local_x + cy_k * velocity_local_y
    return weights_k * (
        pressure_local + inv_cs_2 * cu + 0.5 * inv_cs_4 * cu * cu -
        0.5 * inv_cs_2 * u2
    )


@numba.njit(parallel=True)
def force_fluid_BGK_harmonic_chemical_potential(
    size,
    cx,
    cy,
    weights,
    no_of_directions,
    cs,
    inv_cs_2,
    inv_cs_4,
    solid,
    ghost_node,
    gravity,
    interface_width,
    surface_tension,
    density_1,
    density_2,
    kin_visc_1,
    kin_visc_2,
    kin_visc,
    density,
    pressure,
    velocity,
    force_field,
    viscous_correction_force,
    pressure_correction_force,
    surface_tension_force,
    pop_new,
    phase_field,
    grad_phase_field,
    lap_phase_field
):
    density_diff = density_1 - density_2
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            velocity_local_x = velocity[ind, 0]
            velocity_local_y = velocity[ind, 1]
            density_local = density[ind]
            pressure_local = pressure[ind]
            phase_field_local = phase_field[ind]
            grad_phase_field_local_x = grad_phase_field[ind, 0]
            grad_phase_field_local_y = grad_phase_field[ind, 1]
            u2 = (velocity_local_x * velocity_local_x +
                  velocity_local_y * velocity_local_y)

            # Harmonic viscosity interpolation
            kin_visc_local = 1 / (
                (1 - phase_field_local) / (kin_visc_2) +
                phase_field_local / (kin_visc_1)
            )
            kin_visc[ind] = kin_visc_local

            # Compute viscosity correction force - BGK collision
            omega_local = 1 / (kin_visc_local * inv_cs_2 + 0.5)
            stress_tensor_xx = 0
            stress_tensor_xy = 0
            stress_tensor_yy = 0
            pop_local = pop_new[ind]
            for k in range(no_of_directions):
                pop_eq = equilibrium_second_order(
                    cx[k], cy[k], weights[k], inv_cs_2, inv_cs_4, u2,
                    velocity_local_x, velocity_local_y, pressure_local
                )
                stress_tensor_xx += cx[k] * cx[k] * (pop_local[k] - pop_eq)
                stress_tensor_xy += cx[k] * cy[k] * (pop_local[k] - pop_eq)
                stress_tensor_yy += cy[k] * cy[k] * (pop_local[k] - pop_eq)
            stress_tensor_xx *= (- kin_visc_local * omega_local * inv_cs_2)
            stress_tensor_xy *= (- kin_visc_local * omega_local * inv_cs_2)
            stress_tensor_yy *= (- kin_visc_local * omega_local * inv_cs_2)
            viscous_correction_x = density_diff * (
                stress_tensor_xx * grad_phase_field_local_x +
                stress_tensor_xy * grad_phase_field_local_y
            )
            viscous_correction_y = density_diff * (
                stress_tensor_xy * grad_phase_field_local_x +
                stress_tensor_yy * grad_phase_field_local_y
            )
            viscous_correction_force[ind, 0] = viscous_correction_x
            viscous_correction_force[ind, 1] = viscous_correction_y

            # Compute surface tension force - Chemical potential
            chem_potential = surface_tension * (
                (48 / interface_width) * phase_field_local *
                (phase_field_local - 1) * (phase_field_local - 0.5) -
                1.5 * interface_width * lap_phase_field[ind]
            )
            surface_tension_force_x = chem_potential * grad_phase_field_local_x
            surface_tension_force_y = chem_potential * grad_phase_field_local_y
            surface_tension_force[ind, 0] = surface_tension_force_x
            surface_tension_force[ind, 1] = surface_tension_force_y

            # Compute pressure correction force
            pressure_correction_x = - pressure_local * cs * cs *\
                density_diff * grad_phase_field_local_x
            pressure_correction_y = - pressure_local * cs * cs *\
                density_diff * grad_phase_field_local_y
            pressure_correction_force[ind, 0] = pressure_correction_x
            pressure_correction_force[ind, 1] = pressure_correction_y

            # Compute total fluid force field
            force_field[ind, 0] = (
                surface_tension_force_x +
                pressure_correction_x + density_local * gravity[0] +
                viscous_correction_x
            ) / density_local
            force_field[ind, 1] = (
                surface_tension_force_y +
                pressure_correction_y + density_local * gravity[1] +
                viscous_correction_y
            ) / density_local


@numba.njit(parallel=True)
def force_fluid_MRT_harmonic_chemical_potential(
    size,
    cx,
    cy,
    weights,
    no_of_directions,
    cs,
    inv_cs_2,
    inv_cs_4,
    solid,
    ghost_node,
    gravity,
    interface_width,
    surface_tension,
    density_1,
    density_2,
    kin_visc_1,
    kin_visc_2,
    kin_visc,
    density,
    pressure,
    velocity,
    force_field,
    viscous_correction_force,
    pressure_correction_force,
    surface_tension_force,
    pop_new,
    phase_field,
    grad_phase_field,
    lap_phase_field
):
    density_diff = density_1 - density_2
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            velocity_local_x = velocity[ind, 0]
            velocity_local_y = velocity[ind, 1]
            density_local = density[ind]
            pressure_local = pressure[ind]
            phase_field_local = phase_field[ind]
            grad_phase_field_local_x = grad_phase_field[ind, 0]
            grad_phase_field_local_y = grad_phase_field[ind, 1]
            u2 = (velocity_local_x * velocity_local_x +
                  velocity_local_y * velocity_local_y)

            # Harmonic viscosity interpolation
            kin_visc_local = 1 / (
                (1 - phase_field_local) / (kin_visc_2) +
                phase_field_local / (kin_visc_1)
            )
            kin_visc[ind] = kin_visc_local

            # Compute viscosity correction force - BGK collision
            omega_local = 1 / (kin_visc_local * inv_cs_2 + 0.5)
            stress_tensor_xx = 0
            stress_tensor_xy = 0
            stress_tensor_yy = 0

            pop_eq_0 = weights[0] * (pressure_local - 0.5 * inv_cs_2 * u2)
            pop_eq_1 = equilibrium_second_order(
                cx[1], cy[1], weights[1], inv_cs_2, inv_cs_4, u2,
                velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_2 = equilibrium_second_order(
                cx[2], cy[2], weights[2], inv_cs_2, inv_cs_4, u2,
                velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_3 = equilibrium_second_order(
                cx[3], cy[3], weights[3], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_4 = equilibrium_second_order(
                cx[4], cy[4], weights[4], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_5 = equilibrium_second_order(
                cx[5], cy[5], weights[5], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_6 = equilibrium_second_order(
                cx[6], cy[6], weights[6], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_7 = equilibrium_second_order(
                cx[7], cy[7], weights[7], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )
            pop_eq_8 = equilibrium_second_order(
                cx[8], cy[8], weights[8], inv_cs_2, inv_cs_4,
                u2, velocity_local_x, velocity_local_y, pressure_local
            )

            pop_local = pop_new[ind]
            straight_terms = (omega_local - 1) * 0.25 * (
                (pop_local[1] - pop_eq_1) -
                (pop_local[2] - pop_eq_2) +
                (pop_local[3] - pop_eq_3) -
                (pop_local[4] - pop_eq_4)
            )
            corner_terms = (omega_local - 1) * 0.25 * (
                (pop_local[5] - pop_eq_5) -
                (pop_local[6] - pop_eq_6) +
                (pop_local[7] - pop_eq_7) -
                (pop_local[8] - pop_eq_8)
            )

            invM_S_M_pop_diff_0 = pop_local[0] - pop_eq_0
            invM_S_M_pop_diff_1 = pop_local[1] - pop_eq_1 + straight_terms
            invM_S_M_pop_diff_2 = pop_local[2] - pop_eq_2 - straight_terms
            invM_S_M_pop_diff_3 = pop_local[3] - pop_eq_3 + straight_terms
            invM_S_M_pop_diff_4 = pop_local[4] - pop_eq_4 - straight_terms
            invM_S_M_pop_diff_5 = pop_local[5] - pop_eq_5 + corner_terms
            invM_S_M_pop_diff_6 = pop_local[6] - pop_eq_6 - corner_terms
            invM_S_M_pop_diff_7 = pop_local[7] - pop_eq_7 + corner_terms
            invM_S_M_pop_diff_8 = pop_local[8] - pop_eq_8 - corner_terms

            stress_tensor_xx = - kin_visc_local * inv_cs_2 * (
                cx[0] * cx[0] * invM_S_M_pop_diff_0 +
                cx[1] * cx[1] * invM_S_M_pop_diff_1 +
                cx[2] * cx[2] * invM_S_M_pop_diff_2 +
                cx[3] * cx[3] * invM_S_M_pop_diff_3 +
                cx[4] * cx[4] * invM_S_M_pop_diff_4 +
                cx[5] * cx[5] * invM_S_M_pop_diff_5 +
                cx[6] * cx[6] * invM_S_M_pop_diff_6 +
                cx[7] * cx[7] * invM_S_M_pop_diff_7 +
                cx[8] * cx[8] * invM_S_M_pop_diff_8
            )
            stress_tensor_xy = - kin_visc_local * inv_cs_2 * (
                cx[0] * cy[0] * invM_S_M_pop_diff_0 +
                cx[1] * cy[1] * invM_S_M_pop_diff_1 +
                cx[2] * cy[2] * invM_S_M_pop_diff_2 +
                cx[3] * cy[3] * invM_S_M_pop_diff_3 +
                cx[4] * cy[4] * invM_S_M_pop_diff_4 +
                cx[5] * cy[5] * invM_S_M_pop_diff_5 +
                cx[6] * cy[6] * invM_S_M_pop_diff_6 +
                cx[7] * cy[7] * invM_S_M_pop_diff_7 +
                cx[8] * cy[8] * invM_S_M_pop_diff_8
            )
            stress_tensor_yy = - kin_visc_local * inv_cs_2 * (
                cy[0] * cy[0] * invM_S_M_pop_diff_0 +
                cy[1] * cy[1] * invM_S_M_pop_diff_1 +
                cy[2] * cy[2] * invM_S_M_pop_diff_2 +
                cy[3] * cy[3] * invM_S_M_pop_diff_3 +
                cy[4] * cy[4] * invM_S_M_pop_diff_4 +
                cy[5] * cy[5] * invM_S_M_pop_diff_5 +
                cy[6] * cy[6] * invM_S_M_pop_diff_6 +
                cy[7] * cy[7] * invM_S_M_pop_diff_7 +
                cy[8] * cy[8] * invM_S_M_pop_diff_8
            )

            viscous_correction_x = density_diff * (
                stress_tensor_xx * grad_phase_field_local_x +
                stress_tensor_xy * grad_phase_field_local_y
            )
            viscous_correction_y = density_diff * (
                stress_tensor_xy * grad_phase_field_local_x +
                stress_tensor_yy * grad_phase_field_local_y
            )
            viscous_correction_force[ind, 0] = viscous_correction_x
            viscous_correction_force[ind, 1] = viscous_correction_y

            # Compute surface tension force - Chemical potential
            chem_potential = surface_tension * (
                (48 / interface_width) * phase_field_local *
                (phase_field_local - 1) * (phase_field_local - 0.5) -
                1.5 * interface_width * lap_phase_field[ind]
            )
            surface_tension_force_x = chem_potential * grad_phase_field_local_x
            surface_tension_force_y = chem_potential * grad_phase_field_local_y
            surface_tension_force[ind, 0] = surface_tension_force_x
            surface_tension_force[ind, 1] = surface_tension_force_y

            # Compute pressure correction force
            pressure_correction_x = - pressure_local * cs * cs *\
                density_diff * grad_phase_field_local_x
            pressure_correction_y = - pressure_local * cs * cs *\
                density_diff * grad_phase_field_local_y
            pressure_correction_force[ind, 0] = pressure_correction_x
            pressure_correction_force[ind, 1] = pressure_correction_y

            # Compute total fluid force field
            force_field[ind, 0] = (
                surface_tension_force_x +
                pressure_correction_x + density_local * gravity[0] +
                viscous_correction_x
            ) / density_local
            force_field[ind, 1] = (
                surface_tension_force_y +
                pressure_correction_y + density_local * gravity[1] +
                viscous_correction_y
            ) / density_local
