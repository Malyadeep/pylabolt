import numba
from numba import prange


@numba.njit(parallel=True)
def compute_phase_field_gradient(
    size,
    shape,
    cx,
    cy,
    weights,
    no_of_directions,
    inv_cs_2,
    solid,
    ghost_node,
    phase_field,
    grad_phase_field,
    lap_phase_field
):
    for ind in prange(size):
        if not solid[ind] and not ghost_node[ind]:
            x = ind // shape[1]
            y = ind - x * shape[1]
            grad_sum_x = 0
            grad_sum_y = 0
            lap_sum = 0
            for k in range(no_of_directions):
                x_nb = x + cx[k]
                y_nb = y + cy[k]
                ind_nb = x_nb * shape[1] + y_nb
                grad_sum_x += cx[k] * weights[k] * phase_field[ind_nb]
                grad_sum_y += cy[k] * weights[k] * phase_field[ind_nb]
                lap_sum += weights[k] * (
                    phase_field[ind_nb] - phase_field[ind]
                )
            grad_phase_field[ind, 0] = inv_cs_2 * grad_sum_x
            grad_phase_field[ind, 1] = inv_cs_2 * grad_sum_y
            lap_phase_field[ind] = 2.0 * inv_cs_2 * lap_sum
