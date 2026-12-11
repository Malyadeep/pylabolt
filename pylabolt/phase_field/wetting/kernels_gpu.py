import math
from numba import cuda


@cuda.jit
def snapshot_phase_field(
    size,
    phase_field,
    phase_field_snapshot
):
    ind = cuda.grid(1)
    if ind < size:
        phase_field_snapshot[ind] = phase_field[ind]


@cuda.jit
def set_solid_phase_field_regularized(
    size,
    shape,
    ghost_node,
    solid_boundary,
    surface_normals,
    phase_field,
    phase_field_snapshot,
    interface_width,
    contact_angle
):
    epsilon = math.exp(
        - 4 * math.cos(contact_angle) / interface_width
    )
    ind = cuda.grid(1)
    if ind < size:
        if solid_boundary[ind] and not ghost_node[ind]:
            x = ind // shape[1]
            y = ind - x * shape[1]
            Nx, Ny = shape
            x_nb = x + surface_normals[ind, 0]
            y_nb = y + surface_normals[ind, 1]
            x_prev, y_prev = int(math.floor(x_nb)), int(math.floor(y_nb))
            x_next, y_next = x_prev + 1, y_prev + 1
            diff_x = x_nb - x_prev
            diff_y = y_nb - y_prev
            phase_fluid = (
                (1 - diff_x) * (1 - diff_y) *
                phase_field_snapshot[x_prev * Ny + y_prev] +
                diff_x * (1 - diff_y) *
                phase_field_snapshot[x_next * Ny + y_prev] +
                (1 - diff_x) * diff_y *
                phase_field_snapshot[x_prev * Ny + y_next] +
                diff_x * diff_y *
                phase_field_snapshot[x_next * Ny + y_next]
            )
            phase_field[ind] = abs(
                phase_fluid / (epsilon * (1.0 - phase_fluid) + phase_fluid)
            )
