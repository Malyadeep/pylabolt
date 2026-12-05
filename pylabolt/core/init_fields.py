import numpy as np

from pylabolt.parallel.MPI.MPI_kernels_cpu import local_to_global
from pylabolt.utils.helpers import print_log


def init_fields(
    simulation,
    control,
    domain,
    geometry,
    fields,
    physics_type,
    verbose=True
):
    """
    Initializes fields based on user input
    Args:
        simulation
    Returns:

    """
    print_log("-" * 80, domain.mpi_rank, verbose)
    print_log("Initializing fields...\n", domain.mpi_rank, verbose)
    print_log(f"{physics_type}: Reading initial fields section...",
              domain.mpi_rank, verbose)

    if not hasattr(simulation, "initial_fields_dict"):
        raise ValueError(
            "initial_fields_dict not found in simulation.py file"
        )
    initial_fields_dict = simulation.initial_fields_dict

    if "default" not in initial_fields_dict:
        raise ValueError("default missing in initial_fields_dict")
    default_dict = initial_fields_dict["default"]

    # ------- Initialize fields ------- #
    for key_no, key in enumerate(initial_fields_dict.keys()):
        user_dict = initial_fields_dict[key]
        if physics_type in user_dict:
            physics_dict = default_dict[physics_type]
            init_fields_physics(
                physics_type,
                physics_dict,
                domain,
                geometry,
                fields,
                control,
                verbose=verbose
            )

    print_log(
        f"{physics_type}: Field initialization done!\n",
        domain.mpi_rank, verbose
    )

    print_log("Initializing fields done!", domain.mpi_rank, verbose)
    print_log("-" * 80, domain.mpi_rank, verbose)


def init_fields_physics(
    physics_type,
    physics_dict,
    domain,
    geometry,
    fields,
    control,
    verbose=True
):
    """
    Args:

    Returns:

    """
    for field_name in physics_dict:
        if not hasattr(fields, field_name):
            raise ValueError(
                f"{field_name} not a valid field for physics type: {physics_type}"
            )
        field = getattr(fields, field_name)
        field_dict = physics_dict[field_name]
        scalar_dict = True
        if len(field.shape) > 1:
            scalar_dict = False
        read_dict(
            field_dict,
            field,
            geometry.fields.ghost_node,
            domain,
            control,
            scalar_dict=scalar_dict
        )


def read_dict(
    dict_input,
    field,
    ghost_node,
    domain,
    control,
    scalar_dict=True
):
    value = None
    func = None
    input_file = None  # TODO: initialization from file
    if "type" not in dict_input:
        raise ValueError("type missing in field definition")
    dict_type = dict_input["type"]

    if dict_type == "fixed":
        if "value" not in dict_input:
            raise ValueError("value missing for fixed type field definition")
        value = dict_input["value"]
        if not scalar_dict and type(value) is list and len(value) == 2:
            value = np.array(value, dtype=control.precision)
        elif scalar_dict and type(value) is float or type(value) is int:
            value = control.precision(value)
        else:
            raise ValueError(
                "vector value must be a list (ux, uy)" +
                " and scalar value must be a float or int"
            )

    elif dict_type == "func":
        if "func" not in dict_input:
            raise ValueError("func missing for func type field definition")
        func = dict_input["func"]
        # TODO: implement some checks to see if function is valid
    else:
        # TODO: Input file type implementation
        raise ValueError("Unsupported velocity initialization")
    if scalar_dict:
        set_field_func = set_field_scalar
    else:
        set_field_func = set_field_vector
    set_field_func(
        domain,
        field,
        ghost_node,
        value=value,
        func=func,
        input_file=input_file
    )


def set_field_vector(
    domain,
    vector_field,
    ghost_node,
    value=None,
    func=None,
    input_file=None
):
    if value is not None:
        # vector_field[~ghost_node, :] = value
        vector_field[:, :] = value
    elif func is not None:
        for ind in range(domain.size):
            # if not ghost_node[ind]:
            i = ind // domain.shape[1]
            j = ind - i * domain.shape[1]
            i_local = i - 1
            j_local = j - 1
            i_global, j_global = local_to_global(
                i_local, j_local, domain.offset
            )
            vector_field[ind, 0], vector_field[ind, 1] =\
                func(i_global, j_global)
    elif input_file is not None:
        # TODO: not yet supported
        pass


def set_field_scalar(
    domain,
    scalar_field,
    ghost_node,
    value=None,
    func=None,
    input_file=None
):
    if value is not None:
        # scalar_field[~ghost_node] = value
        scalar_field[:] = value
    elif func is not None:
        for ind in range(domain.size):
            # if not ghost_node[ind]:
            i = ind // domain.shape[1]
            j = ind - i * domain.shape[1]
            i_local = i - 1
            j_local = j - 1
            i_global, j_global = local_to_global(
                i_local, j_local, domain.offset
            )
            scalar_field[ind] = func(i_global, j_global)
    elif input_file is not None:
        # TODO: not yet supported
        pass
