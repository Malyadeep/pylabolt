CONST_COLLISION_ARGS = {
    "proc_domain": ("size",),
    "lattice": ("cx", "cy", "weights", "no_of_directions",
                "inv_cs_2", "inv_cs_4"),
    "geometry.fields": ("solid", "ghost_node")
}


def get_collision_kernel_args(
    state,
    collision_config,
    physics_type
):
    scalar_physics, scalar_field = collision_config["scalar"]
    vector_physics, vector_field = collision_config["vector"]
    pre_collision_pop = collision_config["pre_collision_pop"]
    post_collision_pop = collision_config["post_collision_pop"]

    args_dict = {}
    for 

    CONST_COLLISION_ARGS
