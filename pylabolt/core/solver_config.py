from pylabolt.utils.helpers import print_log

SUPPORTED_EQUILIBRIUM_MODELS = (
    "density_based_second_order",
    "velocity_based_second_order"
)
SUPPORTED_COLLISION_MODELS = ("BGK", "MRT")
SUPPORTED_FORCING_MODELS = (None, "guo_linear", "guo_second_order")
SUPPORTED_STREAMING_TYPE = ("scalar_based", "no_scalar_based")
SUPPORTED_BOUNDARY_CONDITION_TYPE = ("density_based", "no_density_based")
SUPPORTED_COMPUTE_FIELDS_TYPE = ("density_based", "velocity_based")
SUPPORTED_OBSTACLE_KERNELS_TYPE = ("single_phase", "multi_phase")


class SolverConfig:
    def __init__(
        self,
        solver_config,
        comm,
        mpi_rank
    ):
        self.solver_config = solver_config
        try:
            self.read_solver_config()
        except Exception as e:
            print_log("-" * 80, mpi_rank, verbose=True)
            print_log("DEVELOPER ERROR!", mpi_rank, verbose=True)
            print_log(str(e), mpi_rank, verbose=True)
            comm.Abort()

    def read_solver_config(self):
        for required_key in (
            "solver_name",
            "physics",
            "obstacle_kernels_type",
            "save_fields",
            "residue_fields"
        ):
            if required_key not in self.solver_config:
                raise ValueError(required_key + " missing in solver config")
        self.name = self.solver_config["solver_name"]
        self.physics_config = self.solver_config["physics"]
        self.obstacle_kernels_type =\
            self.solver_config["obstacle_kernels_type"]
        self.save_fields = self.solver_config["save_fields"]
        self.residue_fields = self.solver_config["residue_fields"]
        self.read_physics_config()

    def read_physics_config(self):
        self.physics = {}
        for physics_type in self.physics_config:
            for required_key in (
                "fields",
                "transport",
                "equilibrium_models",
                "forcing_models",
                "collision_models",
                "collision_config",
                "streaming_type",
                "streaming_config",
                "boundary_condition_type",
                "compute_fields_config"
            ):
                if required_key not in self.physics_config[physics_type]:
                    raise ValueError(
                        required_key + " missing in solver config"
                    )
            current_physics = self.physics_config[physics_type]
            self.physics.update({physics_type: {}})
            self.validate_fields(
                current_physics["fields"],
                physics_type
            )
            self.validate_transport(
                current_physics["transport"],
                physics_type)
            self.validate_equilibrium_models(
                current_physics["equilibrium_models"],
                physics_type
            )
            self.validate_forcing_models(
                current_physics["forcing_models"],
                physics_type
            )
            self.validate_collision_models(
                current_physics["collision_models"],
                physics_type
            )
            self.validate_collision_config(
                current_physics["collision_config"],
                physics_type
            )
            self.validate_streaming_type(
                current_physics["streaming_type"],
                physics_type
            )
            self.validate_streaming_config(
                current_physics["streaming_config"],
                physics_type
            )
            self.validate_boundary_condition_type(
                current_physics["boundary_condition_type"],
                physics_type
            )
            self.validate_compute_fields_config(
                current_physics["compute_fields_config"],
                physics_type
            )

    def validate_fields(
        self,
        fields,
        physics_type
    ):
        if not isinstance(fields, dict):
            raise ValueError("fields in physics definition must be a dict")
        self.fields_list = []
        for field in fields:
            field_config = fields[field]
            if not isinstance(field_config, tuple):
                raise ValueError(
                    "Each field config must be a tuple of the form:"
                    " (dtype, no_of_components)"
                )
            if field_config[0] != "float":
                raise ValueError("Physics fields must be of type float")
            if field_config[1] not in ("dim", "lattice_directions", None):
                raise ValueError(
                    "no_of_components in field config must be a"
                    " positive integer"
                )
            self.fields_list.append(field)
        self.physics[physics_type]["fields"] = fields

    def validate_transport(
        self,
        transport,
        physics_type
    ):
        if not isinstance(transport, dict):
            raise ValueError("transport in physics definition must be a dict")
        self.transport_params_list = []
        for param in transport:
            if transport[param] != "float":
                raise ValueError("Transport parameter must be of type float")
            self.transport_params_list.append(transport[param])
        self.physics[physics_type]["transport"] = transport

    def validate_equilibrium_models(
        self,
        equilibrium_models,
        physics_type
    ):
        if not isinstance(equilibrium_models, tuple):
            raise ValueError(
                "equilibrium models in physics definition must be a tuple"
            )
        for model in equilibrium_models:
            if model not in SUPPORTED_EQUILIBRIUM_MODELS:
                raise ValueError(
                    model + " is not a supported equilibrium model"
                )
        self.physics[physics_type]["equilibrium_models"] = equilibrium_models

    def validate_forcing_models(
        self,
        forcing_models,
        physics_type
    ):
        if not isinstance(forcing_models, tuple):
            raise ValueError(
                "forcing models in physics definition must be a tuple"
            )
        for model in forcing_models:
            if model not in SUPPORTED_FORCING_MODELS:
                raise ValueError(
                    model + " is not a supported forcing model"
                )
        self.physics[physics_type]["forcing_models"] = forcing_models

    def validate_collision_models(
        self,
        collision_models,
        physics_type
    ):
        if not isinstance(collision_models, tuple):
            raise ValueError(
                "collision models in physics definition must be a tuple"
            )
        for model in collision_models:
            if model not in SUPPORTED_COLLISION_MODELS:
                raise ValueError(
                    model + " is not a supported collision model"
                )
        self.physics[physics_type]["collision_models"] = collision_models

    def validate_collision_config(
        self,
        collision_config,
        physics_type
    ):
        # TODO: Write validation logic
        self.physics[physics_type]["collision_config"] = collision_config

    def validate_streaming_type(
        self,
        streaming_type,
        physics_type
    ):
        if streaming_type not in SUPPORTED_STREAMING_TYPE:
            raise ValueError(
                streaming_type + " is not a supported streaming type"
            )
        self.physics[physics_type]["streaming_type"] = streaming_type

    def validate_streaming_config(
        self,
        streaming_config,
        physics_type
    ):
        # TODO: Write validation logic
        self.physics[physics_type]["streaming_config"] = streaming_config

    def validate_boundary_condition_type(
        self,
        boundary_condition_type,
        physics_type
    ):
        if boundary_condition_type not in SUPPORTED_BOUNDARY_CONDITION_TYPE:
            raise ValueError(
                boundary_condition_type +
                " is not a supported boundary condition type"
            )
        self.physics[physics_type]["boundary_condition_type"] =\
            boundary_condition_type

    def validate_compute_fields_config(
        self,
        compute_fields_config,
        physics_type
    ):
        # if not isinstance(compute_fields_config, dict):
        #     raise ValueError(
        #         "compute fields config in physics definition must be a dict"
        #     )
        # for required_key in (
        #     "type",
        #     "moment_fields"
        # ):
        #     if required_key not in compute_fields_config:
        #         raise ValueError(
        #             required_key + " missing in compute_fields_config"
        #         )
        # moment_fields_dict = compute_fields_config["moment_fields"]
        # for field in moment_fields_dict:
        #     field_config = moment_fields_dict[field]
        #     if not isinstance(field_config, tuple):
        #         raise ValueError(
        #             "Each field config must be a tuple of the form:"
        #             " (distribution, moment)"
        #         )
        #     if field_config[0] not in self.fields_list:
        #         raise ValueError(
        #             "Distribution whose moment must be taken"
        #             " does not exist in fields list"
        #         )
        #     if not (isinstance(field_config[1], int) and
        #             field_config[1] in (0, 1)):
        #         raise ValueError(
        #             "moment in compute fields must be integer and 0 or 1"
        #         )
        self.physics[physics_type]["compute_fields_config"] =\
            compute_fields_config
