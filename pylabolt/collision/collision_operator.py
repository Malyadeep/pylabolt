import numpy as np

from pylabolt.utils.helpers import print_log, deep_getattr
import pylabolt.collision.collision_kernels_cpu as collision_kernels_cpu
import pylabolt.collision.equilibrium_kernels_cpu as equilibrium_kernels_cpu
import pylabolt.collision.collision_kernels_gpu as collision_kernels_gpu
import pylabolt.collision.equilibrium_kernels_gpu as equilibrium_kernels_gpu


class CollisionOperator:
    def __init__(
        self,
        simulation,
        solver_config,
        state,
        comm,
        verbose=True
    ):
        """
        Collision operator
        Attributes:

        """
        try:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
            print_log("Setting up collision operator...\n",
                      state.proc_domain.mpi_rank, verbose)
            if not hasattr(simulation, "collision_dict"):
                raise ValueError(
                    "collision_dict not found in simulation.py file"
                )
            self.solver_config = solver_config
            self.collision_dict = simulation.collision_dict
            self.read_collision_dict(state, verbose=verbose)
            print_log("\nSetting up collision operator done!",
                      state.proc_domain.mpi_rank, verbose)
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        except Exception as e:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose=True)
            print_log("FATAL ERROR!", state.proc_domain.mpi_rank, verbose=True)
            print_log(str(e), state.proc_domain.mpi_rank, verbose=True)
            comm.Abort()

    def read_collision_dict(
        self,
        state,
        verbose=True
    ):
        """
        Read collision dict and set collision kernels
        Args:

        Returns:

        """
        self.collision_model = {}
        self.equilibrium_model = {}
        self.forcing_model = {}
        self.omega = {}
        self.collision_params = {}
        self.collision_param_names = {}
        for physics_type in self.solver_config.physics:
            if physics_type not in self.collision_dict:
                raise ValueError(f"{physics_type} missing in collision_dict")
            physics_dict = self.collision_dict[physics_type]
            config = {
                "collision_required": False,
                "equilibrium_required": False,
                "forcing_required": False
            }
            for key in ["collision", "equilibrium", "forcing"]:
                value = self.solver_config.physics[
                    physics_type
                ][key + "_models"]
                if value is not None:
                    config[key + "_required"] = True
                if value is not None and (key + "_model") not in physics_dict:
                    raise ValueError(
                        f"{key} missing in {physics_type}: collision_dict"
                    )
            for key in ["collision", "equilibrium", "forcing"]:
                model_dict = getattr(self, key + "_model")
                value = self.solver_config.physics[
                    physics_type
                ][key + "_models"]
                if config[key + "_required"]:
                    user_input = physics_dict[key + "_model"]
                    if (user_input not in value):
                        raise ValueError(
                            f"Unsupported fluid {key} model: {user_input}"
                            "\nAvailable models: " + str(value)
                        )
                    model_dict[physics_type] = user_input
                else:
                    model_dict[physics_type] = None

            if "relaxation_param" not in physics_dict:
                raise ValueError(
                    f"relaxation_param missing in {physics_type}:"
                    f" collision_dict"
                )
            relaxation_param = physics_dict["relaxation_param"]
            if (not isinstance(relaxation_param, tuple) and
                    len(relaxation_param) != 2):
                raise ValueError(
                    "relaxation_param must be a tuple with entry: " +
                    "(type of parameter, parameter name)"
                )
            relaxation_param_type, relaxation_param_name = relaxation_param
            physics_object = getattr(state, physics_type)
            if relaxation_param_type == "transport":
                if not hasattr(
                    physics_object.transport,
                    relaxation_param_name
                ):
                    raise ValueError(
                        f"{relaxation_param_name} not a transport entry"
                        f" for physics type: {physics_type} in collision_dict"
                    )
                relaxation_param = getattr(
                    physics_object.transport,
                    relaxation_param_name
                )
            elif relaxation_param_type == "fields":
                if not hasattr(
                    physics_object.fields,
                    relaxation_param_name
                ):
                    raise ValueError(
                        f"{relaxation_param_name} not a field entry"
                        f" for physics type: {physics_type} in collision_dict"
                    )
                relaxation_param = getattr(
                    physics_object.fields,
                    relaxation_param_name
                )
            else:
                raise ValueError(
                    f"Unsupported relaxation parameter type"
                    f" {relaxation_param_type} for physics type:"
                    f" {physics_type} in collision_dict"
                )
            tau = relaxation_param * state.lattice.inv_cs_2 + 0.5
            self.omega.update({physics_type: 1 / tau})
            # if self.collision_model[physics_type] == "MRT":
            #     self.setup_MRT_params(state, self.omega[physics_type])
            self.collision_params[physics_type] = tuple([
                self.omega[physics_type],
                relaxation_param
            ])
            self.collision_param_names[physics_type] = tuple([
                "omega",
                physics_type + "." + relaxation_param_type + "." +
                relaxation_param_name
            ])

        self.log_collision_operator_data(state, verbose=verbose)

    def setup_MRT_params(
        self,
        state,
        omega_value
    ):
        """
        Sets up MRT matrices
        These matrices are written for readibility and information
        In the kernels however, the collision process is hardcoded
        to a large extent based on these matrices, to maximise performance
        Args:

        Returns:

        """
        self.M = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [-4, -1, -1, -1, -1, 2, 2, 2, 2],
            [4, -2, -2, -2, -2, 1, 1, 1, 1],
            [0, 1, 0, -1, 0, 1, -1, -1, 1],
            [0, -2, 0, 2, 0, 1, -1, -1, 1],
            [0, 0, 1, 0, -1, 1, 1, -1, -1],
            [0, 0, -2, 0, 2, 1, 1, -1, -1],
            [0, 1, -1, 1, -1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, -1, 1, -1]
        ], dtype=state.control.precision)
        self.inv_M = np.linalg.inv(self.M)
        self.diag_vec = np.array(
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, omega_value, omega_value],
            dtype=state.control.precision
        )
        self.S = np.diag(self.diag_vec, k=0)
        self.pre_factor_mat = np.matmul(np.matmul(self.inv_M, self.S), self.M)
        self.inv_pre_factor_mat = np.linalg.inv(self.pre_factor_mat)

    def log_collision_operator_data(
        self,
        state,
        verbose=False
    ):
        """
        Prints user-defined collision-equilibrium model
        Args:

        Returns:

        """
        for physics_type in self.solver_config.physics:
            print_log(
                f"{f'{physics_type} collision model':<30}: "
                f"{self.collision_model[physics_type]}",
                state.proc_domain.mpi_rank, verbose=verbose
            )
            print_log(
                f"{f'{physics_type} equilibrium model':<30}: "
                f"{self.equilibrium_model[physics_type]}",
                state.proc_domain.mpi_rank, verbose=verbose
            )
            print_log(
                f"{f'{physics_type} forcing model':<30}: "
                f"{self.forcing_model[physics_type]}",
                state.proc_domain.mpi_rank, verbose=verbose
            )

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile collision kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        for physics_type in self.solver_config.physics:
            self.kernel_signatures.update({physics_type: {}})
            compile_args = backend.make_compile_args(
                self.collision_args[physics_type]
            )
            if backend.backend_type == "cpu":
                self.collision_kernel[physics_type](*compile_args)
            elif backend.backend_type == "gpu":
                self.collision_kernel[physics_type][
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*compile_args)

            compile_args = backend.make_compile_args(
                self.initialize_args[physics_type]
            )
            if backend.backend_type == "cpu":
                self.initialize_kernel[physics_type](*compile_args)
            elif backend.backend_type == "gpu":
                self.initialize_kernel[physics_type][
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*compile_args)

            self.kernel_signatures[physics_type].update({
                "collision": {
                    self.collision_kernel[physics_type].__name__:
                        set(self.collision_kernel[physics_type].signatures)
                },
                "initialize": {
                    self.initialize_kernel[physics_type].__name__:
                        set(self.initialize_kernel[physics_type].signatures)
                }
            })

        print_log("Compiled collision operator",
                  state.proc_domain.mpi_rank, verbose)

    def collide_cpu(
        self,
        state,
        backend,
        physics=[]
    ):
        """
        Perform collision operation on CPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            self.collision_kernel[physics_type](
                *self.collision_args[physics_type]
            )

    def collide_gpu(
        self,
        state,
        backend,
        physics=()
    ):
        """
        Perform collision operation on GPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            self.collision_kernel[physics_type][
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.collision_args[physics_type])

    def initialize_pop(
        self,
        state,
        backend,
        physics=()
    ):
        """
        Initialize populations to their equilibrium values
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            for physics_type in physics:
                self.initialize_kernel[physics_type](
                    *self.initialize_args[physics_type]
                )
        elif backend.backend_type == "gpu":
            for physics_type in physics:
                self.initialize_kernel[physics_type][
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *self.initialize_args[physics_type]
                )

    def get_kernel_args(
        self,
        state,
        backend,
        physics_type,
        collision=False
    ):
        collision_config =\
            self.solver_config.physics[physics_type]["collision_config"]
        scalar_physics, scalar_field = collision_config["scalar"]
        vector_physics, vector_field = collision_config["vector"]
        force_physics, force_field = collision_config["force"]
        pre_collision_pop = collision_config["pre_collision_pop"]
        post_collision_pop = collision_config["post_collision_pop"]
        suffix = ""
        if backend.backend_type == "gpu":
            suffix = "_device"

        kernel_args = ()
        for owner_name in CONST_COLLISION_ARGS:
            owner = deep_getattr(state, owner_name)
            owner_args = CONST_COLLISION_ARGS[owner_name]
            kernel_args += tuple(
                getattr(owner, arg_name + suffix) for arg_name in owner_args
            )

        kernel_args += (deep_getattr(
            state,
            scalar_physics + ".fields." + scalar_field + suffix
        ),)
        kernel_args += (deep_getattr(
            state,
            vector_physics + ".fields." + vector_field + suffix
        ),)
        if collision:
            kernel_args += (deep_getattr(
                state,
                force_physics + ".fields." + force_field + suffix
            ),)
        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + post_collision_pop + suffix
        ),)
        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + pre_collision_pop + suffix
        ),)

        if collision:
            collision_params = getattr(self, "collision_params" + suffix)
            kernel_args += collision_params[physics_type]
        return kernel_args

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for collision operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.collide = self.collide_cpu
            collision_kernels_module = collision_kernels_cpu
            equilibrium_kernels_module = equilibrium_kernels_cpu
        elif backend.backend_type == "gpu":
            self.collide = self.collide_gpu
            collision_kernels_module = collision_kernels_gpu
            equilibrium_kernels_module = equilibrium_kernels_gpu
            self.omega_device = {}
            self.collision_params_device = {}
            for physics_type in self.solver_config.physics:
                self.omega_device.update({
                    physics_type: backend.allocate_to_device(
                        self.omega[physics_type]
                    )
                })
                params = []
                for param in self.collision_param_names[physics_type]:
                    if param == "omega":
                        params.append(backend.allocate_to_device(
                            self.collision_params[physics_type][0]
                        ))
                    else:
                        params.append(
                            deep_getattr(
                                state,
                                param + "_device"
                            )
                        )
                self.collision_params_device.update({
                    physics_type: tuple(params)
                })

        self.collision_kernel = {}
        self.collision_args = {}
        self.equilibrium_kernel = {}
        self.initialize_kernel = {}
        self.initialize_args = {}
        for physics_type in self.solver_config.physics:
            # Collision kernel
            kernel_name = (
                self.collision_model[physics_type] + "_" +
                self.equilibrium_model[physics_type] + "_" +
                str(self.forcing_model[physics_type])
            )
            kernel_args = self.get_kernel_args(
                state,
                backend,
                physics_type,
                collision=True
            )

            self.collision_kernel.update({
                physics_type: getattr(
                    collision_kernels_module, kernel_name
                )
            })
            self.collision_args.update({
                physics_type: kernel_args
            })

            # Equilibrium kernel
            self.equilibrium_kernel.update({
                physics_type: getattr(
                    equilibrium_kernels_module,
                    "equilibrium_" + self.equilibrium_model[physics_type]
                )
            })

            # Initialization kernel
            kernel_name = (
                "initialize_pop_" +
                self.equilibrium_model[physics_type]
            )
            kernel_args = self.get_kernel_args(
                state,
                backend,
                physics_type,
                collision=False
            )

            self.initialize_kernel.update({
                physics_type: getattr(
                    equilibrium_kernels_module, kernel_name
                )
            })
            self.initialize_args.update({
                physics_type: kernel_args
            })

        print_log("Backend set for collision operator",
                  state.proc_domain.mpi_rank, verbose)

    def verify_kernel_signatures(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Debug function: Verifies if compiled kernel signatures
        changed or not. Detects recompilation
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            collision_kernels_module = collision_kernels_cpu
            equilibrium_kernels_module = equilibrium_kernels_cpu
        elif backend.backend_type == "gpu":
            collision_kernels_module = collision_kernels_gpu
            equilibrium_kernels_module = equilibrium_kernels_gpu
        for physics_type in self.solver_config.physics:
            for kernel_name in self.kernel_signatures[physics_type]["collision"]:
                kernel = getattr(collision_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures[physics_type]
                        ["collision"][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name} in"
                        f" collision operator compiled a new signature!"
                    )
            for kernel_name in self.kernel_signatures[physics_type]["initialize"]:
                kernel = getattr(equilibrium_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures[physics_type]
                        ["initialize"][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name} in"
                        f" collision operator compiled a new signature!"
                    )
        print_log("Kernel signatures verified for collision operator",
                  state.proc_domain.mpi_rank, verbose)


CONST_COLLISION_ARGS = {
    "proc_domain": ("size",),
    "lattice": ("cx", "cy", "weights", "no_of_directions",
                "inv_cs_2", "inv_cs_4"),
    "geometry.fields": ("solid", "ghost_node")
}
