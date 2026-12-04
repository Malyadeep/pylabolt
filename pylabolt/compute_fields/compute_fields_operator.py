from pylabolt.utils.helpers import print_log, deep_getattr
import pylabolt.compute_fields.compute_fields_kernels_cpu as\
    compute_fields_kernels_cpu
import pylabolt.compute_fields.compute_fields_kernels_gpu as\
    compute_fields_kernels_gpu


class ComputeFieldsOperator:
    def __init__(
        self,
        solver_config,
        state,
        verbose=True
    ):
        """
        Compute fields operator
        Attributes:

        """
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        print_log("Setting up compute fields operator...",
                  state.proc_domain.mpi_rank, verbose)
        self.solver_config = solver_config
        print_log("Setting up compute fields operator done!",
                  state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile compute fields kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        for physics_type in self.solver_config.physics:
            self.kernel_signatures.update({physics_type: {}})
            for moment_field in self.compute_fields_kernel[physics_type]:
                kernel =\
                    self.compute_fields_kernel[physics_type][moment_field]
                args = self.compute_fields_args[physics_type][moment_field]
                compile_args = backend.make_compile_args(args)
                if backend.backend_type == "cpu":
                    kernel(*compile_args)
                elif backend.backend_type == "gpu":
                    kernel[
                        backend.blocks,
                        backend.threads_per_block,
                        backend.numba_stream
                    ](*compile_args)
                self.kernel_signatures[physics_type].update({
                    kernel.__name__: set(kernel.signatures)
                })

        print_log("Compiled compute fields operator",
                  state.proc_domain.mpi_rank, verbose)

    def compute_fields_cpu(
        self,
        state,
        backend,
        physics={"fluid": ()}
    ):
        """
        Perform fields update on CPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            for current_field in physics[physics_type]:
                kernel =\
                    self.compute_fields_kernel[physics_type][current_field]
                args = self.compute_fields_args[physics_type][current_field]
                kernel(*args)

    def compute_fields_gpu(
        self,
        state,
        backend,
        physics={"fluid": ()}
    ):
        """
        Perform fields update on GPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            for current_field in physics[physics_type]:
                kernel =\
                    self.compute_fields_kernel[physics_type][current_field]
                args = self.compute_fields_args[physics_type][current_field]
                kernel[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*args)

    def get_kernel_args(
        self,
        state,
        backend,
        physics_type,
        field_pop,
        moment_list,
        moment_order,
        force_field,
        compute_fields_type
    ):
        suffix = ""
        if backend.backend_type == "gpu":
            suffix = "_device"

        kernel_args = ()
        for owner_name in CONST_MOMENT_ARGS[moment_order]:
            owner = deep_getattr(state, owner_name)
            owner_args = CONST_MOMENT_ARGS[moment_order][owner_name]
            kernel_args += tuple(
                getattr(owner, arg_name + suffix) for arg_name in owner_args
            )

        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + moment_list[0] + suffix
        ),)
        if moment_order == 1:
            if force_field is None:
                raise ValueError(
                    "For 1st moment compute force field is required\n"
                    "Check compute_fields_config in solver CONFIG"
                )
            kernel_args += (deep_getattr(
                state,
                physics_type + ".fields." + moment_list[1] + suffix
            ),)
            kernel_args += (deep_getattr(
                state,
                physics_type + ".fields." + force_field + suffix
            ),)
        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + field_pop + suffix
        ),)

        if compute_fields_type == "velocity_based" and moment_order == 0:
            kernel_args += (
                getattr(state.fluid.fields, "density" + suffix),
                getattr(state.phase.fields, "phase_field" + suffix),
                getattr(state.fluid.transport, "density_1" + suffix),
                getattr(state.fluid.transport, "density_2" + suffix),
            )

        return kernel_args

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for compute fields operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.compute_fields = self.compute_fields_cpu
            compute_fields_kernels_module = compute_fields_kernels_cpu
        elif backend.backend_type == "gpu":
            self.compute_fields = self.compute_fields_gpu
            compute_fields_kernels_module = compute_fields_kernels_gpu

        self.compute_fields_kernel = {}
        self.compute_fields_args = {}
        for physics_type in self.solver_config.physics:
            compute_fields_config = self.solver_config.\
                physics[physics_type]["compute_fields_config"]
            compute_fields_type = compute_fields_config["type"]
            self.compute_fields_kernel.update({physics_type: {}})
            self.compute_fields_args.update({physics_type: {}})
            moment_fields = compute_fields_config["moment_fields"]
            force_field = compute_fields_config["force"]
            for field_pop in moment_fields:
                moment_list = moment_fields[field_pop]
                for moment_order, field_name in enumerate(moment_list):
                    self.compute_fields_kernel[physics_type].update({
                        field_name: getattr(
                            compute_fields_kernels_module,
                            "moment_" + str(moment_order) + "_" +
                            compute_fields_type
                        )
                    })
                    kernel_args = self.get_kernel_args(
                        state,
                        backend,
                        physics_type,
                        field_pop,
                        moment_list,
                        moment_order,
                        force_field,
                        compute_fields_type
                    )
                    self.compute_fields_args[physics_type].update({
                        field_name: kernel_args
                    })

        print_log("Backend set for compute fields operator",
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
            compute_fields_kernels_module = compute_fields_kernels_cpu
        elif backend.backend_type == "gpu":
            compute_fields_kernels_module = compute_fields_kernels_gpu
        for physics_type in self.solver_config.physics:
            for kernel_name in self.kernel_signatures[physics_type]:
                kernel = getattr(compute_fields_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures[physics_type][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name} in"
                        f" compute fields operator compiled a new signature!"
                    )

        print_log("Kernel signatures verified for compute fields operator",
                  state.proc_domain.mpi_rank, verbose)


CONST_MOMENT_ARGS = {
    0: {
        "proc_domain": ("size",),
        "lattice": ("no_of_directions",),
        "geometry.fields": ("solid", "ghost_node")
    },
    1: {
        "control": ("float_min",),
        "proc_domain": ("size",),
        "lattice": ("cx", "cy", "no_of_directions",),
        "geometry.fields": ("solid", "ghost_node")
    }
}

CONST_AUXILLARY_ARGS = {
    "interpolate_linear": {
        "proc_domain": ("size",),
        "geometry.fields": ("solid", "ghost_node")
    }
}
