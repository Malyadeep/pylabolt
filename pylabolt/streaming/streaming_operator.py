from pylabolt.utils.helpers import print_log, deep_getattr
import pylabolt.streaming.streaming_kernels_cpu as streaming_kernels_cpu
import pylabolt.streaming.streaming_kernels_gpu as streaming_kernels_gpu


class StreamingOperator:
    def __init__(
        self,
        solver_config,
        state,
        verbose=True
    ):
        """
        Streaming operator
        Attributes:

        """
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        print_log("Setting up streaming operator...",
                  state.proc_domain.mpi_rank, verbose)
        self.solver_config = solver_config
        print_log("Setting up streaming operator done!",
                  state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile streaming kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        if state.fluid:
            compile_args = backend.make_compile_args(self.streaming_args_fluid)
            if backend.backend_type == "cpu":
                self.streaming_kernel_fluid(*compile_args)
            elif backend.backend_type == "gpu":
                self.streaming_kernel_fluid[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*compile_args)

            self.kernel_signatures.update({
                self.streaming_kernel_fluid.__name__:
                    set(self.streaming_kernel_fluid.signatures)
            })

        elif state.phase:
            compile_args = backend.make_compile_args(self.streaming_args_phase)
            if backend.backend_type == "cpu":
                self.streaming_kernel_phase(*compile_args)
            elif backend.backend_type == "gpu":
                self.streaming_kernel_phase[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*compile_args)

            self.kernel_signatures.update({
                self.streaming_kernel_phase.__name__:
                    set(self.streaming_kernel_phase.signatures)
            })

        print_log("Compiled streaming operator",
                  state.proc_domain.mpi_rank, verbose)

    def stream_cpu(
        self,
        state,
        backend,
        fluid=False,
        phase=False
    ):
        """
        Perform streaming operation on CPU kernels
        Args:

        Returns:

        """
        if fluid:
            self.streaming_kernel_fluid(*self.streaming_args_fluid)

        if phase:
            self.streaming_kernel_phase(*self.streaming_args_phase)

    def stream_gpu(
        self,
        state,
        backend,
        fluid=False,
        phase=False
    ):
        """
        Perform streaming operation on GPU kernels
        Args:

        Returns:

        """
        if fluid:
            self.streaming_kernel_fluid[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.streaming_args_fluid)

        if phase:
            self.streaming_kernel_phase[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.streaming_args_phase)

    def get_kernel_args(
        self,
        state,
        backend,
        physics_type
    ):
        streaming_config =\
            self.solver_config.physics[physics_type]["streaming_config"]
        scalar_field = streaming_config["scalar"]
        pre_streaming_pop = streaming_config["pre_streaming_pop"]
        post_streaming_pop = streaming_config["post_streaming_pop"]
        suffix = ""
        if backend.backend_type == "gpu":
            suffix = "_device"

        kernel_args = ()
        for owner_name in CONST_STREAMING_ARGS:
            owner = deep_getattr(state, owner_name)
            owner_args = CONST_STREAMING_ARGS[owner_name]
            kernel_args += tuple(
                getattr(owner, arg_name + suffix) for arg_name in owner_args
            )

        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + scalar_field + suffix
        ),)
        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + pre_streaming_pop + suffix
        ),)
        kernel_args += (deep_getattr(
            state,
            physics_type + ".fields." + post_streaming_pop + suffix
        ),)

        return kernel_args

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for streaming operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.stream = self.stream_cpu
            streaming_kernels_module = streaming_kernels_cpu
        elif backend.backend_type == "gpu":
            self.stream = self.stream_gpu
            streaming_kernels_module = streaming_kernels_gpu

        self.streaming_kernel = {}
        self.streaming_args = {}
        for physics_type in self.solver_config.physics:
            # Streaming kernel
            kernel_name = (
                self.solver_config.physics[physics_type]["streaming_type"] +
                "_kernel"
            )
            kernel_args = self.get_kernel_args(
                state,
                backend,
                physics_type
            )
            self.streaming_kernel.update({
                physics_type: getattr(
                    streaming_kernels_module, kernel_name
                )
            })
            self.streaming_args.update({
                physics_type: kernel_args
            })

        print_log("Backend set for streaming operator",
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
            streaming_kernels_module = streaming_kernels_cpu
        elif backend.backend_type == "gpu":
            streaming_kernels_module = streaming_kernels_gpu
        for kernel_name in self.kernel_signatures:
            kernel = getattr(streaming_kernels_module, kernel_name)
            if (set(kernel.signatures) !=
                    self.kernel_signatures[kernel_name]):
                raise RuntimeError(
                    f"Developer error! {kernel_name} in"
                    f" streaming operator compiled a new signature!"
                )

        print_log("Kernel signatures verified for streaming operator",
                  state.proc_domain.mpi_rank, verbose)


CONST_STREAMING_ARGS = {
    "proc_domain": ("size", "shape"),
    "lattice": ("cx", "cy", "weights", "no_of_directions",
                "inv_cs_2"),
    "geometry.fields": ("solid", "ghost_node"),
    "obstacle.fields": ("solid_velocity",)
}
