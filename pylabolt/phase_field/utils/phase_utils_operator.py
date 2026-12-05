import pylabolt.phase_field.utils.kernels_cpu as kernels_cpu
import pylabolt.phase_field.utils.kernels_gpu as kernels_gpu


class PhaseUtilsOperator:
    def __init__(
        self,
        solver_config,
        state
    ):
        """
        Phase field utils operator
        Attributes:

        """
        self.solver_config = solver_config

    def compute_phase_field_gradient(
        self,
        state,
        backend
    ):
        """
        Compute phase field gradient on CPU kernels
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.grad_phase_field_kernel(
                *self.grad_phase_field_args
            )
        if backend.backend_type == "gpu":
            self.grad_phase_field_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.grad_phase_field_args)

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile phase field utils operator kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        compile_args = backend.make_compile_args(
            self.grad_phase_field_args
        )
        if backend.backend_type == "cpu":
            self.grad_phase_field_kernel(*compile_args)
        elif backend.backend_type == "gpu":
            self.grad_phase_field_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*compile_args)

        self.kernel_signatures.update({
            self.grad_phase_field_kernel.__name__:
                set(self.grad_phase_field_kernel.signatures)
        })

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for phase field forcing operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            utils_kernels_module = kernels_cpu
            suffix = ""
        elif backend.backend_type == "gpu":
            utils_kernels_module = kernels_gpu
            suffix = "_device"

        # Setup phase field gradient kernels
        self.grad_phase_field_kernel = getattr(
            utils_kernels_module,
            "compute_phase_field_gradient"
        )
        self.grad_phase_field_args = (
            getattr(state.proc_domain, "size" + suffix),
            getattr(state.proc_domain, "shape" + suffix),
            getattr(state.lattice, "cx" + suffix),
            getattr(state.lattice, "cy" + suffix),
            getattr(state.lattice, "weights" + suffix),
            getattr(state.lattice, "no_of_directions" + suffix),
            getattr(state.lattice, "inv_cs_2" + suffix),
            getattr(state.geometry.fields, "solid" + suffix),
            getattr(state.geometry.fields, "ghost_node" + suffix),
            getattr(state.phase.fields, "phase_field" + suffix),
            getattr(state.phase.fields, "grad_phase_field" + suffix),
            getattr(state.phase.fields, "lap_phase_field" + suffix)
        )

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
            utils_kernels_module = kernels_cpu
        elif backend.backend_type == "gpu":
            utils_kernels_module = kernels_gpu
        for kernel_name in self.kernel_signatures:
            kernel = getattr(utils_kernels_module, kernel_name)
            if (set(kernel.signatures) !=
                    self.kernel_signatures[kernel_name]):
                raise RuntimeError(
                    f"Developer error! {kernel_name} in"
                    f" phase_utils_operator compiled a new signature!"
                )
