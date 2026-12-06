import numpy as np

import pylabolt.phase_field.wetting.kernels_cpu as kernels_cpu
import pylabolt.phase_field.wetting.kernels_gpu as kernels_gpu


class WettingOperator:
    def __init__(
        self,
        phase_field_config,
        solver_config,
        state
    ):
        """
        Wetting operator
        Attributes:

        """
        self.phase_field_config = phase_field_config
        self.solver_config = solver_config

    def apply_wetting_condition(
        self,
        state,
        backend
    ):
        """
        Apply wetting condition
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.snapshot_phase_field_kernel(
                *self.snapshot_phase_field_args
            )
            self.wetting_kernel(
                *self.wetting_args
            )
        if backend.backend_type == "gpu":
            self.snapshot_phase_field_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.snapshot_phase_field_args)
            self.wetting_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.wetting_args)

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile wetting operator kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        compile_args = backend.make_compile_args(
            self.snapshot_phase_field_args
        )
        if backend.backend_type == "cpu":
            self.snapshot_phase_field_kernel(*compile_args)
        elif backend.backend_type == "gpu":
            self.snapshot_phase_field_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*compile_args)

        self.kernel_signatures.update({
            self.snapshot_phase_field_kernel.__name__:
                set(self.snapshot_phase_field_kernel.signatures)
        })

        compile_args = backend.make_compile_args(
            self.wetting_args
        )
        if backend.backend_type == "cpu":
            self.wetting_kernel(*compile_args)
        elif backend.backend_type == "gpu":
            self.wetting_kernel[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*compile_args)

        self.kernel_signatures.update({
            self.wetting_kernel.__name__:
                set(self.wetting_kernel.signatures)
        })

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for wetting operator
        Args:

        Returns:

        """
        self.wetting_model = self.phase_field_config["wetting_model"]
        self.contact_angle = self.phase_field_config["contact_angle"] *\
            np.pi / 180
        self.phase_field_snapshot = np.zeros(
            state.proc_domain.size, dtype=state.control.precision
        )
        if backend.backend_type == "cpu":
            wetting_kernels_module = kernels_cpu
            suffix = ""
        elif backend.backend_type == "gpu":
            wetting_kernels_module = kernels_gpu
            suffix = "_device"
            self.contact_angle_device = backend.allocate_to_device(
                self.contact_angle
            )
            self.phase_field_snapshot_device = backend.allocate_to_device(
                self.phase_field_snapshot
            )

        # Setup snapshot kernel
        self.snapshot_phase_field_kernel = getattr(
            wetting_kernels_module,
            "snapshot_phase_field"
        )
        self.snapshot_phase_field_args = (
            getattr(state.proc_domain, "size" + suffix),
            getattr(state.phase.fields, "phase_field" + suffix),
            getattr(self, "phase_field_snapshot" + suffix)
        )

        # Setup wetting kernel
        self.wetting_kernel = getattr(
            wetting_kernels_module,
            "set_solid_phase_field_" + self.wetting_model
        )
        self.wetting_args = (
            getattr(state.proc_domain, "size" + suffix),
            getattr(state.proc_domain, "shape" + suffix),
            getattr(state.geometry.fields, "ghost_node" + suffix),
            getattr(state.geometry.fields, "solid_boundary" + suffix),
            getattr(state.geometry.fields, "surface_normals" + suffix),
            getattr(state.phase.fields, "phase_field" + suffix),
            getattr(self, "phase_field_snapshot" + suffix),
            getattr(state.phase.transport, "interface_width" + suffix),
            getattr(self, "contact_angle" + suffix)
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
                    f" wetting_operator compiled a new signature!"
                )
