import pylabolt.phase_field.forcing.kernels_cpu as kernels_cpu
import pylabolt.phase_field.forcing.kernels_gpu as kernels_gpu


class ForcingOperator:
    def __init__(
        self,
        phase_field_config,
        solver_config,
        state,
        force_operator,
        collision_operator
    ):
        """
        Phase field forcing operator
        Attributes:

        """
        self.phase_field_config = phase_field_config
        self.solver_config = solver_config
        self.force_operator = force_operator
        self.collision_operator = collision_operator

    def compute_force_field_cpu(
        self,
        state,
        backend,
        physics=[]
    ):
        """
        Compute force due to phase field on CPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            self.forcing_kernel[physics_type](
                *self.forcing_args[physics_type]
            )

    def compute_force_field_gpu(
        self,
        state,
        backend,
        physics=[]
    ):
        """
        Compute force due to phase field on GPU kernels
        Args:

        Returns:

        """
        for physics_type in physics:
            self.forcing_kernel[physics_type][
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](*self.forcing_args[physics_type])

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile phase field forcing operator kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        for physics_type in ["fluid", "phase"]:
            self.kernel_signatures.update({physics_type: {}})
            compile_args = backend.make_compile_args(
                self.forcing_args[physics_type]
            )
            if backend.backend_type == "cpu":
                self.forcing_kernel[physics_type](*compile_args)
            elif backend.backend_type == "gpu":
                self.forcing_kernel[physics_type][
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*compile_args)

            self.kernel_signatures[physics_type].update({
                self.forcing_kernel[physics_type].__name__:
                    set(self.forcing_kernel[physics_type].signatures)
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
            self.compute_force_field = self.compute_force_field_cpu
            forcing_kernels_module = kernels_cpu
            suffix = ""
        elif backend.backend_type == "gpu":
            self.compute_force_field = self.compute_force_field_gpu
            forcing_kernels_module = kernels_gpu
            suffix = "_device"

        self.forcing_kernel = {}
        self.forcing_args = {}

        # Fluid forcing kernel
        self.forcing_kernel.update({
            "fluid": getattr(
                forcing_kernels_module,
                "force_fluid_" +
                self.collision_operator.collision_model["fluid"] + "_" +
                self.phase_field_config["viscosity_interpolation"] + "_" +
                self.phase_field_config["surface_tension_model"]
            )
        })
        kernel_args = (
            getattr(state.proc_domain, "size" + suffix),
            getattr(state.lattice, "cx" + suffix),
            getattr(state.lattice, "cy" + suffix),
            getattr(state.lattice, "weights" + suffix),
            getattr(state.lattice, "no_of_directions" + suffix),
            getattr(state.lattice, "cs" + suffix),
            getattr(state.lattice, "inv_cs_2" + suffix),
            getattr(state.lattice, "inv_cs_4" + suffix),
            getattr(state.geometry.fields, "solid" + suffix),
            getattr(state.geometry.fields, "ghost_node" + suffix),
            getattr(self.force_operator, "gravity" + suffix),
            getattr(state.phase.transport, "interface_width" + suffix),
            getattr(state.fluid.transport, "surface_tension" + suffix),
            getattr(state.fluid.transport, "density_1" + suffix),
            getattr(state.fluid.transport, "density_2" + suffix),
            getattr(state.fluid.transport, "kin_visc_1" + suffix),
            getattr(state.fluid.transport, "kin_visc_2" + suffix),
            getattr(state.fluid.fields, "kin_visc" + suffix),
            getattr(state.fluid.fields, "density" + suffix),
            getattr(state.fluid.fields, "pressure" + suffix),
            getattr(state.fluid.fields, "velocity" + suffix),
            getattr(state.fluid.fields, "force_field_fluid" + suffix),
            getattr(state.fluid.fields, "viscous_correction_force" + suffix),
            getattr(state.fluid.fields, "pressure_correction_force" + suffix),
            getattr(state.fluid.fields, "surface_tension_force" + suffix),
            getattr(state.fluid.fields, "pop_fluid_new" + suffix),
            getattr(state.phase.fields, "phase_field" + suffix),
            getattr(state.phase.fields, "grad_phase_field" + suffix),
            getattr(state.phase.fields, "lap_phase_field" + suffix)
        )
        self.forcing_args.update({
            "fluid": kernel_args
        })

        # Phase forcing kernel
        self.forcing_kernel.update({
            "phase": getattr(forcing_kernels_module, "force_phase")
        })
        kernel_args = (
            getattr(state.control, "float_min" + suffix),
            getattr(state.proc_domain, "size" + suffix),
            getattr(state.lattice, "cs_2" + suffix),
            getattr(state.geometry.fields, "solid" + suffix),
            getattr(state.geometry.fields, "ghost_node" + suffix),
            getattr(state.phase.transport, "interface_width" + suffix),
            getattr(state.phase.fields, "phase_field" + suffix),
            getattr(state.phase.fields, "grad_phase_field" + suffix),
            getattr(state.phase.fields, "force_field_phase" + suffix)
        )
        self.forcing_args.update({
            "phase": kernel_args
        })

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
            forcing_kernels_module = kernels_cpu
        elif backend.backend_type == "gpu":
            forcing_kernels_module = kernels_gpu
        for physics_type in self.solver_config.physics:
            for kernel_name in self.kernel_signatures[physics_type]:
                kernel = getattr(forcing_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures[physics_type][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name} in phase_field."
                        f"forcing_operator compiled a new signature!"
                    )
