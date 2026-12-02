import numpy as np
from numba import cuda

from pylabolt.utils.helpers import print_log, deep_getattr
import pylabolt.boundary.fluid_boundary_kernels_cpu as fluid_kernels_cpu
import pylabolt.boundary.phase_boundary_kernels_cpu as phase_kernels_cpu
import pylabolt.obstacle.force_torque.kernels_cpu as force_torque_kernels_cpu
import pylabolt.boundary.fluid_boundary_kernels_gpu as fluid_kernels_gpu
import pylabolt.boundary.phase_boundary_kernels_gpu as phase_kernels_gpu
import pylabolt.obstacle.force_torque.kernels_gpu as force_torque_kernels_gpu


class BoundaryOperator:
    def __init__(
        self,
        solver_config,
        state,
        verbose=True
    ):
        """
        Boundary condition operator
        Attributes:

        """
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        print_log("Setting up boundary condition operator...",
                  state.proc_domain.mpi_rank, verbose)
        self.no_of_boundaries = len(state.boundary.boundary_elements)
        self.solver_config = solver_config
        print_log("Setting up boundary condition operator done!",
                  state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile boundary condition kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        if state.fluid:
            self.kernel_signatures.update({"fluid": {}})
            for itr in range(self.no_of_boundaries):
                kernel_fluid = self.boundary_kernels_fluid[itr]
                if kernel_fluid is not None:
                    compile_args = backend.make_compile_args(
                        self.boundary_args_fluid[itr]
                    )
                    if backend.backend_type == "cpu":
                        kernel_fluid(*compile_args)
                    elif backend.backend_type == "gpu":
                        kernel_fluid[
                            backend.boundary_blocks,
                            backend.boundary_threads_per_block,
                            backend.numba_stream
                        ](*compile_args)

                    self.kernel_signatures["fluid"].update({
                        self.boundary_kernels_fluid[itr].__name__:
                            set(self.boundary_kernels_fluid[itr].signatures)
                    })

        if state.phase:
            self.kernel_signatures.update({"phase": {}})
            for itr in range(self.no_of_boundaries):
                kernel_phase = self.boundary_kernels_phase[itr]
                if kernel_phase is not None:
                    compile_args = backend.make_compile_args(
                        self.boundary_args_phase[itr]
                    )
                    if backend.backend_type == "cpu":
                        kernel_phase(*compile_args)
                    elif backend.backend_type == "gpu":
                        kernel_phase[
                            backend.boundary_blocks,
                            backend.boundary_threads_per_block,
                            backend.numba_stream
                        ](*compile_args)

                    self.kernel_signatures["phase"].update({
                        self.boundary_kernels_phase[itr].__name__:
                            set(self.boundary_kernels_phase[itr].signatures)
                    })

        if state.boundary.compute_force:
            self.kernel_signatures.update({"force": {}})
            for itr in range(self.no_of_boundaries):
                boundary_element = state.boundary.boundary_elements[itr]
                if boundary_element.wall:
                    compile_args = backend.make_compile_args(
                        self.boundary_force_args[itr]
                    )
                    if backend.backend_type == "cpu":
                        self.compute_force_kernel(
                            *compile_args
                        )
                    elif backend.backend_type == "gpu":
                        self.compute_force_kernel[
                            backend.reduce_blocks,
                            backend.reduce_threads_per_block
                        ](
                            *compile_args,
                            self.partial_force_device
                        )
                        self.reduce_force_kernel[
                            backend.reduce_blocks,
                            backend.reduce_threads_per_block
                        ](
                            backend.reduce_blocks,
                            self.partial_force_device,
                            cuda.device_array_like(
                                state.boundary.local_force_device[itr]
                            )
                        )
                    # TODO: Repeating calls will overwrite the
                    # kernel signature. Here, not a problem
                    # as only one compiled signature is expected
                    self.kernel_signatures["force"].update({
                        self.compute_force_kernel.__name__:
                            set(self.compute_force_kernel.signatures),
                    })
                    if backend.backend_type == "gpu":
                        self.kernel_signatures["force"].update({
                            self.reduce_force_kernel.__name__:
                                set(self.reduce_force_kernel.signatures)
                        })

        print_log(
            "Compiled boundary operator",
            state.proc_domain.mpi_rank,
            verbose
        )

    def set_boundary_cpu(
        self,
        state,
        backend,
        fluid=False,
        phase=False
    ):
        """
        Apply boundary condition on CPU kernels
        Args:

        Returns:

        """
        if fluid:
            for itr in range(self.no_of_boundaries):
                if self.boundary_kernels_fluid[itr] is not None:
                    self.boundary_kernels_fluid[itr](
                        *self.boundary_args_fluid[itr]
                    )

        if phase:
            for itr in range(self.no_of_boundaries):
                if self.boundary_kernels_phase[itr] is not None:
                    self.boundary_kernels_phase[itr](
                        *self.boundary_args_phase[itr]
                    )

    def set_boundary_gpu(
        self,
        state,
        backend,
        fluid=False,
        phase=False
    ):
        """
        Apply boundary condition on GPU kernels
        Args:

        Returns:

        """
        if fluid:
            for itr in range(len(self.boundary_kernels_fluid)):
                kernel_fluid = self.boundary_kernels_fluid[itr]
                if kernel_fluid is not None:
                    kernel_fluid[
                        backend.boundary_blocks,
                        backend.boundary_threads_per_block,
                        backend.numba_stream
                    ](
                        *self.boundary_args_fluid[itr]
                    )

        if phase:
            for itr in range(len(self.boundary_kernels_phase)):
                kernel_phase = self.boundary_kernels_phase[itr]
                if kernel_phase is not None:
                    kernel_phase[
                        backend.boundary_blocks,
                        backend.boundary_threads_per_block,
                        backend.numba_stream
                    ](
                        *self.boundary_args_phase[itr]
                    )

    def compute_force_cpu(
        self,
        state,
        backend,
        mpi_operator,
        time_step
    ):
        """
        Compute force on boundary with CPU kernel
        Args:

        Returns:

        """
        if not state.boundary.compute_force:
            return
        if state.boundary.write_interval is None:
            return
        if time_step % state.boundary.write_interval != 0:
            return
        for itr in range(self.no_of_boundaries):
            boundary_element = state.boundary.boundary_elements[itr]
            if boundary_element.wall:
                state.boundary.local_force[itr, :] =\
                    self.compute_force_kernel(
                        *self.boundary_force_args[itr]
                    )
        state.boundary.global_force = mpi_operator.reduce(
            state.boundary.local_force, operation="sum"
        )
        for itr in range(self.no_of_boundaries):
            boundary_element = state.boundary.boundary_elements[itr]
            boundary_element.force[0] = state.boundary.global_force[itr, 0]
            boundary_element.force[1] = state.boundary.global_force[itr, 1]

    def compute_force_gpu(
        self,
        state,
        backend,
        mpi_operator,
        time_step
    ):
        """
        Compute force on boundary with GPU kernel
        Args:

        Returns:

        """
        if not state.boundary.compute_force:
            return
        if state.boundary.write_interval is None:
            return
        if time_step % state.boundary.write_interval != 0:
            return
        for itr in range(self.no_of_boundaries):
            boundary_element = state.boundary.boundary_elements[itr]
            if boundary_element.wall:
                self.compute_force_kernel[
                    backend.reduce_blocks,
                    backend.reduce_threads_per_block,
                    backend.numba_stream
                ](
                    *self.boundary_force_args[itr],
                    self.partial_force_device
                )
                partial_size = backend.reduce_blocks
                while True:
                    blocks = int(np.ceil(
                        partial_size / backend.reduce_threads_per_block
                    ))
                    self.reduce_force_kernel[
                        blocks,
                        backend.reduce_threads_per_block,
                        backend.numba_stream
                    ](
                        partial_size,
                        self.partial_force_device,
                        state.boundary.local_force_device[itr]
                    )
                    if blocks == 1:
                        break
                    partial_size = blocks

        # global_force = mpi_operator.reduce(
        #     self.local_force, operation="sum"
        # )
        # for itr in range(self.no_of_boundaries):
        #     boundary_element = state.boundary.boundary_elements[itr]
        #     boundary_element.force[0] = self.local_force[itr, 0]
        #     boundary_element.force[1] = self.local_force[itr, 1]

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for boundary condition operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.set_boundary = self.set_boundary_cpu
            self.compute_force = self.compute_force_cpu
            force_torque_kernels_module = force_torque_kernels_cpu
            arg_suffix = ""
        elif backend.backend_type == "gpu":
            self.set_boundary = self.set_boundary_gpu
            self.compute_force = self.compute_force_gpu
            force_torque_kernels_module = force_torque_kernels_gpu
            arg_suffix = "_device"

        self.boundary_kernels = {}
        self.boundary_args = {}

        # state.boundary.view_attrs(0)

        for physics_type in self.solver_config.physics:
            kernels_physics = []
            args_physics = []
            boundary_condition_type = self.solver_config.\
                physics[physics_type]["boundary_condition_type"]

            setup_boundary_object = setup_boundary(physics_type)(
                boundary_condition_type,
                backend
            )
            for boundary_element in state.boundary.boundary_elements:
                if boundary_element.boundary_type[physics_type] != "periodic":
                    setup_function = getattr(
                        setup_boundary_object,
                        "setup_" + boundary_element.boundary_type[physics_type]
                    )
                    kernel, args = setup_function(state, boundary_element)
                    kernels_physics.append(kernel)
                    args_physics.append(args)
                else:
                    kernels_physics.append(None)
                    args_physics.append(None)
            self.boundary_kernels.update({physics_type: kernels_physics})
            self.boundary_args.update({physics_type: args_physics})

        if state.boundary.compute_force and not hasattr(state, "fluid"):
            raise ValueError(
                "compute_force_torque can only be true for"
                "boundaries for a fluid solver"
            )
        if state.boundary.compute_force:
            if backend.backend_type == "gpu":
                self.partial_force_device = cuda.device_array(
                    (backend.reduce_blocks, 2), dtype=float
                )

            self.boundary_force_args = []
            self.boundary_force_type =\
                self.solver_config.obstacle_kernels_type
            self.compute_force_kernel = getattr(
                force_torque_kernels_module,
                "compute_boundary_force_" + self.boundary_force_type
            )
            if backend.backend_type == "gpu":
                self.reduce_force_kernel = getattr(
                    force_torque_kernels_module,
                    "reduce_boundary_force"
                )
            common_args_dict = {
                "lattice": ("cx", "cy"),
                "geometry.fields": ("solid",),
                "fluid.fields": ("pop_fluid", "pop_fluid_new")
            }
            boundary_element_args_list = (
                "boundary_nodes", "out_list", "inv_list"
            )
            for boundary_element in state.boundary.boundary_elements:
                args = ()
                for arg_item in common_args_dict:
                    args_list = common_args_dict[arg_item]
                    arg_obj = deep_getattr(state, arg_item)
                    for arg_name in args_list:
                        arg = deep_getattr(arg_obj, arg_name + arg_suffix)
                        args += tuple([arg])
                for arg_name in boundary_element_args_list:
                    arg = deep_getattr(boundary_element, arg_name + arg_suffix)
                    args += tuple([arg])
                self.boundary_force_args.append(args)

        print_log("Backend set for boundary operator",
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
        if state.fluid:
            if backend.backend_type == "cpu":
                fluid_kernels_module = fluid_kernels_cpu
            elif backend.backend_type == "gpu":
                fluid_kernels_module = fluid_kernels_gpu
            for kernel_name in self.kernel_signatures["fluid"]:
                kernel = getattr(fluid_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures["fluid"][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: fluid in"
                        f" boundary operator compiled a new signature!"
                    )

        if state.phase:
            if backend.backend_type == "cpu":
                phase_kernels_module = phase_kernels_cpu
            elif backend.backend_type == "gpu":
                phase_kernels_module = phase_kernels_gpu
            for kernel_name in self.kernel_signatures["phase"]:
                kernel = getattr(phase_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures["phase"][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: phase in"
                        f" boundary operator compiled a new signature!"
                    )

        if state.boundary.compute_force:
            if backend.backend_type == "cpu":
                force_torque_kernels_module = force_torque_kernels_cpu
            elif backend.backend_type == "gpu":
                force_torque_kernels_module = force_torque_kernels_gpu
            for kernel_name in self.kernel_signatures["force"]:
                kernel = getattr(force_torque_kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures["force"][kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: force in"
                        f" boundary operator compiled a new signature!"
                    )

        print_log("Kernel signatures verified for boundary operator",
                  state.proc_domain.mpi_rank, verbose)


def make_args(
    args_dict,
    state,
    boundary_element,
    backend_suffix,
    physics_type
):
    """
    Make kernel args tuple from given args_dict
    Args:

    Returns:

    """
    args = ()
    for item in args_dict:
        if item == "state":
            for sub_item in args_dict["state"]:
                attr = deep_getattr(state, sub_item)
                key_args = tuple(
                    deep_getattr(attr, attr_name + backend_suffix)
                    for attr_name in args_dict["state"][sub_item]
                )
                args += key_args
        elif item == "boundary_element":
            key_args = []
            for attr_name in args_dict["boundary_element"]:
                arg = getattr(boundary_element, attr_name + backend_suffix)
                if attr_name == "scalar_value" or attr_name == "vector_value":
                    arg = arg[physics_type]
                key_args.append(arg)
            # key_args = tuple(key_args)
            # key_args = tuple(
            #     getattr(boundary_element, attr_name + backend_suffix)
            #     for attr_name in args_dict["boundary_element"]
            # )
            args += tuple(key_args)
    return args


def setup_boundary(physics_type):
    if physics_type == "fluid":
        return SetupBoundaryFluid
    elif physics_type == "phase":
        return SetupBoundaryPhase


class SetupBoundaryFluid:
    def __init__(self, boundary_condition_type_fluid, backend):
        self.boundary_condition_type_fluid = boundary_condition_type_fluid
        self.backend_type = backend.backend_type
        if self.backend_type == "cpu":
            self.backend_suffix = ""
        elif self.backend_type == "gpu":
            self.backend_suffix = "_device"

    def setup_bounce_back(self, state, boundary_element):
        if self.backend_type == "cpu":
            kernel = getattr(fluid_kernels_cpu, "bounce_back")
        elif self.backend_type == "gpu":
            kernel = getattr(fluid_kernels_gpu, "bounce_back")
        args_dict = {
            "state": {
                "geometry.fields": ("solid",),
                "fluid.fields": ("pop_fluid", "pop_fluid_new")
            },
            "boundary_element": ["boundary_nodes", "out_list", "inv_list"]
        }
        args = make_args(
            args_dict,
            state,
            boundary_element,
            self.backend_suffix,
            physics_type="fluid"
        )
        return kernel, args

    def setup_fixed_velocity(self, state, boundary_element):
        if self.backend_type == "cpu":
            kernel = getattr(
                fluid_kernels_cpu,
                "fixed_velocity_" + self.boundary_condition_type_fluid
            )
        elif self.backend_type == "gpu":
            kernel = getattr(
                fluid_kernels_gpu,
                "fixed_velocity_" + self.boundary_condition_type_fluid
            )
        if self.boundary_condition_type_fluid == "density_based":
            args_dict = {
                "state": {
                    "lattice": ("cx", "cy", "weights", "inv_cs_2"),
                    "geometry.fields": ("solid",),
                    "fluid.fields": (
                        "density", "pop_fluid", "pop_fluid_new"
                    )
                },
                "boundary_element": (
                    "boundary_nodes", "out_list", "inv_list",
                    "vector_value"
                )
            }
        else:
            args_dict = {
                "state": {
                    "lattice": ("cx", "cy", "weights", "inv_cs_2"),
                    "geometry.fields": ("solid",),
                    "fluid.fields": (
                        "density", "pop_fluid", "pop_fluid_new"
                    )
                },
                "boundary_element": (
                    "boundary_nodes", "out_list", "inv_list",
                    "vector_value"
                )
            }
        args = make_args(
            args_dict,
            state,
            boundary_element,
            self.backend_suffix,
            physics_type="fluid"
        )
        return kernel, args

    def setup_fixed_pressure(self, state, boundary_element):
        if self.backend_type == "cpu":
            kernel = getattr(
                fluid_kernels_cpu,
                "fixed_pressure_" + self.boundary_condition_type_fluid
            )
        elif self.backend_type == "gpu":
            kernel = getattr(
                fluid_kernels_gpu,
                "fixed_pressure_" + self.boundary_condition_type_fluid
            )
        args_dict = {
            "state": {
                "proc_domain": ("shape",),
                "lattice": ("cx", "cy", "weights", "inv_cs_2", "inv_cs_4"),
                "geometry.fields": ("solid", "surface_normals"),
                "fluid.fields": (
                    "velocity", "pop_fluid", "pop_fluid_new"
                )
            },
            "boundary_element": (
                "boundary_nodes", "out_list", "inv_list",
                "scalar_value", "surface_normals"
            )
        }
        args = make_args(
            args_dict,
            state,
            boundary_element,
            self.backend_suffix,
            physics_type="fluid"
        )
        return kernel, args


class SetupBoundaryPhase:
    def __init__(self, boundary_condition_type_phase, backend):
        self.boundary_condition_type_phase = boundary_condition_type_phase
        self.backend_type = backend.backend_type

    def setup_bounce_back(self, state, boundary_element):
        if self.backend_type == "cpu":
            kernel = getattr(phase_kernels_cpu, "bounce_back")
        elif self.backend_type == "gpu":
            kernel = getattr(phase_kernels_gpu, "bounce_back")
        args_dict = {
            "state": {
                "geometry.fields": ("solid",),
                "phase.fields": ("pop_phase", "pop_phase_new")
            },
            "boundary_element": [
                "boundary_nodes", "out_list", "inv_list"
            ]
        }
        args = make_args(
            args_dict,
            state,
            boundary_element,
            self.backend_suffix,
            physics_type="phase"
        )
        return kernel, args
