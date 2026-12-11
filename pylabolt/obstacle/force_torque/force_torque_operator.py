import numpy as np
from numba import cuda

from pylabolt.utils.helpers import deep_getattr
import pylabolt.obstacle.force_torque.kernels_cpu as kernels_cpu
import pylabolt.obstacle.force_torque.kernels_gpu as kernels_gpu


class ForceTorqueOperator:
    def __init__(
        self,
        solver_config
    ):
        """
        Force-torque operator - Computes forces and torque on obstacles
        Attributes:

        """
        self.solver_config = solver_config

    def compute_force_torque_cpu(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Compute force and torque acting on obstacles
        Backend: CPU
        Args:

        Returns:

        """
        if not state.obstacle.compute_force_torque:
            return
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            self.local_force_torque[obs_no, :] =\
                self.compute_force_torque_kernel(
                    *self.compute_force_torque_args,
                    state.obstacle.obstacle_data.ref_point[obs_no],
                    self.partial_force_torque,
                    current_obstacle.id
                )
        global_force_torque = mpi_operator.reduce(
            self.local_force_torque,
            operation="sum"
        )
        for obs_no in range(state.obstacle.no_of_obstacles):
            # current_obstacle = state.obstacle.obstacles[itr]
            # current_obstacle.force[0] = global_force_torque[itr, 0]
            # current_obstacle.force[1] = global_force_torque[itr, 1]
            # current_obstacle.torque = global_force_torque[itr, 2]
            state.obstacle.obstacle_data.force[obs_no, 0] =\
                global_force_torque[obs_no, 0]
            state.obstacle.obstacle_data.force[obs_no, 1] =\
                global_force_torque[obs_no, 1]
            state.obstacle.obstacle_data.torque[obs_no, 0] =\
                global_force_torque[obs_no, 2]

    def compute_force_torque_gpu(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Compute force and torque acting on obstacles
        Backend: GPU
        Args:

        Returns:

        """
        if not state.obstacle.compute_force_torque:
            return
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            self.compute_force_torque_kernel[
                backend.reduce_blocks,
                backend.reduce_threads_per_block,
                backend.numba_stream
            ](
                *self.compute_force_torque_args,
                state.obstacle.obstacle_data.ref_point_device,
                current_obstacle.id_device,
                self.partial_force_torque_device,
                obs_no
            )
            partial_size = backend.reduce_blocks
            while True:
                blocks = int(np.ceil(
                    partial_size / backend.reduce_threads_per_block
                ))
                self.reduce_force_torque_kernel[
                    blocks,
                    backend.reduce_threads_per_block,
                    backend.numba_stream
                ](
                    partial_size,
                    self.partial_force_torque_device,
                    state.obstacle.obstacle_data.force_device,
                    state.obstacle.obstacle_data.torque_device,
                    obs_no
                )

                if blocks == 1:
                    break

                partial_size = blocks

        # global_force_torque = mpi_operator.reduce(
        #     self.local_force_torque,
        #     operation="sum"
        # )
        # for itr in range(state.obstacle.no_of_obstacles):
        #     obstacle = state.obstacle.obstacles[itr]
        #     obstacle.force[0] = global_force_torque[itr, 0]
        #     obstacle.force[1] = global_force_torque[itr, 1]
        #     obstacle.torque = global_force_torque[itr, 2]

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile obstacle operator kernels
        Args:

        Returns:

        """
        self.kernel_signatures = {}

        # ------- Compile force and torque kernels ------- #
        if state.obstacle.compute_force_torque:
            if backend.backend_type == "cpu":
                compile_args = backend.make_compile_args(
                    self.compute_force_torque_args
                )
                for itr in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[itr]
                    self.compute_force_torque_kernel(
                        *compile_args,
                        state.obstacle.obstacle_data.ref_point[itr],
                        self.partial_force_torque,
                        current_obstacle.id
                    )
                    self.kernel_signatures.update({
                        self.compute_force_torque_kernel.__name__:
                            set(self.compute_force_torque_kernel.signatures)
                    })

            elif backend.backend_type == "gpu":
                for itr in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[itr]
                    compile_args = backend.make_compile_args(
                        self.compute_force_torque_args
                    )

                    self.compute_force_torque_kernel[
                        backend.reduce_blocks,
                        backend.reduce_threads_per_block,
                        backend.numba_stream
                    ](
                        *compile_args,
                        cuda.device_array_like(
                            state.obstacle.obstacle_data.ref_point_device
                        ),
                        current_obstacle.id_device,
                        self.partial_force_torque_device,
                        itr
                    )
                    self.reduce_force_torque_kernel[
                        backend.reduce_blocks,
                        backend.reduce_threads_per_block,
                        backend.numba_stream
                    ](
                        backend.reduce_blocks,
                        self.partial_force_torque_device,
                        cuda.device_array_like(
                            state.obstacle.obstacle_data.force_device
                        ),
                        cuda.device_array_like(
                            state.obstacle.obstacle_data.torque_device
                        ),
                        itr
                    )
                    self.kernel_signatures.update({
                        self.compute_force_torque_kernel.__name__:
                            set(self.compute_force_torque_kernel.signatures),
                        self.reduce_force_torque_kernel.__name__:
                            set(self.reduce_force_torque_kernel.signatures),
                    })

    def set_backend(
        self,
        state,
        backend
    ):
        """
        Set backend for obstacle operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.compute_force_torque =\
                self.compute_force_torque_cpu
            kernels_module = kernels_cpu
            arg_suffix = ""
            if (state.obstacle.compute_force_torque or
                    (not state.obstacle.all_obstacles_static)):
                self.local_force_torque = np.zeros(
                    (state.obstacle.no_of_obstacles, 3),
                    dtype=state.control.precision
                )
                self.partial_force_torque = np.zeros(
                    (state.proc_domain.size, 3),
                    dtype=state.control.precision
                )
        elif backend.backend_type == "gpu":
            self.compute_force_torque =\
                self.compute_force_torque_gpu
            kernels_module = kernels_gpu
            arg_suffix = "_device"
            if (state.obstacle.compute_force_torque or
                    (not state.obstacle.all_obstacles_static)):
                self.partial_force_torque_device = cuda.device_array(
                        (backend.reduce_blocks, 3), dtype=float
                    )

        self.obstacle_kernels_type = self.solver_config.obstacle_kernels_type

        if state.obstacle.compute_force_torque and not hasattr(state, "fluid"):
            raise ValueError(
                "compute_force_torque can only be true for"
                "boundaries for a fluid solver"
            )
        if state.obstacle.compute_force_torque:
            self.compute_force_torque_kernel = getattr(
                kernels_module,
                "compute_force_torque_" + self.obstacle_kernels_type
            )
            if backend.backend_type == "gpu":
                self.reduce_force_torque_kernel = getattr(
                    kernels_module,
                    "reduce_force_torque"
                )

            if self.obstacle_kernels_type == "single_phase":
                args_dict = {
                    "proc_domain": ("size", "shape", "offset"),
                    "mesh": ("grid_global_shape",),
                    "lattice": ("cx", "cy", "inv_list", "no_of_directions"),
                    "boundary": ("x_periodic", "y_periodic"),
                    "geometry.fields": (
                        "solid", "solid_id", "fluid_boundary", "ghost_node"
                    ),
                    "fluid.fields": ("pop_fluid", "pop_fluid_new")
                }
            elif self.obstacle_kernels_type == "multi_phase":
                args_dict = {
                    "control": ("float_min",),
                    "proc_domain": ("size", "shape", "offset"),
                    "mesh": ("grid_global_shape",),
                    "lattice": ("cx", "cy", "inv_list", "no_of_directions"),
                    "boundary": ("x_periodic", "y_periodic"),
                    "geometry.fields": (
                        "solid", "solid_id", "fluid_boundary", "ghost_node",
                        "surface_normals"
                    ),
                    "fluid.transport": ("surface_tension",),
                    "fluid.fields": (
                        "density", "pop_fluid", "pop_fluid_new"
                    ),
                    "phase.fields": ("phase_field", "grad_phase_field")
                }
            self.compute_force_torque_args = ()
            for arg_item in args_dict:
                args_list = args_dict[arg_item]
                arg_obj = deep_getattr(state, arg_item)
                for arg_name in args_list:
                    arg = deep_getattr(arg_obj, arg_name + arg_suffix)
                    self.compute_force_torque_args += tuple([arg])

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
            kernels_module = kernels_cpu
        if backend.backend_type == "gpu":
            kernels_module = kernels_gpu

        if state.obstacle.compute_force_torque:
            for kernel_name in self.kernel_signatures:
                kernel = getattr(kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures[kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: in"
                        f" obstacle_operator.force_torque_operator"
                        f" compiled a new signature!"
                    )
