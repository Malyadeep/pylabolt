import numpy as np
from numba import cuda

from pylabolt.utils.helpers import print_log
import pylabolt.obstacle.reconstruct.kernels_cpu as kernels_cpu
import pylabolt.obstacle.reconstruct.kernels_gpu as kernels_gpu


class ReconstructOperator:
    def __init__(
        self,
        solver_config
    ):
        """
        Operator to reconstruct moving obstacles
        Attributes:

        """
        self.solver_config = solver_config

    def reconstruct_obstacles_cpu(
        self,
        state,
        backend
    ):
        """
        Reconstruct moving obstacles
        Backend: CPU
        Args:

        Returns:

        """
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            if current_obstacle.static:
                continue

            if current_obstacle.type == "circle":
                kernels_cpu.construct_circle(
                    *self.reconstruct_obstacles_args[obs_no],
                    obs_no
                )
            elif current_obstacle.type == "ellipse":
                kernels_cpu.construct_ellipse(
                    *self.reconstruct_obstacles_args[obs_no],
                    obs_no
                )

    def find_obstacle_boundary_nodes_cpu(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Creates obstacle boundary nodes. Sets solid and fluid boundary
        Backend: CPU
        Args:

        Returns:

        """
        try:
            kernels_cpu.compute_obstacle_boundary(
                *self.compute_obstacle_boundary_args
            )
            local_sum_overlap =\
                kernels_cpu.check_fluid_boundary_overlap(
                    *self.check_fluid_boundary_overlap_args
                )
            global_sum_overlap = mpi_operator.reduce(
                np.array([local_sum_overlap]),
                operation="sum"
            )
            if global_sum_overlap > 0:
                raise RuntimeError
        except RuntimeError:
            print_log(
                f"Fluid Boundary node overlap detected for"
                f" {global_sum_overlap[0]} nodes!",
                state.proc_domain.mpi_rank, verbose=True
            )
            print_log(
                "This indicates two solid obstacles have" +
                " a common fluid boundary node which is illegal!\n" +
                "To avoid this issue, ensure solid particle surfaces have " +
                "2-3 lattice nodes in between.",
                state.proc_domain.mpi_rank, verbose=True
            )
            mpi_operator.comm.Abort()

    def find_obstacle_normals_cpu(
        self,
        state,
        backend,
        initialize=False
    ):
        """
        Compute obstacle normals on both fluid and solid boundary
        Backend: CPU
        Args:

        Returns:

        """
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            if not initialize and current_obstacle.static:
                continue

            if current_obstacle.type == "circle":
                kernels_cpu.compute_normals_circle(
                    *self.compute_normals_args[obs_no],
                    obs_no
                )
            elif current_obstacle.type == "ellipse":
                kernels_cpu.compute_normals_ellipse(
                    *self.compute_normals_args[obs_no],
                    obs_no
                )

    def reconstruct_obstacles_gpu(
        self,
        state,
        backend
    ):
        """
        Reconstruct moving obstacles
        Backend: GPU
        Args:

        Returns:

        """
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            if current_obstacle.static:
                continue

            if current_obstacle.type == "circle":
                kernels_gpu.construct_circle[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *self.reconstruct_obstacles_args[obs_no],
                    obs_no
                )
            elif current_obstacle.type == "ellipse":
                kernels_gpu.construct_ellipse[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *self.reconstruct_obstacles_args[obs_no],
                    obs_no
                )

    def find_obstacle_boundary_nodes_gpu(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Creates obstacle boundary nodes. Sets solid and fluid boundary
        Backend: GPU
        Args:

        Returns:

        """
        kernels_gpu.compute_obstacle_boundary[
            backend.blocks,
            backend.threads_per_block,
            backend.numba_stream
        ](
            *self.compute_obstacle_boundary_args
        )
        kernels_gpu.check_fluid_boundary_overlap[
            backend.reduce_blocks,
            backend.reduce_threads_per_block,
            backend.numba_stream
        ](
            *self.check_fluid_boundary_overlap_args,
            self.partial_fluid_boundary_overlap_device
        )
        partial_size = backend.reduce_blocks
        while True:
            blocks = int(np.ceil(
                partial_size / backend.reduce_threads_per_block
            ))
            kernels_gpu.reduce_fluid_boundary_overlap[
                blocks,
                backend.reduce_threads_per_block,
                backend.numba_stream
            ](
                partial_size,
                self.partial_fluid_boundary_overlap_device,
                self.local_count_fluid_boundary_overlap_device
            )

            if blocks == 1:
                break

            partial_size = blocks

    def find_obstacle_normals_gpu(
        self,
        state,
        backend,
        initialize=False
    ):
        """
        Compute obstacle normals on both fluid and solid boundary
        Backend: GPU
        Args:

        Returns:

        """
        for obs_no, current_obstacle in enumerate(state.obstacle.obstacles):
            if not initialize and current_obstacle.static:
                continue

            if current_obstacle.type == "circle":
                kernels_gpu.compute_normals_circle[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *self.compute_normals_args[obs_no],
                    obs_no
                )
            elif current_obstacle.type == "ellipse":
                kernels_gpu.compute_normals_ellipse[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *self.compute_normals_args[obs_no],
                    obs_no
                )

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

        if not state.obstacle.all_obstacles_static:
            self.kernel_signatures.update({"obstacle_kernels": {}})
            if backend.backend_type == "cpu":
                # ------- Compile obstacle reconstruction kernel ------- #
                for obs_no in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[obs_no]
                    if current_obstacle.static:
                        continue
                    compile_args = backend.make_compile_args(
                        self.reconstruct_obstacles_args[obs_no]
                    )
                    if current_obstacle.type == "circle":
                        kernels_cpu.construct_circle(
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_cpu.construct_circle.__name__:
                                set(kernels_cpu.construct_circle.
                                    signatures)
                        })
                    elif current_obstacle.type == "ellipse":
                        kernels_cpu.construct_ellipse(
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_cpu.construct_ellipse.__name__:
                                set(kernels_cpu.construct_ellipse.
                                    signatures)
                        })

                # ------- Compile obstacle boundary nodes kernel ------- #
                compile_args = backend.make_compile_args(
                    self.compute_obstacle_boundary_args
                )
                kernels_cpu.compute_obstacle_boundary(
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    kernels_cpu.compute_obstacle_boundary.__name__:
                        set(kernels_cpu.compute_obstacle_boundary.
                            signatures)
                })
                compile_args = backend.make_compile_args(
                    self.check_fluid_boundary_overlap_args
                )
                _ = kernels_cpu.check_fluid_boundary_overlap(
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    kernels_cpu.check_fluid_boundary_overlap.__name__:
                        set(kernels_cpu.check_fluid_boundary_overlap.
                            signatures)
                })

                # ------- Compile obstacle normals kernel ------- #
                for obs_no in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[obs_no]
                    compile_args = backend.make_compile_args(
                        self.compute_normals_args[obs_no]
                    )
                    if current_obstacle.type == "circle":
                        kernels_cpu.compute_normals_circle(
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_cpu.compute_normals_circle
                            .__name__: set(
                                kernels_cpu.compute_normals_circle.
                                signatures
                            )
                        })
                    elif current_obstacle.type == "ellipse":
                        kernels_cpu.compute_normals_ellipse(
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_cpu.compute_normals_ellipse
                            .__name__: set(
                                kernels_cpu.compute_normals_ellipse.
                                signatures
                            )
                        })

            elif backend.backend_type == "gpu":
                # ------- Compile obstacle reconstruction kernel ------- #
                for obs_no in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[obs_no]
                    if current_obstacle.static:
                        continue
                    compile_args = backend.make_compile_args(
                        self.reconstruct_obstacles_args[obs_no]
                    )
                    if current_obstacle.type == "circle":
                        kernels_gpu.construct_circle[
                            backend.blocks,
                            backend.threads_per_block,
                            backend.numba_stream
                        ](
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_gpu.construct_circle.__name__:
                                set(kernels_gpu.construct_circle.
                                    signatures)
                        })
                    elif current_obstacle.type == "ellipse":
                        kernels_gpu.construct_ellipse[
                            backend.blocks,
                            backend.threads_per_block,
                            backend.numba_stream
                        ](
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_gpu.construct_ellipse.__name__:
                                set(kernels_gpu.construct_ellipse.
                                    signatures)
                        })

                # ------- Compile obstacle boundary nodes kernel ------- #
                compile_args = backend.make_compile_args(
                    self.compute_obstacle_boundary_args
                )
                kernels_gpu.compute_obstacle_boundary[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    kernels_gpu.compute_obstacle_boundary.__name__:
                        set(kernels_gpu.compute_obstacle_boundary.
                            signatures)
                })
                compile_args = backend.make_compile_args(
                    self.check_fluid_boundary_overlap_args
                )
                kernels_gpu.check_fluid_boundary_overlap[
                    backend.reduce_blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args,
                    self.partial_fluid_boundary_overlap_device
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    kernels_gpu.check_fluid_boundary_overlap.__name__:
                        set(kernels_gpu.check_fluid_boundary_overlap.
                            signatures)
                })
                kernels_gpu.reduce_fluid_boundary_overlap[
                    backend.reduce_blocks,
                    backend.reduce_threads_per_block,
                    backend.numba_stream
                ](
                    backend.reduce_blocks,
                    self.partial_fluid_boundary_overlap_device,
                    cuda.device_array_like(
                        self.local_count_fluid_boundary_overlap_device
                    )
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    kernels_gpu.reduce_fluid_boundary_overlap.
                    __name__: set(
                        kernels_gpu.reduce_fluid_boundary_overlap.
                        signatures
                    )
                })

                # ------- Compile obstacle normals kernel ------- #
                for obs_no in range(state.obstacle.no_of_obstacles):
                    current_obstacle = state.obstacle.obstacles[obs_no]
                    compile_args = backend.make_compile_args(
                        self.compute_normals_args[obs_no]
                    )
                    if current_obstacle.type == "circle":
                        kernels_gpu.compute_normals_circle[
                            backend.blocks,
                            backend.threads_per_block,
                            backend.numba_stream
                        ](
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_gpu.compute_normals_circle
                            .__name__: set(
                                kernels_gpu.compute_normals_circle.
                                signatures
                            )
                        })
                    elif current_obstacle.type == "ellipse":
                        kernels_gpu.compute_normals_ellipse[
                            backend.blocks,
                            backend.threads_per_block,
                            backend.numba_stream
                        ](
                            *compile_args,
                            obs_no
                        )
                        self.kernel_signatures["obstacle_kernels"].update({
                            kernels_gpu.compute_normals_ellipse
                            .__name__: set(
                                kernels_gpu.compute_normals_ellipse.
                                signatures
                            )
                        })

                # ------- Refill nodes kernel ------- #
                compile_args = backend.make_compile_args(
                    self.refill_nodes_args
                )
                self.refill_nodes_kernel[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    self.refill_nodes_kernel.__name__:
                        set(self.refill_nodes_kernel.signatures)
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
            self.reconstruct_obstacles =\
                self.reconstruct_obstacles_cpu
            self.find_obstacle_boundary_nodes =\
                self.find_obstacle_boundary_nodes_cpu
            self.find_obstacle_normals =\
                self.find_obstacle_normals_cpu
            arg_suffix = ""
        elif backend.backend_type == "gpu":
            self.reconstruct_obstacles =\
                self.reconstruct_obstacles_gpu
            self.find_obstacle_boundary_nodes =\
                self.find_obstacle_boundary_nodes_gpu
            self.find_obstacle_normals =\
                self.find_obstacle_normals_gpu
            arg_suffix = "_device"
            self.partial_fluid_boundary_overlap_device = cuda.device_array(
                backend.reduce_blocks, dtype=int
            )
            self.local_count_fluid_boundary_overlap_device =\
                cuda.device_array(1, dtype=int)

        self.obstacle_kernels_type = self.solver_config.obstacle_kernels_type

        self.compute_obstacle_boundary_args = (
            getattr(state.proc_domain, "size" + arg_suffix),
            getattr(state.proc_domain, "shape" + arg_suffix),
            getattr(state.lattice, "cx" + arg_suffix),
            getattr(state.lattice, "cy" + arg_suffix),
            getattr(state.lattice, "no_of_directions" + arg_suffix),
            getattr(state.geometry.fields, "solid" + arg_suffix),
            getattr(state.geometry.fields, "solid_id" + arg_suffix),
            getattr(state.geometry.fields, "solid_boundary" + arg_suffix),
            getattr(state.geometry.fields, "fluid_boundary" + arg_suffix),
            getattr(state.geometry.fields, "ghost_node" + arg_suffix)
        )
        self.check_fluid_boundary_overlap_args = (
            getattr(state.proc_domain, "size" + arg_suffix),
            getattr(state.proc_domain, "shape" + arg_suffix),
            getattr(state.lattice, "cx" + arg_suffix),
            getattr(state.lattice, "cy" + arg_suffix),
            getattr(state.lattice, "no_of_directions" + arg_suffix),
            getattr(state.geometry.fields, "solid_id" + arg_suffix),
            getattr(state.geometry.fields, "fluid_boundary" + arg_suffix),
            getattr(state.geometry.fields, "ghost_node" + arg_suffix)
        )

        self.compute_normals_args = []
        for _, current_obstacle in enumerate(
            state.obstacle.obstacles
        ):
            args = ()
            if current_obstacle.type == "circle":
                args = (
                    getattr(state.proc_domain, "size" + arg_suffix),
                    getattr(state.proc_domain, "shape" + arg_suffix),
                    getattr(state.proc_domain, "offset" + arg_suffix),
                    getattr(state.mesh, "grid_global_shape" + arg_suffix),
                    getattr(state.boundary, "x_periodic" + arg_suffix),
                    getattr(state.boundary, "y_periodic" + arg_suffix),
                    getattr(state.geometry.fields,
                            "solid_boundary" + arg_suffix),
                    getattr(state.geometry.fields,
                            "fluid_boundary" + arg_suffix),
                    getattr(state.geometry.fields, "solid_id" + arg_suffix),
                    getattr(state.geometry.fields,
                            "surface_normals" + arg_suffix),
                    getattr(state.obstacle.obstacle_data, "center" +
                            arg_suffix),
                    getattr(current_obstacle, "id" + arg_suffix)
                )
            elif current_obstacle.type == "ellipse":
                args = (
                    getattr(state.proc_domain, "size" + arg_suffix),
                    getattr(state.proc_domain, "shape" + arg_suffix),
                    getattr(state.proc_domain, "offset" + arg_suffix),
                    getattr(state.mesh, "grid_global_shape" + arg_suffix),
                    getattr(state.boundary, "x_periodic" + arg_suffix),
                    getattr(state.boundary, "y_periodic" + arg_suffix),
                    getattr(state.geometry.fields,
                            "solid_boundary" + arg_suffix),
                    getattr(state.geometry.fields,
                            "fluid_boundary" + arg_suffix),
                    getattr(state.geometry.fields,
                            "solid_id" + arg_suffix),
                    getattr(state.geometry.fields,
                            "surface_normals" + arg_suffix),
                    getattr(state.obstacle.obstacle_data, "center" +
                            arg_suffix),
                    getattr(current_obstacle, "semi_major_axis" +
                            arg_suffix),
                    getattr(current_obstacle, "semi_minor_axis" +
                            arg_suffix),
                    getattr(state.obstacle.obstacle_data,
                            "inclination_angle" + arg_suffix),
                    getattr(current_obstacle, "id" + arg_suffix)
                )
            self.compute_normals_args.append(args)

        if not state.obstacle.all_obstacles_static:
            obstacle_data = state.obstacle.obstacle_data
            self.reconstruct_obstacles_args = []
            for _, current_obstacle in enumerate(
                state.obstacle.obstacles
            ):
                args = ()
                if (current_obstacle.type == "circle" and
                        not current_obstacle.static):
                    args = (
                        getattr(state.proc_domain, "size" + arg_suffix),
                        getattr(state.proc_domain, "shape" + arg_suffix),
                        getattr(state.proc_domain, "offset" + arg_suffix),
                        getattr(state.mesh, "grid_global_shape" + arg_suffix),
                        getattr(state.boundary, "x_periodic" + arg_suffix),
                        getattr(state.boundary, "y_periodic" + arg_suffix),
                        getattr(state.geometry.fields, "solid" + arg_suffix),
                        getattr(state.geometry.fields,
                                "solid_id" + arg_suffix),
                        getattr(state.geometry.fields,
                                "ghost_node" + arg_suffix),
                        getattr(state.geometry.fields,
                                "solid_density" + arg_suffix),
                        getattr(state.geometry.fields,
                                "solid_velocity" + arg_suffix),
                        getattr(obstacle_data, "linear_velocity" + arg_suffix),
                        getattr(obstacle_data, "angular_velocity" +
                                arg_suffix),
                        getattr(obstacle_data,
                                "solid_density_value_" + arg_suffix),
                        getattr(obstacle_data, "center" + arg_suffix),
                        getattr(current_obstacle, "radius" + arg_suffix),
                        getattr(current_obstacle, "id" + arg_suffix)
                    )
                elif (current_obstacle.type == "ellipse" and
                        not current_obstacle.static):
                    args = (
                        getattr(state.proc_domain, "size" + arg_suffix),
                        getattr(state.proc_domain, "shape" + arg_suffix),
                        getattr(state.proc_domain, "offset" + arg_suffix),
                        getattr(state.mesh, "grid_global_shape" + arg_suffix),
                        getattr(state.boundary, "x_periodic" + arg_suffix),
                        getattr(state.boundary, "y_periodic" + arg_suffix),
                        getattr(state.geometry.fields, "solid" + arg_suffix),
                        getattr(state.geometry.fields,
                                "solid_id" + arg_suffix),
                        getattr(state.geometry.fields,
                                "ghost_node" + arg_suffix),
                        getattr(state.obstacle.fields,
                                "solid_density" + arg_suffix),
                        getattr(state.obstacle.fields,
                                "solid_velocity" + arg_suffix),
                        getattr(obstacle_data, "linear_velocity" + arg_suffix),
                        getattr(obstacle_data, "angular_velocity" +
                                arg_suffix),
                        getattr(obstacle_data,
                                "solid_density_value" + arg_suffix),
                        getattr(obstacle_data, "center" + arg_suffix),
                        getattr(current_obstacle, "semi_major_axis" +
                                arg_suffix),
                        getattr(current_obstacle, "semi_minor_axis" +
                                arg_suffix),
                        getattr(obstacle_data, "inclination_angle" +
                                arg_suffix),
                        getattr(current_obstacle, "id" + arg_suffix)
                    )
                self.reconstruct_obstacles_args.append(args)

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

        if not state.obstacle.all_obstacles_static:
            for kernel_name in self.kernel_signatures["obstacle_kernels"]:
                kernel = getattr(kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures["obstacle_kernels"]
                        [kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: in"
                        f" obstacle operator compiled a new signature!"
                    )

        print_log("Kernel signatures verified for obstacle operator",
                  state.proc_domain.mpi_rank, verbose)
