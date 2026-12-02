from pylabolt.utils.helpers import print_log
import pylabolt.obstacle.kinematics.kernels_cpu as kernels_cpu
import pylabolt.obstacle.kinematics.kernels_gpu as kernels_gpu


class KinematicsOperator:
    def __init__(
        self,
        solver_config,
        force_operator
    ):
        """
        Obstacle kinematics operator - Updates obstacle kinematic properties
        Attributes:

        """
        self.solver_config = solver_config
        self.force_operator = force_operator

    def update_obstacle_properties_cpu(
        self,
        backend
    ):
        """
        Update obstacle position and velocities using
        Backend: CPU
        Args:

        Returns:

        """
        self.update_position_velocity_kernel(
            *self.update_position_velocity_args
        )

    def update_obstacle_properties_gpu(
        self,
        backend
    ):
        """
        Update obstacle position and velocities using
        Backend: GPU
        Args:

        Returns:

        """
        self.update_position_velocity_kernel[
            1,
            backend.threads_per_block,
            backend.numba_stream
        ](
            *self.update_position_velocity_args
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
                # ------- Compile position-velocity update kernel ------- #
                compile_args = backend.make_compile_args(
                    self.update_position_velocity_args
                )
                self.update_position_velocity_kernel(
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    self.update_position_velocity_kernel.__name__:
                        set(self.update_position_velocity_kernel.signatures)
                })

            elif backend.backend_type == "gpu":
                # ------- Compile position-velocity update kernel ------- #
                compile_args = backend.make_compile_args(
                    self.update_position_velocity_args
                )
                self.update_position_velocity_kernel[
                    1,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )
                self.kernel_signatures["obstacle_kernels"].update({
                    self.update_position_velocity_kernel.__name__:
                        set(self.update_position_velocity_kernel.signatures)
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
            self.update_obstacle_properties =\
                self.update_obstacle_properties_cpu
            kernels_module = kernels_cpu
            arg_suffix = ""
        elif backend.backend_type == "gpu":
            self.update_obstacle_properties =\
                self.update_obstacle_properties_gpu
            kernels_module = kernels_gpu
            arg_suffix = "_device"

        self.obstacle_kernels_type = self.solver_config.obstacle_kernels_type

        if not state.obstacle.all_obstacles_static:
            self.update_position_velocity_kernel =\
                kernels_module.update_position_velocity
            obstacle_data = state.obstacle.obstacle_data
            self.update_position_velocity_args = (
                getattr(state.mesh, "grid_global_shape" + arg_suffix),
                getattr(state.boundary, "x_periodic" + arg_suffix),
                getattr(state.boundary, "y_periodic" + arg_suffix),
                getattr(self.force_operator, "gravity" + arg_suffix),
                getattr(obstacle_data, "N"),
                getattr(obstacle_data, "force" + arg_suffix),
                getattr(obstacle_data, "torque" + arg_suffix),
                getattr(obstacle_data, "linear_velocity" + arg_suffix),
                getattr(obstacle_data, "angular_velocity" + arg_suffix),
                getattr(obstacle_data, "center" + arg_suffix),
                getattr(obstacle_data, "inclination_angle" + arg_suffix),
                getattr(obstacle_data, "ref_point" + arg_suffix),
                getattr(obstacle_data, "mass" + arg_suffix),
                getattr(obstacle_data, "moment_of_inertia" + arg_suffix),
                getattr(obstacle_data, "static" + arg_suffix),
                getattr(obstacle_data, "calculated" + arg_suffix),
                getattr(obstacle_data, "rotation_allowed" + arg_suffix),
                getattr(obstacle_data, "translation_allowed" + arg_suffix)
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
