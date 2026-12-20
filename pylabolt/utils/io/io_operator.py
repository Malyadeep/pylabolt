import os
import json
import numpy as np
from types import SimpleNamespace

from pylabolt.utils.helpers import print_log
import pylabolt.utils.io.io_kernels_cpu as io_operator_kernels_cpu
import pylabolt.utils.io.io_kernels_gpu as io_operator_kernels_gpu


class InputOutputOperator:
    def __init__(
        self,
        solver_config,
        state,
        backend,
        comm,
        verbose=True
    ):
        """
        I/O operator
        Attributes:

        """
        try:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
            print_log("Setting up I/O operator...\n",
                      state.proc_domain.mpi_rank, verbose)
            self.solver_config = solver_config
            self.setup_write_fields(state)
            self.setup_write_histories(state)
            print_log("\nSetting up I/O operator done!",
                      state.proc_domain.mpi_rank, verbose)
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        except Exception as e:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose=True)
            print_log("FATAL ERROR!", state.proc_domain.mpi_rank, verbose=True)
            print_log(str(e), state.proc_domain.mpi_rank, verbose=True)
            comm.Abort()

    def setup_write_fields(
        self,
        state,
        verbose=True
    ):
        """
        Setup write fields pipeline
        Args:

        Returns:

        """
        self.fields_dict = self.solver_config.save_fields
        self.fields_save = {}
        self.fields_physics = {}
        self.fields_save_metadata = {}
        for physics_type in self.fields_dict:
            if not hasattr(state, physics_type):
                available_physics = (
                    list(self.solver_config.physics.keys()) + ["geometry_state"]
                )
                raise ValueError(
                    f"{physics_type} is not a valid physics for the solver\n"
                    f"Available physics: {available_physics}"
                    " : Error in I/O operator"
                )
            physics_object = getattr(state, physics_type)
            physics_dict = self.fields_dict[physics_type]
            for field_name in physics_dict:
                if not hasattr(physics_object.fields, field_name):
                    raise ValueError(
                        field_name + " is not a valid field for saving"
                    )
                field = getattr(physics_object.fields, field_name)
                if len(field.shape) == 1:
                    components = 1
                    field_save = np.zeros(
                        state.proc_domain.inner_size,
                        dtype=field.dtype
                    )
                else:
                    components = field.shape[1]
                    field_save = np.zeros(
                        (state.proc_domain.inner_size, components),
                        dtype=field.dtype
                    )

                self.fields_save.update({field_name: field_save})
                self.fields_physics.update({field_name: physics_type})
                self.fields_save_metadata.update({
                    field_name: {
                        "components": components,
                        "dtype": str(field.dtype)
                    }
                })
        if state.proc_domain.mpi_size == 1:
            os.makedirs("output", exist_ok=True)
            os.makedirs("output/fields", exist_ok=True)
            self.field_save_path = "output/fields/"
        elif state.proc_domain.mpi_size > 1:
            os.makedirs("procs", exist_ok=True)
            os.makedirs(
                "procs/proc_" + str(state.proc_domain.mpi_rank),
                exist_ok=True
            )
            self.field_save_path = "procs/proc_" +\
                str(state.proc_domain.mpi_rank) + "/"
        self.dump_metadata(state)

    def dump_metadata(
        self,
        state
    ):
        """
        Dump metadata.json for the simulation
        Args:

        Returns:

        """
        from importlib.metadata import version
        self.global_metadata = {
            "pylabolt": {
                "version": version("pylabolt"),
                "solver": self.solver_config.name
            },
            "control": {
                "end_time": state.control.end_time,
                "start_time": state.control.start_time,
                "save_interval": state.control.save_interval,
                "checkpoint_interval": state.control.checkpoint_interval,
            },
            "mesh": {
                "size": int(state.mesh.grid_global_size),
                "shape": (
                    int(state.mesh.grid_global_shape[0]),
                    int(state.mesh.grid_global_shape[1])
                )
            },
            "decomposition": {
                "nx": int(state.proc_domain.no_of_procs_x),
                "ny": int(state.proc_domain.no_of_procs_y),
            },
            "fields_saved": self.fields_save_metadata
        }
        if state.proc_domain.mpi_rank == 0:
            with open("metadata.json", "w") as f:
                json.dump(self.global_metadata, f, indent=4)
        if state.proc_domain.mpi_size > 1:
            self.rank_metadata = {
                "rank": int(state.proc_domain.mpi_rank),
                "processor_ij": (
                    int(state.proc_domain.i_proc),
                    int(state.proc_domain.j_proc)
                ),
                "domain_size": int(state.proc_domain.inner_size),
                "domain_shape": (
                    int(state.proc_domain.inner_shape[0]),
                    int(state.proc_domain.inner_shape[1])
                ),
                "offset": (
                    int(state.proc_domain.offset[0]),
                    int(state.proc_domain.offset[1])
                )
            }
            with open(
                "procs/proc_" + str(state.proc_domain.mpi_rank) +
                "/rank_metadata.json", "w"
            ) as f:
                json.dump(self.rank_metadata, f, indent=4)

    def write_fields_cpu(
        self,
        state,
        backend,
        time_step
    ):
        """
        Fetch output data using CPU kernels and write to disk
        Args:

        Returns:

        """
        if state.control.save_interval is None:
            return
        if time_step % state.control.save_interval != 0:
            return
        for item in self.fields_save:
            physics_object = getattr(state, self.fields_physics[item])
            args = (
                state.proc_domain.inner_size,
                state.proc_domain.inner_shape,
                state.proc_domain.shape,
                getattr(physics_object.fields, item),
                self.fields_save[item]
            )
            if self.fields_save_metadata[item]["components"] == 1:
                self.copy_inner_data_kernel_scalar(*args)
            elif self.fields_save_metadata[item]["components"] == 2:
                self.copy_inner_data_kernel_vector(*args)
        np.savez(
            self.field_save_path + "t_" + str(time_step) + ".npz",
            **self.fields_save
        )

    def write_fields_gpu(
        self,
        state,
        backend,
        time_step
    ):
        """
        Fetch output data from GPU and write to disk
        Args:

        Returns:

        """
        if state.control.save_interval is None:
            return
        if time_step % state.control.save_interval != 0:
            return
        backend.synchronize()
        for item in self.fields_save_device:
            physics_object = getattr(state, self.fields_physics[item])
            args = (
                state.proc_domain.inner_size_device,
                state.proc_domain.inner_shape_device,
                state.proc_domain.shape_device,
                getattr(physics_object.fields, item + "_device"),
                self.fields_save_device[item]
            )
            if self.fields_save_metadata[item]["components"] == 1:
                self.copy_inner_data_kernel_scalar[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*args)
            elif self.fields_save_metadata[item]["components"] == 2:
                self.copy_inner_data_kernel_vector[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](*args)
            self.fields_save[item] = self.fields_save_device[item].\
                copy_to_host()
        np.savez(
            self.field_save_path + "t_" + str(time_step) + ".npz",
            **self.fields_save
        )

    def setup_write_histories(
        self,
        state
    ):
        """
        Setup write histories pipeline
        Args:

        Returns:

        """
        if state.obstacle.no_of_obstacles == 0:
            return
        if not (state.obstacle.write_obstacle_data or
                state.boundary.write_boundary_data):
            return
        os.makedirs("output/histories", exist_ok=True)
        self.history_save_path = "output/histories/"
        if state.obstacle.write_obstacle_data and state.proc_domain.mpi_rank == 0:
            for obstacle in state.obstacle.obstacles:
                with open(
                    self.history_save_path + obstacle.name + ".dat", "w"
                ) as current_file:
                    current_file.write(
                        f"{'#':5} {'PyLaBolt obstacle history'}\n"
                        f"{'#':5} {'ID':8}: {obstacle.id}\n"
                        f"{'#':5} {'Name':8}: {obstacle.name}\n"
                        f"{'#':5} {'Type':8}: {obstacle.type}\n"
                        f"{'#':5} {'Columns':8}:\n"
                    )
                    current_file.write(
                        f"{'#':5}"
                        f"{'time':<21}"
                        f"{'pos_x':<30}"
                        f"{'pos_y':<30}"
                        f"{'alpha':<30}"
                        f"{'vel_x':<30}"
                        f"{'vel_y':<30}"
                        f"{'omega':<30}"
                        f"{'force_x':<30}"
                        f"{'force_y':<30}"
                        f"{'torque':<30}\n"
                    )
        if state.boundary.write_boundary_data and state.proc_domain.mpi_rank == 0:
            for boundary_element in state.boundary.boundary_elements:
                if not boundary_element.wall:
                    continue
                with open(
                    self.history_save_path + boundary_element.name +
                    ".dat", "w"
                ) as current_file:
                    current_file.write(
                        f"{'#':5} {'PyLaBolt boundary history'}\n"
                        f"{'#':5} {'Name':8}: {boundary_element.name}\n"
                        f"{'#':5} {'Columns':8}:\n"
                    )
                    current_file.write(
                        f"{'#':5}"
                        f"{'time':<21}"
                        f"{'force_x':<30}"
                        f"{'force_y':<30}\n"
                    )

    def write_histories_cpu(
        self,
        state,
        backend,
        time_step
    ):
        """
        Write to disk obstacle and boundary data including
        force, torque, velocity, position for backend CPU
        Args:

        Returns:

        """
        if state.obstacle.no_of_obstacles == 0:
            return
        if (state.obstacle.write_obstacle_data and
                state.proc_domain.mpi_rank == 0 and
                state.obstacle.write_interval is not None):
            if time_step % state.obstacle.write_interval == 0:
                for itr, obstacle in enumerate(state.obstacle.obstacles):
                    obstacle.center[:] =\
                        state.obstacle.obstacle_data.center[itr]
                    obstacle.inclination_angle =\
                        state.obstacle.obstacle_data.inclination_angle[itr, 0]
                    obstacle.linear_velocity[:] =\
                        state.obstacle.obstacle_data.linear_velocity[itr]
                    obstacle.angular_velocity =\
                        state.obstacle.obstacle_data.angular_velocity[itr, 0]
                    obstacle.force[:] =\
                        state.obstacle.obstacle_data.force[itr]
                    obstacle.torque =\
                        state.obstacle.obstacle_data.torque[itr, 0]
                    with open(
                        self.history_save_path + obstacle.name + ".dat", "a"
                    ) as current_file:
                        current_file.write(
                            f"{time_step:<24}"
                            f"{obstacle.center[0]:<30.16e}"
                            f"{obstacle.center[1]:<30.16e}"
                            f"{obstacle.inclination_angle:<30.16e}"
                            f"{obstacle.linear_velocity[0]:<30.16e}"
                            f"{obstacle.linear_velocity[1]:<30.16e}"
                            f"{obstacle.angular_velocity:<30.16e}"
                            f"{obstacle.force[0]:<30.16e}"
                            f"{obstacle.force[1]:<30.16e}"
                            f"{obstacle.torque:<30.16e}\n"
                        )
        if (state.boundary.write_boundary_data and
                state.proc_domain.mpi_rank == 0 and
                state.boundary.write_interval is not None):
            if time_step % state.boundary.write_interval == 0:
                for boundary_element in state.boundary.boundary_elements:
                    if not boundary_element.wall:
                        continue
                    with open(
                        self.history_save_path + boundary_element.name +
                        ".dat", "a"
                    ) as current_file:
                        current_file.write(
                            f"{time_step:<24}"
                            f"{boundary_element.force[0]:<30.16e}"
                            f"{boundary_element.force[1]:<30.16e}\n"
                        )

    def write_histories_gpu(
        self,
        state,
        backend,
        time_step
    ):
        """
        Write to disk obstacle and boundary data including
        force, torque, velocity, position for backend GPU
        Args:

        Returns:

        """
        if state.obstacle.no_of_obstacles == 0:
            return
        if (state.obstacle.write_obstacle_data and
                state.proc_domain.mpi_rank == 0 and
                state.obstacle.write_interval is not None):
            if time_step % state.obstacle.write_interval == 0:
                backend.synchronize()
                global_obstacle_data = SimpleNamespace(
                    force=state.obstacle.obstacle_data.
                    force_device.copy_to_host(),
                    torque=state.obstacle.obstacle_data.
                    torque_device.copy_to_host(),
                    linear_velocity=state.obstacle.obstacle_data.
                    linear_velocity_device.copy_to_host(),
                    angular_velocity=state.obstacle.obstacle_data.
                    angular_velocity_device.copy_to_host(),
                    center=state.obstacle.obstacle_data.
                    center_device.copy_to_host(),
                    inclination_angle=state.obstacle.obstacle_data.
                    inclination_angle_device.copy_to_host()
                )
                for itr, obstacle in enumerate(state.obstacle.obstacles):
                    obstacle.force[:] = global_obstacle_data.force[itr, :]
                    obstacle.torque = global_obstacle_data.torque[itr, 0]
                    obstacle.linear_velocity[:] =\
                        global_obstacle_data.linear_velocity[itr, :]
                    obstacle.angular_velocity =\
                        global_obstacle_data.angular_velocity[itr, 0]
                    obstacle.center[:] = global_obstacle_data.center[itr, :]
                    obstacle.inclination_angle =\
                        global_obstacle_data.inclination_angle[itr, 0]
                    with open(
                        self.history_save_path + obstacle.name + ".dat", "a"
                    ) as current_file:
                        current_file.write(
                            f"{time_step:<24}"
                            f"{obstacle.center[0]:<30.16e}"
                            f"{obstacle.center[1]:<30.16e}"
                            f"{obstacle.inclination_angle:<30.16e}"
                            f"{obstacle.linear_velocity[0]:<30.16e}"
                            f"{obstacle.linear_velocity[1]:<30.16e}"
                            f"{obstacle.angular_velocity:<30.16e}"
                            f"{obstacle.force[0]:<30.16e}"
                            f"{obstacle.force[1]:<30.16e}"
                            f"{obstacle.torque:<30.16e}\n"
                        )
        if (state.boundary.write_boundary_data and
                state.proc_domain.mpi_rank == 0 and
                state.boundary.write_interval is not None):
            if time_step % state.boundary.write_interval == 0:
                backend.synchronize()
                local_force = state.boundary.local_force_device.copy_to_host()
                for itr, boundary_element in enumerate(
                    state.boundary.boundary_elements
                ):
                    if not boundary_element.wall:
                        continue
                    boundary_element.force[0] = local_force[itr, 0]
                    boundary_element.force[1] = local_force[itr, 1]
                    with open(
                        self.history_save_path + boundary_element.name +
                        ".dat", "a"
                    ) as current_file:
                        current_file.write(
                            f"{time_step:<24}"
                            f"{boundary_element.force[0]:<30.16e}"
                            f"{boundary_element.force[1]:<30.16e}\n"
                        )

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile I/O operator kernels
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            for item in self.fields_save:
                physics_object = getattr(state, self.fields_physics[item])
                args = (
                    state.proc_domain.inner_size,
                    state.proc_domain.inner_shape,
                    state.proc_domain.shape,
                    getattr(physics_object.fields, item),
                    self.fields_save[item]
                )
                compile_args = backend.make_compile_args(args)
                if self.fields_save_metadata[item]["components"] == 1:
                    self.copy_inner_data_kernel_scalar(*compile_args)
                elif self.fields_save_metadata[item]["components"] == 2:
                    self.copy_inner_data_kernel_vector(*compile_args)

        elif backend.backend_type == "gpu":
            for item in self.fields_save:
                physics_object = getattr(state, self.fields_physics[item])
                args = (
                    state.proc_domain.inner_size_device,
                    state.proc_domain.inner_shape_device,
                    state.proc_domain.shape_device,
                    getattr(physics_object.fields, item + "_device"),
                    self.fields_save_device[item]
                )
                compile_args = backend.make_compile_args(args)
                if self.fields_save_metadata[item]["components"] == 1:
                    self.copy_inner_data_kernel_scalar[
                        backend.blocks,
                        backend.threads_per_block,
                        backend.numba_stream
                    ](*compile_args)
                elif self.fields_save_metadata[item]["components"] == 2:
                    self.copy_inner_data_kernel_vector[
                        backend.blocks,
                        backend.threads_per_block,
                        backend.numba_stream
                    ](*compile_args)

        self.kernel_signatures = {
            self.copy_inner_data_kernel_scalar.__name__:
                set(self.copy_inner_data_kernel_scalar.signatures),
            self.copy_inner_data_kernel_vector.__name__:
                set(self.copy_inner_data_kernel_vector.signatures)
        }

        print_log("Compiled I/O operator",
                  state.proc_domain.mpi_rank, verbose)

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for I/O operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.write_fields = self.write_fields_cpu
            self.write_histories = self.write_histories_cpu
            self.copy_inner_data_kernel_scalar =\
                io_operator_kernels_cpu.copy_inner_data_scalar
            self.copy_inner_data_kernel_vector =\
                io_operator_kernels_cpu.copy_inner_data_vector
        elif backend.backend_type == "gpu":
            self.write_fields = self.write_fields_gpu
            self.write_histories = self.write_histories_gpu
            self.copy_inner_data_kernel_scalar =\
                io_operator_kernels_gpu.copy_inner_data_scalar
            self.copy_inner_data_kernel_vector =\
                io_operator_kernels_gpu.copy_inner_data_vector
            self._device_attrs = []
            self.fields_save_device = {}
            for field_name in self.fields_save:
                arg_device = backend.allocate_to_device(
                    self.fields_save[field_name]
                )
                self.fields_save_device.update({
                    field_name: arg_device
                })

        print_log("Backend set for I/O operator",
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
            io_operator_kernels_module = io_operator_kernels_cpu
        elif backend.backend_type == "gpu":
            io_operator_kernels_module = io_operator_kernels_gpu
        for kernel_name in self.kernel_signatures:
            kernel = getattr(io_operator_kernels_module, kernel_name)
            if (set(kernel.signatures) !=
                    self.kernel_signatures[kernel_name]):
                raise RuntimeError(
                    f"Developer error! {kernel_name} in"
                    f" I/O operator compiled a new signature!"
                )

        print_log("Kernel signatures verified for I/O operator",
                  state.proc_domain.mpi_rank, verbose)
