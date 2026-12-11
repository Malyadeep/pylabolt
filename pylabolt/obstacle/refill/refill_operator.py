import numpy as np
from numba import cuda

from pylabolt.utils.helpers import deep_getattr
import pylabolt.obstacle.refill.kernels_cpu as kernels_cpu
import pylabolt.obstacle.refill.kernels_gpu as kernels_gpu


class RefillOperator:
    def __init__(
        self,
        solver_config
    ):
        """
        Refill operator - refills fresh solid/fluid nodes
        Attributes:

        """
        self.solver_config = solver_config

    def snapshot_fields_cpu(
        self,
        backend
    ):
        """
        Takes a snapshot of the required fields into temporary buffer
        Backend: CPU
        Args:

        Returns:

        """
        self.snapshot_fields_kernel(
            *self.snapshot_fields_args
        )

    def snapshot_fields_gpu(
        self,
        backend
    ):
        """
        Takes a snapshot of the required fields into temporary buffec
        Backend: GPU
        Args:

        Returns:

        """
        self.snapshot_fields_kernel[
            backend.blocks,
            backend.threads_per_block,
            backend.numba_stream
        ](
            *self.snapshot_fields_args
        )

    def refill_nodes_cpu(
        self,
        state,
        backend
    ):
        """
        Refill newly created fluid/solid nodes
        Backend: CPU
        Args:

        Returns:

        """
        self.refill_nodes_kernel(*self.refill_nodes_args)

    def refill_nodes_gpu(
        self,
        state,
        backend
    ):
        """
        Refill newly created fluid/solid nodes
        Backend: GPU
        Args:

        Returns:

        """
        self.refill_nodes_kernel[
            backend.blocks,
            backend.threads_per_block,
            backend.numba_stream
        ](*self.refill_nodes_args)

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
            if backend.backend_type == "cpu":
                # ------- Snapshot fields kernel ------- #
                compile_args = backend.make_compile_args(
                    self.snapshot_fields_args
                )
                self.snapshot_fields_kernel(
                    *compile_args
                )
                self.kernel_signatures.update({
                    self.snapshot_fields_kernel.__name__:
                        set(self.snapshot_fields_kernel.signatures)
                })

                # ------- Refill nodes kernel ------- #
                compile_args = backend.make_compile_args(
                    self.refill_nodes_args
                )
                self.refill_nodes_kernel(
                    *compile_args
                )
                self.kernel_signatures.update({
                    self.refill_nodes_kernel.__name__:
                        set(self.refill_nodes_kernel.signatures)
                })

            elif backend.backend_type == "gpu":
                # ------- Snapshot fields kernel ------- #
                compile_args = backend.make_compile_args(
                    self.snapshot_fields_args
                )
                self.snapshot_fields_kernel[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )
                self.kernel_signatures.update({
                    self.snapshot_fields_kernel.__name__:
                        set(self.snapshot_fields_kernel.signatures)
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
                self.kernel_signatures.update({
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
            self.snapshot_fields = self.snapshot_fields_cpu
            self.refill_nodes = self.refill_nodes_cpu
            kernels_module = kernels_cpu
            arg_suffix = ""
        elif backend.backend_type == "gpu":
            self.snapshot_fields = self.snapshot_fields_gpu
            self.refill_nodes = self.refill_nodes_gpu
            kernels_module = kernels_gpu
            arg_suffix = "_device"

        self.obstacle_kernels_type = self.solver_config.obstacle_kernels_type

        if not state.obstacle.all_obstacles_static:
            self.snapshot_fields_list = [
                "geometry.fields.solid",
                "geometry.fields.solid_id",
                "geometry.fields.solid_boundary",
                "geometry.fields.fluid_boundary"
            ]
            if self.obstacle_kernels_type == "single_phase":
                self._exchange_fields = {
                    "before_snapshot": {
                        "bool_fields": None,
                        "int_fields": None,
                        "float_fields": ["density", "pop_fluid_new"]
                    },
                    "after_reconstruct": {
                        "bool_fields": ["solid"],
                        "int_fields": ["solid_id"],
                        "float_fields": None
                    },
                    "after_refill": {
                        "bool_fields": ["solid_boundary", "fluid_boundary"],
                        "int_fields": ["solid_id"],
                        "float_fields": ["velocity", "solid_velocity"]
                    }
                }

                self.snapshot_fields_kernel =\
                    kernels_module.snapshot_single_phase
                self.snapshot_fields_list.extend([
                    "fluid.fields.density",
                    "fluid.fields.pop_fluid_new"
                ])
                self.snapshot_fields_dict = {}
                for field_name in self.snapshot_fields_list:
                    if backend.backend_type == "cpu":
                        self.snapshot_fields_dict.update({
                            field_name: np.zeros_like(
                                deep_getattr(state, field_name)
                            )
                        })
                    elif backend.backend_type == "gpu":
                        self.snapshot_fields_dict.update({
                            field_name: cuda.device_array_like(
                                deep_getattr(state, field_name + "_device")
                            )
                        })
                self.snapshot_fields_args = (
                    state.proc_domain.size,
                    state.lattice.no_of_directions,
                    getattr(state.geometry.fields,
                            "surface_normals" + arg_suffix)
                )
                for field_name in self.snapshot_fields_list:
                    self.snapshot_fields_args += tuple(
                        [deep_getattr(state, field_name + arg_suffix)]
                    )
                for field_name in self.snapshot_fields_dict:
                    self.snapshot_fields_args += tuple(
                        [self.snapshot_fields_dict[field_name]]
                    )

                self.refill_nodes_kernel =\
                    kernels_module.refill_nodes_single_phase
                self.refill_nodes_args = (
                    getattr(state.control, "float_min" + arg_suffix),
                    getattr(state.proc_domain, "size" + arg_suffix),
                    getattr(state.proc_domain, "shape" + arg_suffix),
                    getattr(state.lattice, "cx" + arg_suffix),
                    getattr(state.lattice, "cy" + arg_suffix),
                    getattr(state.lattice, "weights" + arg_suffix),
                    getattr(state.lattice, "no_of_directions" + arg_suffix),
                    getattr(state.lattice, "inv_cs_2" + arg_suffix),
                    getattr(state.lattice, "inv_cs_4" + arg_suffix),
                    getattr(state.geometry.fields, "ghost_node" + arg_suffix),
                    getattr(state.geometry.fields, "solid" + arg_suffix),
                    getattr(state.obstacle.fields,
                            "solid_velocity" + arg_suffix),
                    getattr(state.fluid.fields, "velocity" + arg_suffix),
                    getattr(state.fluid.fields, "density" + arg_suffix),
                    getattr(state.fluid.fields, "pop_fluid_new" + arg_suffix),
                    self.snapshot_fields_dict["geometry.fields.solid"],
                    self.snapshot_fields_dict["fluid.fields.density"],
                    self.snapshot_fields_dict["fluid.fields.pop_fluid_new"],
                )

            elif self.obstacle_kernels_type == "multi_phase":
                self._exchange_fields = {
                    "before_snapshot": {
                        "bool_fields": ["solid_boundary"],
                        "int_fields": None,
                        "float_fields": [
                            "pressure", "pop_fluid_new", "phase_field"
                        ]
                    },
                    "after_reconstruct": {
                        "bool_fields": ["solid"],
                        "int_fields": ["solid_id"],
                        "float_fields": None
                    },
                    "after_refill": {
                        "bool_fields": ["solid_boundary", "fluid_boundary"],
                        "int_fields": ["solid_id"],
                        "float_fields": [
                            "velocity", "phase_field", "solid_velocity"
                        ]
                    }
                }

                self.snapshot_fields_kernel =\
                    kernels_module.snapshot_multi_phase
                self.snapshot_fields_list.extend([
                    "fluid.fields.pressure",
                    "fluid.fields.pop_fluid_new",
                    "phase.fields.phase_field"
                ])
                self.snapshot_fields_dict = {}
                for field_name in self.snapshot_fields_list:
                    if backend.backend_type == "cpu":
                        self.snapshot_fields_dict.update({
                            field_name: np.zeros_like(
                                deep_getattr(state, field_name)
                            )
                        })
                    elif backend.backend_type == "gpu":
                        self.snapshot_fields_dict.update({
                            field_name: cuda.device_array_like(
                                deep_getattr(state, field_name + "_device")
                            )
                        })
                self.snapshot_fields_args = (
                    state.proc_domain.size,
                    state.lattice.no_of_directions,
                    getattr(state.geometry.fields,
                            "surface_normals" + arg_suffix)
                )
                for field_name in self.snapshot_fields_list:
                    self.snapshot_fields_args += tuple(
                        [deep_getattr(state, field_name + arg_suffix)]
                    )
                for field_name in self.snapshot_fields_dict:
                    self.snapshot_fields_args += tuple(
                        [self.snapshot_fields_dict[field_name]]
                    )

                self.refill_nodes_kernel =\
                    kernels_module.refill_nodes_multi_phase
                self.refill_nodes_args = (
                    getattr(state.control, "float_min" + arg_suffix),
                    getattr(state.proc_domain, "size" + arg_suffix),
                    getattr(state.proc_domain, "shape" + arg_suffix),
                    getattr(state.lattice, "cx" + arg_suffix),
                    getattr(state.lattice, "cy" + arg_suffix),
                    getattr(state.lattice, "weights" + arg_suffix),
                    getattr(state.lattice, "no_of_directions" + arg_suffix),
                    getattr(state.lattice, "inv_cs_2" + arg_suffix),
                    getattr(state.lattice, "inv_cs_4" + arg_suffix),
                    getattr(state.geometry.fields, "ghost_node" + arg_suffix),
                    getattr(state.geometry.fields, "solid" + arg_suffix),
                    getattr(state.geometry.fields,
                            "solid_boundary" + arg_suffix),
                    getattr(state.obstacle.fields,
                            "solid_velocity" + arg_suffix),
                    getattr(state.fluid.transport, "density_1" + arg_suffix),
                    getattr(state.fluid.transport, "density_2" + arg_suffix),
                    getattr(state.fluid.fields, "velocity" + arg_suffix),
                    getattr(state.fluid.fields, "density" + arg_suffix),
                    getattr(state.fluid.fields, "pressure" + arg_suffix),
                    getattr(state.fluid.fields, "pop_fluid_new" + arg_suffix),
                    getattr(state.phase.fields, "phase_field" + arg_suffix),
                    getattr(state.phase.fields, "pop_phase_new" + arg_suffix),
                    self.snapshot_fields_dict["geometry.fields.solid"],
                    self.snapshot_fields_dict[
                        "geometry.fields.solid_boundary"
                    ],
                    self.snapshot_fields_dict["fluid.fields.pressure"],
                    self.snapshot_fields_dict["fluid.fields.pop_fluid_new"],
                    self.snapshot_fields_dict["phase.fields.phase_field"]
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
            for kernel_name in self.kernel_signatures:
                kernel = getattr(kernels_module, kernel_name)
                if (set(kernel.signatures) !=
                        self.kernel_signatures
                        [kernel_name]):
                    raise RuntimeError(
                        f"Developer error! {kernel_name}: in"
                        f" obstacle_operator.refill_operator"
                        f" compiled a new signature!"
                    )
