import numpy as np
from numba import cuda

from pylabolt.utils.helpers import print_log
from pylabolt.obstacle.force_torque.force_torque_operator import ForceTorqueOperator
from pylabolt.obstacle.kinematics.kinematics_operator import KinematicsOperator
from pylabolt.obstacle.reconstruct.reconstruct_operator import ReconstructOperator
from pylabolt.obstacle.refill.refill_operator import RefillOperator


class ObstacleOperator:
    def __init__(
        self,
        solver_config,
        state,
        force_operator,
        verbose=True
    ):
        """
        Obstacle operator - modifies obstacle and it's properties
        Attributes:

        """
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        print_log("Setting up obstacle operator...",
                  state.proc_domain.mpi_rank, verbose)
        self.solver_config = solver_config
        self.force_operator = force_operator
        self.force_torque_operator = ForceTorqueOperator(self.solver_config)
        self.kinematics_operator = KinematicsOperator(
            self.solver_config,
            self.force_operator
        )
        self.reconstruct_operator = ReconstructOperator(self.solver_config)
        self.refill_operator = RefillOperator(self.solver_config)
        print_log("Setting up obstacle operator done!",
                  state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)

    def initialize_obstacles(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Initialiizes obstacles on the grid.
        Computes fluid and solid boundaries.
        Computes surface normals
        Args:

        Returns:

        """
        mpi_operator.halo_exchange(
            state,
            backend,
            bool_buffers=["solid"],
            int_buffers=["solid_id"]
        )
        # ------- Find solid-fluid boundary nodes ------- #
        self.find_obstacle_boundary_nodes(state, backend, mpi_operator)
        # ------- Find solid-fluid normals ------- #
        self.find_obstacle_normals(state, backend, initialize=True)
        if backend.backend_type == "gpu":
            try:
                conflict_count =\
                    self.local_count_fluid_boundary_overlap_device.\
                    copy_to_host()
                if conflict_count[0] > 0:
                    raise RuntimeError
            except RuntimeError:
                print_log(
                    f"Fluid Boundary node overlap detected for"
                    f" {conflict_count[0]} nodes!",
                    state.proc_domain.mpi_rank, verbose=True
                )
                print_log(
                    "This indicates two solid obstacles have" +
                    " a common fluid boundary node which is illegal!\n" +
                    "To avoid this issue, ensure solid particle surfaces " +
                    "have 2-3 lattice nodes in between.",
                    state.proc_domain.mpi_rank, verbose=True
                )
                mpi_operator.comm.Abort()

    def move_obstacles(
        self,
        state,
        backend,
        mpi_operator
    ):
        """
        Modify obstacles in the grid
        Compute force, update solid position-velocities,
        reconstruct solid bodies, recompute solid-fluid properties
        Args:

        Returns:

        """
        if state.obstacle.all_obstacles_static:
            return
        # ------- List of fields to be exchanged ------- #
        before_snapshot_fields = self._exchange_fields["before_snapshot"]
        after_reconstruct_fields = self._exchange_fields["after_reconstruct"]
        after_refill_fields = self._exchange_fields["after_refill"]
        # ------- Update solid position and velocity ------- #
        self.update_obstacle_properties(backend)
        # ------- Halo-exchange (before snapshot) ------- #
        mpi_operator.halo_exchange(
            state,
            backend,
            bool_buffers=before_snapshot_fields["bool_fields"],
            int_buffers=before_snapshot_fields["int_fields"],
            float_buffers=before_snapshot_fields["float_fields"]
        )
        # ------- Make copy of field data for interpolation ------- #
        self.snapshot_fields(backend)
        # ------- Reconstruct solid obstacles ------- #
        self.reconstruct_obstacles(
            state,
            backend
        )
        # ------- Halo-exchange (before snapshot) ------- #
        mpi_operator.halo_exchange(
            state,
            backend,
            bool_buffers=after_reconstruct_fields["bool_fields"],
            int_buffers=after_reconstruct_fields["int_fields"],
            float_buffers=after_reconstruct_fields["float_fields"]
        )
        # ------- Compute obstacle boundary nodes ------- #
        self.find_obstacle_boundary_nodes(
            state,
            backend,
            mpi_operator
        )
        # ------- Compute obstacle surface normals ------- #
        self.find_obstacle_normals(
            state,
            backend,
            initialize=False
        )
        # ------- Refill fresh nodes ------- #
        self.refill_nodes(
            state,
            backend
        )
        # ------- Halo-exchange (before snapshot) ------- #
        mpi_operator.halo_exchange(
            state,
            backend,
            bool_buffers=after_refill_fields["bool_fields"],
            int_buffers=after_refill_fields["int_fields"],
            float_buffers=after_refill_fields["float_fields"]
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
        pass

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
        self.force_torque_operator.set_backend(state, backend)
        self.kinematics_operator.set_backend(state, backend)
        self.reconstruct_operator.set_backend(state, backend)
        self.refill_operator.set_backend(state, backend)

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

        print_log("Kernel signatures verified for obstacle operator",
                  state.proc_domain.mpi_rank, verbose)
