import time

from pylabolt.utils.helpers import (
    load_simulation,
    print_log,
    SimulationStatusLogger
)
from pylabolt.utils.residue.residue_operator import ResidueOperator
from pylabolt.utils.io.io_operator import InputOutputOperator
from pylabolt.parallel.backend import Backend
from pylabolt.parallel.MPI.MPI_operator import MPIOperator
from pylabolt.core.state import State
from pylabolt.core.solver_config import SolverConfig
from pylabolt.collision.collision_operator import CollisionOperator
from pylabolt.collision.force_operator import ForceOperator
from pylabolt.phase_field.phase_field_operator import PhaseFieldOperator
from pylabolt.compute_fields.compute_fields_operator\
    import ComputeFieldsOperator
from pylabolt.streaming.streaming_operator import StreamingOperator
from pylabolt.boundary.boundary_operator import BoundaryOperator
from pylabolt.obstacle.obstacle_operator import ObstacleOperator


CONFIG = {
    "solver_name": "phaseFieldLB",
    "physics": {
        "fluid": {
            "fields": {
                "velocity": ("float", "dim"),
                "density": ("float", None),
                "pressure": ("float", None),
                "force_field_fluid": ("float", "dim"),
                "viscous_correction_force": ("float", "dim"),
                "pressure_correction_force": ("float", "dim"),
                "surface_tension_force": ("float", "dim"),
                "kin_visc": ("float", None),
                # Populations must be named: pop_<physics>, pop_<physics>_new
                # Example: for physics = fluid,
                # populations: pop_fluid, pop_fluid_new
                "pop_fluid": ("float", "lattice_directions"),
                "pop_fluid_new": ("float", "lattice_directions"),
            },
            "transport": {
                "kin_visc_1": "float",
                "kin_visc_2": "float",
                "density_1": "float",
                "density_2": "float",
                "surface_tension": "float"
            },
            "equilibrium_models": (
                "velocity_based_second_order",
            ),
            "forcing_models": (
                "guo_linear",
                "guo_second_order"
            ),
            "collision_models": (
                "BGK",
                "MRT"
            ),
            "collision_config": {
                "scalar": ("fluid", "pressure"),
                "vector": ("fluid", "velocity"),
                "force": ("fluid", "force_field_fluid"),
                "pre_collision_pop": "pop_fluid_new",
                "post_collision_pop": "pop_fluid",
            },
            "streaming_type": "no_scalar_based",
            "streaming_config": {
                "scalar": None,
                "pre_streaming_pop": "pop_fluid",
                "post_streaming_pop": "pop_fluid_new",
            },
            "boundary_condition_type": "no_density_based",
            "compute_fields_config": {
                "type": "velocity_based",
                "moment_fields": {
                    "pop_fluid_new": ("pressure", "velocity")
                },
                "force": "force_field_fluid"
            },
        },
        "phase": {
            "fields": {
                "phase_field": ("float", None),
                "grad_phase_field": ("float", "dim"),
                "lap_phase_field": ("float", None),
                "force_field_phase": ("float", "dim"),
                # Populations must be named: pop_<physics>, pop_<physics>_new
                # Example: for physics = phase,
                # populations: pop_phase, pop_phase_new
                "pop_phase": ("float", "lattice_directions"),
                "pop_phase_new": ("float", "lattice_directions"),
            },
            "transport": {
                "mobility": "float",
                "interface_width": "float"
            },
            "equilibrium_models": (
                "density_based_second_order",
            ),
            "forcing_models": (
                "guo_linear",
            ),
            "collision_models": (
                "BGK",
            ),
            "collision_config": {
                "scalar": ("phase", "phase_field"),
                "vector": ("fluid", "velocity"),
                "force": ("phase", "force_field_phase"),
                "pre_collision_pop": "pop_phase_new",
                "post_collision_pop": "pop_phase",
            },
            "streaming_type": "scalar_based",
            "streaming_config": {
                "scalar": "phase_field",
                "pre_streaming_pop": "pop_phase",
                "post_streaming_pop": "pop_phase_new",
            },
            "boundary_condition_type": "density_based",
            "compute_fields_config": {
                "type": "density_based",
                "moment_fields": {
                    "pop_phase_new": ("phase_field",)
                },
                "force": None
            },
        }
    },
    "obstacle_kernels_type": "single_phase",
    "residue_fields": {
        "fluid": ("density", "velocity"),
        "phase": ("phase_field",)
    },
    "save_fields": {
        "fluid": ("density", "pressure", "velocity"),
        "phase": ("phase_field",),
        "geometry": ("solid", "solid_id")
    }
}


class Solver:
    def __init__(self, comm, backend, n_threads):
        mpi_rank = comm.Get_rank()
        print_log(f"{'Solver':<10}: phaseFieldLB", mpi_rank, verbose=True)
        self.solver_config = SolverConfig(
            CONFIG,
            comm,
            mpi_rank
        )
        simulation = load_simulation(comm, mpi_rank)
        self.state = State(
            simulation,
            self.solver_config,
            comm,
            mpi_rank
        )
        self.backend = Backend(
            comm,
            self.state,
            backend,
            n_threads
        )
        self.mpi_operator = MPIOperator(
            self.solver_config,
            comm,
            self.state,
        )
        self.collision_operator = CollisionOperator(
            simulation,
            self.solver_config,
            self.state,
            comm
        )
        self.force_operator = ForceOperator(
            simulation,
            self.solver_config,
            self.state,
            comm,
            collision_operator=self.collision_operator
        )
        self.phase_field_operator = PhaseFieldOperator(
            simulation,
            self.solver_config,
            self.state,
            self.collision_operator,
            self.force_operator,
            comm,
        )
        self.compute_fields_operator = ComputeFieldsOperator(
            self.solver_config,
            self.state
        )
        self.streaming_operator = StreamingOperator(
            self.solver_config,
            self.state
        )
        self.boundary_operator = BoundaryOperator(
            self.solver_config,
            self.state
        )
        self.obstacle_operator = ObstacleOperator(
            self.solver_config,
            self.state,
            self.force_operator
        )
        self.residue_operator = ResidueOperator(
            self.solver_config,
            self.state,
            comm
        )
        self.io_operator = InputOutputOperator(
            self.solver_config,
            self.state,
            self.backend,
            comm
        )
        self.logger = SimulationStatusLogger(
            self.state.proc_domain.mpi_rank,
            verbose=True
        )

    def set_backend(self, verbose=True):
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)
        print_log("Setting simulation backend...\n",
                  self.state.proc_domain.mpi_rank, verbose)

        self.state.set_backend(self.backend)
        self.mpi_operator.set_backend(self.state, self.backend)
        self.collision_operator.set_backend(self.state, self.backend)
        self.force_operator.set_backend(self.state, self.backend)
        self.phase_field_operator.set_backend(self.state, self.backend)
        self.compute_fields_operator.set_backend(self.state, self.backend)
        self.streaming_operator.set_backend(self.state, self.backend)
        self.boundary_operator.set_backend(self.state, self.backend)
        self.obstacle_operator.set_backend(self.state, self.backend)
        self.residue_operator.set_backend(self.state, self.backend)
        self.io_operator.set_backend(self.state, self.backend)

        print_log("\nSetting simulation backend done!",
                  self.state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)

    def single_time_step(
        self,
        verbose=True
    ):
        self.compute_fields_operator.compute_fields(
            self.state,
            self.backend,
            physics={"phase": ["phase_field"]}
        )
        self.compute_fields_operator.compute_fields(
            self.state,
            self.backend,
            physics={"fluid": ["pressure"]}
        )
        self.obstacle_operator.move_obstacles(
            self.state,
            self.backend,
            self.mpi_operator
        )
        self.mpi_operator.halo_exchange(
            self.state,
            self.backend,
            float_buffers=["phase_field"]
        )
        self.phase_field_operator.apply_wetting_condition(
            self.state,
            self.backend
        )
        self.mpi_operator.halo_exchange(
            self.state,
            self.backend,
            float_buffers=["phase_field"]
        )
        self.phase_field_operator.compute_phase_field_gradient(
            self.state,
            self.backend
        )
        self.phase_field_operator.compute_force_field(
            self.state,
            self.backend,
            physics=["fluid", "phase"]
        )
        self.compute_fields_operator.compute_fields(
            self.state,
            self.backend,
            physics={"fluid": ["velocity"]}
        )
        self.collision_operator.collide(
            self.state,
            self.backend,
            physics=["fluid", "phase"]
        )
        self.mpi_operator.halo_exchange(
            self.state,
            self.backend,
            float_buffers=["pop_fluid", "pop_phase"]
        )
        self.streaming_operator.stream(
            self.state,
            self.backend,
            physics=["fluid", "phase"]
        )
        self.boundary_operator.set_boundary(
            self.state,
            self.backend,
            physics=["fluid", "phase"]
        )
        self.obstacle_operator.compute_force_torque(
            self.state,
            self.backend,
            self.mpi_operator
        )

    def compile(self, verbose=True):
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)
        print_log("JIT Compilation starts...\n",
                  self.state.proc_domain.mpi_rank, verbose)

        self.mpi_operator.compile(self.state, self.backend)
        self.collision_operator.compile(self.state, self.backend)
        self.force_operator.compile(self.state, self.backend)
        self.phase_field_operator.compile(self.state, self.backend)
        self.compute_fields_operator.compile(self.state, self.backend)
        self.streaming_operator.compile(self.state, self.backend)
        self.boundary_operator.compile(self.state, self.backend)
        self.obstacle_operator.compile(self.state, self.backend)
        self.residue_operator.compile(self.state, self.backend)
        self.io_operator.compile(self.state, self.backend)

        if self.backend.backend_type == "gpu":
            self.backend.cupy_stream.synchronize()

        if self.backend.backend_type == "cpu":
            self.execute_single_time_step = self.single_time_step
        elif self.backend.backend_type == "gpu":
            with self.backend.cupy_stream:
                self.backend.cupy_stream.begin_capture()
                self.single_time_step()
                self.graph = self.backend.cupy_stream.end_capture()
            self.execute_single_time_step = self.graph_launch

        print_log("\nJIT Compilation done!",
                  self.state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)

    def graph_launch(self):
        self.graph.launch(self.backend.cupy_stream)

    def verify_kernel_signatures(self, verbose=True):
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)
        print_log("Kernel signature verification selected, check starts...\n",
                  self.state.proc_domain.mpi_rank, verbose)

        args = (self.state, self.backend)
        self.mpi_operator.verify_kernel_signatures(*args)
        self.obstacle_operator.verify_kernel_signatures(*args)
        self.collision_operator.verify_kernel_signatures(*args)
        self.force_operator.verify_kernel_signatures(*args)
        self.phase_field_operator.verify_kernel_signatures(*args)
        self.streaming_operator.verify_kernel_signatures(*args)
        self.compute_fields_operator.verify_kernel_signatures(*args)
        self.boundary_operator.verify_kernel_signatures(*args)
        self.residue_operator.verify_kernel_signatures(*args)
        self.io_operator.verify_kernel_signatures(*args)

        print_log("\nKernel signature verification done!",
                  self.state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)

    def run(
        self,
        verbose=True
    ):
        print_log("\n" + "-" * 80, self.state.proc_domain.mpi_rank, verbose)
        print_log(
            "Running simulation...\n", self.state.proc_domain.mpi_rank,
            verbose
        )

        """ Initialization """
        self.obstacle_operator.initialize_obstacles(
            self.state,
            self.backend,
            self.mpi_operator
        )
        self.collision_operator.initialize_pop(
            self.state,
            self.backend,
            physics=["fluid", "phase"]
        )

        """ Compute initial forces """
        self.boundary_operator.compute_force(
            self.state,
            self.backend,
            self.mpi_operator,
            time_step=0
        )
        self.obstacle_operator.compute_force_torque(
            self.state,
            self.backend,
            self.mpi_operator
        )

        """ Write initial data """
        self.io_operator.write_fields(
            self.state,
            self.backend,
            self.state.control.start_time
        )
        self.io_operator.write_histories(
            self.state,
            self.backend,
            time_step=0
        )

        run_time_start = time.perf_counter()

        """ Start time-loop """
        for time_step in range(
            self.state.control.start_time + 1,
            self.state.control.end_time + 1,
        ):
            self.execute_single_time_step()

            self.boundary_operator.compute_force(
                self.state,
                self.backend,
                self.mpi_operator,
                time_step
            )
            # TODO: synchronize before residue computation?
            self.residue_operator.compute_residues(
                self.state,
                self.backend,
                self.mpi_operator,
                time_step
            )
            self.logger.log_data(
                self.state,
                time_step,
                res_density=self.residue_operator.residues["res_density"],
                res_velocity=self.residue_operator.residues["res_velocity"],
                res_phase_field=self.residue_operator.
                residues["res_phase_field"]
            )
            self.io_operator.write_fields(
                self.state,
                self.backend,
                time_step
            )
            self.io_operator.write_histories(
                self.state,
                self.backend,
                time_step
            )
        """ End time-loop """

        self.backend.synchronize()
        run_time = time.perf_counter() - run_time_start
        print_log("\n" + "-" * 80, self.state.proc_domain.mpi_rank, verbose)
        print_log(
            f"{'Simulation complete, run time':<30}: "
            f"{str(run_time) + ' s':<30}",
            self.state.proc_domain.mpi_rank,
            verbose
        )
        print_log("-" * 80, self.state.proc_domain.mpi_rank, verbose)


def main(comm, backend, n_threads, debug_mode=False):
    solver = Solver(comm, backend, n_threads)
    solver.set_backend()
    solver.compile()
    solver.run()
    if debug_mode:
        solver.verify_kernel_signatures()
