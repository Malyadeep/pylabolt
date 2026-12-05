from pylabolt.utils.helpers import print_log
from pylabolt.phase_field.forcing.forcing_operator import ForcingOperator
from pylabolt.phase_field.utils.phase_utils_operator import PhaseUtilsOperator


class PhaseFieldOperator:
    def __init__(
        self,
        simulation,
        solver_config,
        state,
        collision_operator,
        force_operator,
        comm,
        verbose=True
    ):
        """
        Phase field operator - implements phase field physics
        Attributes:

        """
        try:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
            print_log("Setting up phase field operator...",
                      state.proc_domain.mpi_rank, verbose)
            self.solver_config = solver_config
            if not hasattr(simulation, "phase_field_dict"):
                raise ValueError(
                    "phase_field_dict not found in simulation.py file"
                )
            self.phase_field_dict = simulation.phase_field_dict
            self.read_phase_field_dict(state, verbose=verbose)
            self.forcing_operator = ForcingOperator(
                self.phase_field_config,
                solver_config,
                state,
                force_operator,
                collision_operator
            )
            self.phase_utils_operator = PhaseUtilsOperator(
                solver_config,
                state
            )
            print_log("Setting up phase field operator done!",
                      state.proc_domain.mpi_rank, verbose)
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        except Exception as e:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose=True)
            print_log("FATAL ERROR!", state.proc_domain.mpi_rank, verbose=True)
            print_log(str(e), state.proc_domain.mpi_rank, verbose=True)
            comm.Abort()

    def read_phase_field_dict(
        self,
        state,
        verbose=True
    ):
        """
        Read phase field dict
        Args:

        Returns:

        """
        self.phase_field_config = {}
        for key in [
            "viscosity_interpolation",
            "surface_tension_model"
        ]:
            if key not in self.phase_field_dict:
                raise ValueError(f"{key} missing in phase field dict")

        viscosity_interpolation =\
            self.phase_field_dict["viscosity_interpolation"]
        if viscosity_interpolation not in (
            "harmonic",
        ):
            raise ValueError(
                f"Unsupported viscosity interpolation:"
                f" {viscosity_interpolation} in phase field dict"
            )

        surface_tension_model =\
            self.phase_field_dict["surface_tension_model"]
        if surface_tension_model not in (
            "chemical_potential",
        ):
            raise ValueError(
                f"Unsupported surface_tension_model:"
                f" {surface_tension_model} in phase field dict"
            )

        self.phase_field_config.update({
            "viscosity_interpolation": viscosity_interpolation,
            "surface_tension_model": surface_tension_model
        })

        self.log_phase_field_operator_data(state, verbose=verbose)

    def log_phase_field_operator_data(
        self,
        state,
        verbose=False
    ):
        """
        Prints user-defined collision-equilibrium model
        Args:

        Returns:

        """
        for key in self.phase_field_config:
            print_log(
                f"{key:<30}: "
                f"{self.phase_field_config[key]}",
                state.proc_domain.mpi_rank, verbose=verbose
            )

    def compute_phase_field_gradient(
        self,
        state,
        backend
    ):
        """
        Compute phase field gradient using phase_utils_operator
        Args:

        Returns:

        """
        self.phase_utils_operator.compute_phase_field_gradient(
            state,
            backend
        )

    def compute_force_field(
        self,
        state,
        backend,
        physics=[]
    ):
        """
        Compute forces due to phase field using forcing_operator
        Args:

        Returns:

        """
        self.forcing_operator.compute_force_field(
            state,
            backend,
            physics=physics
        )

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile phase field operator kernels
        Args:

        Returns:

        """
        self.phase_utils_operator.compile(state, backend)
        self.forcing_operator.compile(state, backend)
        print_log("Compiled phase field operator",
                  state.proc_domain.mpi_rank, verbose)

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Set backend for phase field operator
        Args:

        Returns:

        """
        self.phase_utils_operator.set_backend(state, backend)
        self.forcing_operator.set_backend(state, backend)
        print_log("Backend set for phase field operator",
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
        self.phase_utils_operator.verify_kernel_signatures(state, backend)
        self.forcing_operator.verify_kernel_signatures(state, backend)
        print_log("Kernel signatures verified for phase field operator",
                  state.proc_domain.mpi_rank, verbose)
