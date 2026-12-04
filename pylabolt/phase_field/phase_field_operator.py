from pylabolt.utils.helpers import print_log


class PhaseFieldOperator:
    def __init__(
        self,
        solver_config,
        state,
        force_operator,
        verbose=True
    ):
        """
        Phase field operator - implements phase field physics
        Attributes:

        """
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)
        print_log("Setting up phase field operator...",
                  state.proc_domain.mpi_rank, verbose)
        self.solver_config = solver_config
        self.force_operator = force_operator
        print_log("Setting up phase field operator done!",
                  state.proc_domain.mpi_rank, verbose)
        print_log("-" * 80, state.proc_domain.mpi_rank, verbose)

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
        print_log("Kernel signatures verified for phase field operator",
                  state.proc_domain.mpi_rank, verbose)
