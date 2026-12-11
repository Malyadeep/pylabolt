import pylabolt.core.control as control
import pylabolt.domain.mesh as mesh
import pylabolt.domain.lattice as lattice
import pylabolt.domain.geometry as geometry
import pylabolt.core.physics_state as physics_state
import pylabolt.boundary.boundary as boundary
import pylabolt.obstacle.obstacle as obstacle
import pylabolt.parallel.proc_domain as proc_domain

from pylabolt.core.init_fields import init_fields
from pylabolt.utils.helpers import print_log


class State:
    def __init__(
        self,
        simulation,
        solver_config,
        comm,
        mpi_rank
    ):
        """
        Container for constants and evolving fields
        Attributes:

        """
        self.solver_config = solver_config
        try:
            self.control = control.Control(
                simulation,
                mpi_rank,
                verbose=True
            )

            self.mesh = mesh.Mesh(
                simulation,
                mpi_rank,
                verbose=True
            )

            self.lattice = lattice.Lattice(
                simulation,
                self.control,
                self.mesh,
                mpi_rank,
                verbose=True
            )

            self.proc_domain = proc_domain.ProcDomain(
                simulation,
                self.mesh,
                comm,
                verbose=True
            )

            self.geometry = geometry.Geometry(
                self.control,
                self.lattice,
                self.proc_domain
            )

            for physics_type in solver_config.physics:
                physics_state_tmp = physics_state.PhysicsState(
                    simulation,
                    self.control,
                    self.lattice,
                    self.proc_domain,
                    physics_type,
                    transport_config=solver_config.physics[
                        physics_type
                    ]["transport"],
                    fields_config=solver_config.physics[physics_type]["fields"]
                )
                setattr(
                    self,
                    physics_type,
                    physics_state_tmp
                )

                init_fields(
                    simulation,
                    self.control,
                    self.proc_domain,
                    self.geometry,
                    physics_state_tmp.fields,
                    physics_type,
                    verbose=True
                )

            self.boundary = boundary.Boundary(
                simulation,
                solver_config,
                self.control,
                self.mesh,
                self.proc_domain,
                self.geometry,
                verbose=True
            )

            self.obstacle = obstacle.Obstacle(
                simulation,
                solver_config,
                self.control,
                self.mesh,
                self.proc_domain,
                self.lattice,
                self.geometry,
                self.boundary,
                verbose=True
            )

            # self.set_backend(backend)
            # self.boundary.view_attrs(mpi_rank)
            # var_names = vars(self.fields)
            # for item in var_names:
            #     print(f"{item:<30}: {var_names[item]}")

        except Exception as e:
            print_log("-" * 80, mpi_rank, verbose=True)
            print_log("FATAL ERROR!", mpi_rank, verbose=True)
            print_log(str(e), mpi_rank, verbose=True)
            comm.Abort()

    def set_backend(
        self,
        backend,
        verbose=True
    ):
        """
        Configure backend attributes for state object
        Args:

        Returns:

        """
        self.control.set_backend(backend)
        self.mesh.set_backend(backend)
        self.lattice.set_backend(backend)
        self.geometry.set_backend(backend)
        self.proc_domain.set_backend(backend)
        for physics_type in self.solver_config.physics:
            physics_state = getattr(self, physics_type)
            physics_state.set_backend(backend)
        self.boundary.set_backend(backend)
        self.obstacle.set_backend(backend)
        print_log("Backend set for state", self.proc_domain.mpi_rank, verbose)
