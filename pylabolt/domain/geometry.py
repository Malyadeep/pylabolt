from pylabolt.core.fields import Fields


class Geometry:
    def __init__(
        self,
        control,
        lattice,
        domain
    ):
        """
        Container for domain geometry state
        Attributes:

        """
        fields_config = {
            "solid": (bool, None),
            "solid_id": (int, None),
            "solid_boundary": (bool, None),
            "fluid_boundary": (bool, None),
            "ghost_node": (bool, None),
            "periodic_boundary": (bool, None),
        }
        self.fields = Fields(
            control,
            lattice,
            domain,
            fields_config
        )
        self.fields.solid_id[:] = -1
        self.init_ghost_nodes(domain)

    def init_ghost_nodes(self, domain):
        """
        Initializes ghost node markers
        Args:
            domain: domain object
        Returns:
            None
        """
        Nx, Ny = domain.shape
        for ind in range(domain.size):
            i = ind // domain.shape[1]
            j = ind - i * domain.shape[1]
            if i == 0 or j == 0 or i == Nx - 1 or j == Ny - 1:
                self.fields.ghost_node[ind] = True

    def set_backend(
        self,
        backend
    ):
        """
        Configure backend attributes for fields object
        Args:

        Returns:

        """
        if backend.backend_type == "gpu":
            self._device_attrs = [
                "solid",
                "solid_id",
                "solid_boundary",
                "fluid_boundary",
                "ghost_node",
                "periodic_boundary",
                "surface_normals"
            ]
            if self.fluid:
                self._device_attrs.extend([
                    "velocity",
                    "density",
                    "pressure",
                    "force_field",
                    "pop_fluid",
                    "pop_fluid_new"
                ])
            if self.phase:
                self._device_attrs.extend([
                    "phase_field",
                    "grad_phase_field",
                    "lap_phase_field",
                    "surface_tension_force",
                    "pressure_corr_force",
                    "viscous_corr_force",
                    "curvature",
                    "phase_field_solid",
                    "pop_phase",
                    "pop_phase_new"
                ])
            for arg_name in self._device_attrs:
                arg_device = backend.allocate_to_device(
                    getattr(self, arg_name)
                )
                setattr(self, arg_name + "_device", arg_device)
