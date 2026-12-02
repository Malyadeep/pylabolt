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
            "surface_normals": ("float", "dim")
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
            self.fields.set_backend(backend)
