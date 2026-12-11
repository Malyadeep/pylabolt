import numpy as np


class Fields:
    def __init__(
        self,
        control,
        lattice,
        domain,
        fields_config
    ):
        """
        Container for time evolving fields of the system
        Attributes:

        """
        dim = len(domain.shape)
        self.fields_list = []
        for field_name in fields_config:
            components = None
            dtype = fields_config[field_name][0]
            if fields_config[field_name][0] == "float":
                dtype = control.precision
            if fields_config[field_name][1] == "dim":
                components = dim
            elif fields_config[field_name][1] == "lattice_directions":
                components = lattice.no_of_directions
            field_array = self.allocate_memory(
                domain.size,
                dtype,
                components=components
            )
            setattr(
                self,
                field_name,
                field_array
            )
            self.fields_list.append(field_name)

    def allocate_memory(
        self,
        size,
        dtype,
        components=None
    ):
        """
        Allocates memory and returns numpy array
        Args;
            size: int - domain size (Nx * Ny)
            dtype: data-type
            components: int, default=None
        Returns:
            array (size, components), dtype=dtype
        """
        if components is None:
            return np.zeros((size,), dtype=dtype)
        else:
            return np.zeros((size, components), dtype=dtype)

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
                self.ghost_node[ind] = True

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
            self._device_attrs = self.fields_list
            for arg_name in self._device_attrs:
                arg_device = backend.allocate_to_device(
                    getattr(self, arg_name)
                )
                setattr(self, arg_name + "_device", arg_device)
