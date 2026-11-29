from pylabolt.utils.helpers import print_log


class Transport:
    def __init__(
        self,
        control,
        domain,
        simulation,
        physics_type,
        transport_config,
        verbose=True
    ):
        """
        Container for transport properties information
        Attributes:

        """
        print_log("-" * 80, domain.mpi_rank, verbose)
        print_log("Setting " + physics_type + " transport properties...\n",
                  domain.mpi_rank, verbose)
        if not hasattr(simulation, "transport_dict"):
            raise ValueError("transport_dict not found in simulation.py file")
        transport_dict = simulation.transport_dict

        self.transport_properties = []
        for parameter_name in transport_config:
            if parameter_name not in transport_dict[physics_type]:
                raise ValueError(
                    parameter_name + " missing in transport_dict: " +
                    physics_type
                )
            parameter = transport_dict[physics_type][parameter_name]
            if not isinstance(parameter, (float, int)):
                raise ValueError(parameter_name + " must be a float/int")
            setattr(
                self,
                parameter_name,
                control.precision(parameter)
            )
            print_log(
                f"{parameter_name:10s}: {parameter}",
                domain.mpi_rank, verbose
            )
            self.transport_properties.append(parameter_name)

        print_log("\nSetting " + physics_type + " transport properties done!",
                  domain.mpi_rank, verbose)
        print_log("-" * 80, domain.mpi_rank, verbose)

    def set_backend(
        self,
        backend
    ):
        """
        Configure backend attributes for transport object
        Args:

        Returns:

        """
        if backend.backend_type == "gpu":
            self._device_attrs = self.transport_properties
            for arg_name in self._device_attrs:
                arg_device = backend.allocate_to_device(
                    getattr(self, arg_name)
                )
                setattr(self, arg_name + "_device", arg_device)
