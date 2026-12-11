from pylabolt.core.fields import Fields
from pylabolt.core.transport import Transport


class PhysicsState:
    def __init__(
        self,
        simulation,
        control,
        lattice,
        domain,
        physics_type,
        transport_config=None,
        fields_config=None
    ):
        """
        Container for physics state
        Attributes:

        """
        if transport_config is None:
            raise ValueError(
                "Transport config not supplied to PhysicsState."
                " Contact developers!"
            )
        if fields_config is None:
            raise ValueError(
                "Fields config not supplied to PhysicsState."
                " Contact developers!"
            )
        self.transport = Transport(
            control,
            domain,
            simulation,
            physics_type,
            transport_config,
            verbose=True
        )
        self.fields = Fields(
            control,
            lattice,
            domain,
            fields_config
        )

    def set_backend(
        self,
        backend
    ):
        """
        Configure backend attributes for physics state
        Args:

        Returns:

        """
        if backend.backend_type == "gpu":
            self.transport.set_backend(backend)
            self.fields.set_backend(backend)
