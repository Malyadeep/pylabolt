import numpy as np

from pylabolt.utils.helpers import print_log
from pylabolt.obstacle.reconstruct.kernels_cpu import (
    construct_circle,
    construct_ellipse
)
from pylabolt.core.fields import Fields


class Obstacle:
    def __init__(
        self,
        simulation,
        solver_config,
        control,
        mesh,
        domain,
        lattice,
        geometry,
        boundary,
        verbose=True
    ):
        """
        Container for obstacle information
        Attributes:

        """
        print_log("-" * 80, domain.mpi_rank, verbose)
        print_log("Setting up obstacles...\n",
                  domain.mpi_rank, verbose)
        if not hasattr(simulation, "obstacle_dict"):
            raise ValueError(
                "obstacle_dict not found in simulation.py file"
            )
        self.obstacle_dict = simulation.obstacle_dict
        self.compute_force_torque = False
        self.ref_point_torque = np.zeros(2, dtype=control.precision)
        self.write_obstacle_data = False
        self.write_interval = 1
        self.obstacles = []

        # TODO: Make this a registry framework | currently if-else
        fields_config = {
            "solid_velocity": ("float", "dim"),
            "solid_density": ("float", None),
        }
        for physics_type in solver_config.physics:
            if physics_type == "phase":
                fields_config.update({
                    "solid_phase_field": ("float", None)
                })
        self.fields = Fields(
            control,
            lattice,
            domain,
            fields_config
        )

        # ------- Read and initialize obstacles ------- #
        self.read_obstacle_dict(
            control,
            mesh,
            domain,
            geometry,
            self.fields,
            boundary,
            verbose=verbose
        )

        self.no_of_obstacles = len(self.obstacles)
        self.all_obstacles_static = True
        for obstacle in self.obstacles:
            if not obstacle.static:
                self.all_obstacles_static = False
                break
        if not self.all_obstacles_static and not self.compute_force_torque:
            raise ValueError(
                "If any obstacle is not static, "
                "then compute_force_torque must be True"
            )

        print_log("Setting up obstacles done!",
                  domain.mpi_rank, verbose)
        print_log("-" * 80, domain.mpi_rank, verbose)

    def read_obstacle_dict(
        self,
        control,
        mesh,
        domain,
        geometry,
        obstacle_fields,
        boundary,
        verbose=True
    ):
        """
        Reads obstacle_dict and creates obstacles
        Args:

        Returns:

        """
        if "options" not in self.obstacle_dict:
            raise ValueError("options missing in obstacle_dict")
        options_dict = self.obstacle_dict["options"]
        self.read_options_dict(
            options_dict,
            domain,
            control,
            verbose
        )
        key_list = list(self.obstacle_dict.keys())
        key_list.remove("options")
        for obstacle_id, key in enumerate(key_list):
            user_obstacle_name = key
            user_obstacle_dict = self.obstacle_dict[key]
            self.read_user_obstacle_dict(
                obstacle_id,
                user_obstacle_name,
                user_obstacle_dict,
                control,
                mesh,
                domain,
                geometry,
                obstacle_fields,
                boundary,
                verbose=verbose
            )

    def read_options_dict(
        self,
        options_dict,
        domain,
        control,
        verbose
    ):
        """
        Reads and sets options for obstacle_dict
        Args:

        Returns:

        """
        print_log("Setting obstacle options", domain.mpi_rank, verbose)
        if "compute_force_torque" in options_dict:
            self.compute_force_torque = options_dict["compute_force_torque"]
            if not isinstance(self.compute_force_torque, (bool, np.bool_)):
                raise ValueError(
                    "compute_force_torque must be bool:" +
                    " True/False (default: False)"
                )
        print_log(
            "compute_force_torque: " + str(self.compute_force_torque),
            domain.mpi_rank,
            verbose=verbose
        )
        if "ref_point_torque" in options_dict:
            if self.compute_force_torque is False:
                print_log(
                    "WARNING! ref_point_torque ignored in "
                    "obstacle_dict options as compute_force_torque is False",
                    domain.mpi_rank,
                    verbose=verbose
                )
            else:
                ref_point_torque = options_dict["ref_point_torque"]
                if not isinstance(ref_point_torque, list):
                    raise ValueError(
                        "ref_point_torque must be list: (x, y)"
                    )
                self.ref_point_torque = np.array(
                    ref_point_torque, dtype=control.precision
                )
        print_log(
            "ref_point_torque: " + str(self.ref_point_torque),
            domain.mpi_rank,
            verbose=verbose
        )
        if "write_obstacle_data" in options_dict:
            self.write_obstacle_data = True
            temp_dict = options_dict["write_obstacle_data"]
            if "interval" not in temp_dict:
                raise ValueError("interval missing obstacle_dict options!")
            self.write_interval = temp_dict["interval"]
            if not (isinstance(self.write_interval, (int, type(None)))):
                raise ValueError(
                    "interval must be int or None in obstacle_dict options"
                )
            if (isinstance(self.write_interval, int)
                    and self.write_interval <= 0):
                raise ValueError(
                    "if interval is int then it must be > 0"
                    " in obstacle_dict options"
                )
        print_log(
            "write_obstacle_data: " + str(self.write_obstacle_data),
            domain.mpi_rank,
            verbose=verbose
        )
        if self.write_obstacle_data:
            print_log(
                "write_interval: " + str(self.write_interval),
                domain.mpi_rank,
                verbose=verbose
            )
        print_log("Obstacle options set\n", domain.mpi_rank, verbose)

    def read_user_obstacle_dict(
        self,
        obstacle_id,
        user_obstacle_name,
        user_obstacle_dict,
        control,
        mesh,
        domain,
        geometry,
        obstacle_fields,
        boundary,
        verbose=True
    ):
        """
        Reads user-defined obstacle dictionaries and
        creates obstacle elements for each boundaries
        Args:

        Returns:

        """
        if "type" not in user_obstacle_dict:
            raise ValueError(
                "type missing in obstacle: " + user_obstacle_name
            )
        obstacle_type = user_obstacle_dict["type"]

        if obstacle_type == "circle":
            obstacle = Circle(
                obstacle_id,
                user_obstacle_name,
                user_obstacle_dict,
                control,
                domain,
                mesh,
                geometry,
                obstacle_fields,
                boundary
            )
        elif obstacle_type == "ellipse":
            obstacle = Ellipse(
                obstacle_id,
                user_obstacle_name,
                user_obstacle_dict,
                control,
                domain,
                mesh,
                geometry,
                obstacle_fields,
                boundary
            )
        elif obstacle_type == "custom":
            pass
            # TODO: creation of custom obstacle from user-defined
            # function or txt file
            # obstacle = create_custom_obstacle()
        else:
            raise ValueError("Unsupported obstacle type: " + obstacle_type)

        self.obstacles.append(obstacle)

        self.log_obstacle_data(
            obstacle,
            domain,
            verbose=verbose
        )

    def log_obstacle_data(
        self,
        obstacle,
        domain,
        verbose=True
    ):
        """
        Prints user-defined obstacle data to std-out after validation
        Args:

        Returns:

        """
        for key, value in obstacle.properties.items():
            print_log(f"{key:20s}: {value}", domain.mpi_rank, verbose)
        if obstacle.static is False:
            for key, value in obstacle.motion_properties.items():
                print_log(f"{key:20s}: {value}", domain.mpi_rank, verbose)

        print_log("\n", domain.mpi_rank, verbose)

    def set_backend(
        self,
        backend
    ):
        """
        Configure backend attributes for obstacle object
        Args:

        Returns:

        """
        if backend.backend_type == "gpu":
            for field_name in self.fields.fields_list:
                field_device = backend.allocate_to_device(
                    getattr(self.fields, field_name)
                )
                setattr(self.fields, field_name + "_device", field_device)
        if self.no_of_obstacles > 0:
            self.obstacle_data = ObstacleData(self.obstacles)
            if backend.backend_type == "gpu":
                self.obstacle_data.setup_device(backend)
                for current_obstacle in self.obstacles:
                    for arg_name in current_obstacle.device_attrs:
                        arg_device = backend.allocate_to_device(
                            getattr(current_obstacle, arg_name)
                        )
                        setattr(
                            current_obstacle,
                            arg_name + "_device",
                            arg_device
                        )


class ObstacleData:
    def __init__(
        self,
        obstacles
    ):
        """
        Contains data for obstacle properties for continuous modification
        Attributes:

        """
        self.N = len(obstacles)
        self.dtype = obstacles[0].force.dtype
        self.id = np.zeros((self.N, 1), dtype=int)
        self.force = np.zeros((self.N, 2), dtype=self.dtype)
        self.torque = np.zeros((self.N, 1), dtype=self.dtype)
        self.linear_velocity = np.zeros((self.N, 2), dtype=self.dtype)
        self.angular_velocity = np.zeros((self.N, 1), dtype=self.dtype)
        self.center = np.zeros((self.N, 2), dtype=self.dtype)
        self.ref_point = np.zeros((self.N, 2), dtype=self.dtype)
        self.inclination_angle = np.zeros((self.N, 1), dtype=self.dtype)
        self.solid_density_value = np.zeros((self.N, 1), dtype=self.dtype)
        self.mass = np.zeros((self.N, 1), dtype=self.dtype)
        self.moment_of_inertia = np.zeros((self.N, 1), dtype=self.dtype)
        self.static = np.ones((self.N, 1), dtype=bool)
        self.calculated = np.zeros((self.N, 1), dtype=bool)
        self.rotation_allowed = np.zeros((self.N, 1), dtype=bool)
        self.translation_allowed = np.zeros((self.N, 1), dtype=bool)

        for itr in range(self.N):
            current_obstacle = obstacles[itr]
            self.id[itr, 0] = current_obstacle.id
            self.force[itr, :] = current_obstacle.force
            self.torque[itr, 0] = current_obstacle.torque
            self.linear_velocity[itr, :] = current_obstacle.linear_velocity
            self.angular_velocity[itr, 0] = current_obstacle.angular_velocity
            self.center[itr, :] = current_obstacle.center
            self.inclination_angle[itr, 0] = current_obstacle.inclination_angle
            self.ref_point[itr, :] = current_obstacle.ref_point
            self.mass[itr, 0] = current_obstacle.mass
            self.moment_of_inertia[itr, 0] = current_obstacle.moment_of_inertia
            self.solid_density_value[itr, 0] = current_obstacle.solid_density_value
            self.static[itr, 0] = current_obstacle.static
            self.calculated[itr, 0] = current_obstacle.calculated
            self.rotation_allowed[itr, 0] = current_obstacle.rotation_allowed
            self.translation_allowed[itr, 0] =\
                current_obstacle.translation_allowed

    def setup_device(
        self,
        backend
    ):
        """
        Allocates obstacle data arrays to GPU memory
        Args:
            backend: Backend object
        Returns:
            None
        """
        self.id_device = backend.allocate_to_device(self.id)
        self.force_device = backend.allocate_to_device(self.force)
        self.torque_device = backend.allocate_to_device(self.torque)
        self.linear_velocity_device = backend.allocate_to_device(
            self.linear_velocity
        )
        self.angular_velocity_device = backend.allocate_to_device(
            self.angular_velocity
        )
        self.center_device = backend.allocate_to_device(self.center)
        self.inclination_angle_device = backend.allocate_to_device(
            self.inclination_angle
        )
        self.ref_point_device = backend.allocate_to_device(self.ref_point)
        self.mass_device = backend.allocate_to_device(self.mass)
        self.moment_of_inertia_device = backend.allocate_to_device(
            self.moment_of_inertia
        )
        self.solid_density_value_device = backend.allocate_to_device(
            self.solid_density_value
        )
        self.static_device = backend.allocate_to_device(self.static)
        self.calculated_device = backend.allocate_to_device(self.calculated)
        self.rotation_allowed_device = backend.allocate_to_device(
            self.rotation_allowed
        )
        self.translation_allowed_device = backend.allocate_to_device(
            self.translation_allowed
        )


class Circle:
    def __init__(
        self,
        obstacle_id,
        user_obstacle_name,
        user_obstacle_dict,
        control,
        domain,
        mesh,
        geometry,
        obstacle_fields,
        boundary
    ):
        """
        Container object for obstacle type: circle
        Attributes:

        """
        self.id = obstacle_id
        self.name = user_obstacle_name
        self.type = "circle"
        self.solid_boundary_nodes = []
        self.fluid_boundary_nodes = []
        self.surface_normals_solid = []
        self.surface_normals_fluid = []
        self.force = np.zeros(2, dtype=control.precision)
        self.torque = control.precision(0)
        self.motion_type = None
        self.degree_of_freedom = None
        self.linear_velocity = np.zeros(2, dtype=control.precision)
        self.angular_velocity = control.precision(0)
        self.static = True
        self.calculated = False
        self.rotation_allowed = False
        self.translation_allowed = False

        if "radius" not in user_obstacle_dict:
            raise ValueError(
                "radius missing in obstacle: " + user_obstacle_name
            )
        radius = user_obstacle_dict["radius"]
        if type(radius) not in (float, int):
            raise ValueError(
                "radius must be float or int for obstacle type circle: " +
                user_obstacle_name
            )
        self.radius = control.precision(radius)

        if "center" not in user_obstacle_dict:
            raise ValueError(
                "center missing in obstacle: " + user_obstacle_name
            )
        center = user_obstacle_dict["center"]
        if not isinstance(center, list):
            raise ValueError(
                "center must be list for obstacle type circle: " +
                user_obstacle_name
            )
        self.center = np.array(center, dtype=control.precision)
        self.ref_point = self.center

        self.inclination_angle = control.precision(0)

        if "density" not in user_obstacle_dict:
            raise ValueError(
                "density missing in obstacle: " + user_obstacle_name
            )
        solid_density_value = user_obstacle_dict["density"]
        if type(solid_density_value) not in (float, int):
            raise ValueError(
                "density must be float or int for obstacle type circle: " +
                user_obstacle_name
            )
        self.solid_density_value = control.precision(solid_density_value)

        if "static" not in user_obstacle_dict:
            raise ValueError(
                "static missing in obstacle: " + user_obstacle_name
            )
        static = user_obstacle_dict["static"]
        if not isinstance(static, (bool, np.bool_)):
            raise ValueError(
                "static must be True/False for obstacle type circle: " +
                user_obstacle_name
            )
        self.static = static

        self.mass = (np.pi * self.radius * self.radius * self.solid_density_value)
        self.moment_of_inertia = self.mass * self.radius * self.radius / 2

        if not self.static:
            if "solid_motion_dict" not in user_obstacle_dict:
                raise ValueError(
                    "solid_motion_dict missing in obstacle: " +
                    user_obstacle_name
                )
            solid_motion_dict = user_obstacle_dict["solid_motion_dict"]
            for key in [
                "type",
                "degree_of_freedom",
                "linear_velocity",
                "angular_velocity"
            ]:
                if key not in solid_motion_dict:
                    raise ValueError(
                        key + " missing in solid_motion_dict: " +
                        user_obstacle_name
                    )
            self.motion_type = solid_motion_dict["type"]
            if self.motion_type not in ["fixed_velocity", "calculated"]:
                raise ValueError(
                    "Unsupported motion type: " + self.motion_type +
                    " in obstacle: " + user_obstacle_name
                )
            self.degree_of_freedom = solid_motion_dict["degree_of_freedom"]
            if self.degree_of_freedom not in [
                "rotation",
                "translation",
                "both"
            ]:
                raise ValueError(
                    "Unsupported degree of freedom: " + self.degree_of_freedom
                    + " in obstacle: " + user_obstacle_name
                )
            self.linear_velocity = solid_motion_dict["linear_velocity"]
            if not isinstance(self.linear_velocity, list):
                raise ValueError(
                    "linear_velocity must be list [ux, uy]: " +
                    user_obstacle_name
                )
            self.linear_velocity = np.array(
                self.linear_velocity, dtype=control.precision
            )
            self.angular_velocity = solid_motion_dict["angular_velocity"]
            if not isinstance(self.angular_velocity, (int, float)):
                raise ValueError(
                    "angular_velocity must be int/float: " +
                    user_obstacle_name
                )
            self.angular_velocity = np.array(
                self.angular_velocity, dtype=control.precision
            )

            if self.motion_type == "calculated":
                self.calculated = True
            if self.degree_of_freedom == "rotation":
                self.rotation_allowed = True
            elif self.degree_of_freedom == "translation":
                self.translation_allowed = True
            elif self.degree_of_freedom == "both":
                self.rotation_allowed = True
                self.translation_allowed = True

        self.reconstruct_args = (
            self.center,
            self.radius
        )

        construct_circle(
            domain.size,
            domain.shape,
            domain.offset,
            mesh.grid_global_shape,
            boundary.x_periodic,
            boundary.y_periodic,
            geometry.fields.solid,
            geometry.fields.solid_id,
            geometry.fields.ghost_node,
            obstacle_fields.solid_density,
            obstacle_fields.solid_velocity,
            np.array([self.linear_velocity]),
            np.array([[self.angular_velocity]]),
            np.array([[self.solid_density_value]]),
            np.array([self.center]),
            self.radius,
            self.id,
            0
        )

    @property
    def properties(self):
        return {
            "obstacle id": self.id,
            "obstacle name": self.name,
            "obstacle type": self.type,
            "density": self.solid_density_value,
            "center": [float(item) for item in self.center],
            "radius": self.radius,
            "static obstacle": self.static
        }

    @property
    def motion_properties(self):
        return {
            "motion_type": self.motion_type,
            "degree_of_freedom": self.degree_of_freedom,
            "linear_velocity": [float(item) for item in self.linear_velocity],
            "angular_velocity": self.angular_velocity
        }

    @property
    def device_attrs(self):
        return [
            "id",
            "radius"
        ]


class Ellipse:
    def __init__(
        self,
        obstacle_id,
        user_obstacle_name,
        user_obstacle_dict,
        control,
        domain,
        mesh,
        geometry,
        obstacle_fields,
        boundary
    ):
        """
        Container object for obstacle type: circle
        Attributes:

        """
        self.id = obstacle_id
        self.name = user_obstacle_name
        self.type = "ellipse"
        self.solid_boundary_nodes = []
        self.fluid_boundary_nodes = []
        self.surface_normals_solid = []
        self.surface_normals_fluid = []
        self.force = np.zeros(2, dtype=control.precision)
        self.torque = control.precision(0)
        self.motion_type = None
        self.degree_of_freedom = None
        self.linear_velocity = np.zeros(2, dtype=control.precision)
        self.angular_velocity = control.precision(0)
        self.static = True
        self.calculated = False
        self.rotation_allowed = False
        self.translation_allowed = False

        if "semi_major_axis" not in user_obstacle_dict:
            raise ValueError(
                "semi_major_axis missing in obstacle: " + user_obstacle_name
            )
        semi_major_axis = user_obstacle_dict["semi_major_axis"]
        if type(semi_major_axis) not in (float, int):
            raise ValueError(
                "semi_major_axis must be float or int for obstacle" +
                " type ellipse: " + user_obstacle_name
            )
        self.semi_major_axis = control.precision(semi_major_axis)

        if "semi_minor_axis" not in user_obstacle_dict:
            raise ValueError(
                "semi_minor_axis missing in obstacle: " + user_obstacle_name
            )
        semi_minor_axis = user_obstacle_dict["semi_minor_axis"]
        if type(semi_minor_axis) not in (float, int):
            raise ValueError(
                "semi_minor_axis must be float or int for obstacle" +
                " type ellipse: " + user_obstacle_name
            )
        self.semi_minor_axis = control.precision(semi_minor_axis)

        if "inclination_angle" not in user_obstacle_dict:
            raise ValueError(
                "inclination_angle missing in obstacle: " + user_obstacle_name
            )
        inclination_angle = user_obstacle_dict["inclination_angle"]
        if type(inclination_angle) not in (float, int):
            raise ValueError(
                "inclination_angle must be float or int for obstacle" +
                " type ellipse representing angle in degrees: " +
                user_obstacle_name
            )
        self.inclination_angle = control.precision(inclination_angle) *\
            np.pi / 180
        self.cos_alpha = np.cos(self.inclination_angle)
        self.sin_alpha = np.sin(self.inclination_angle)

        if "center" not in user_obstacle_dict:
            raise ValueError(
                "center missing in obstacle: " + user_obstacle_name
            )
        center = user_obstacle_dict["center"]
        if not isinstance(center, list):
            raise ValueError(
                "center must be list for obstacle type ellipse: " +
                user_obstacle_name
            )
        self.center = np.array(center, dtype=control.precision)
        self.ref_point = self.center

        if "density" not in user_obstacle_dict:
            raise ValueError(
                "density missing in obstacle: " + user_obstacle_name
            )
        solid_density_value = user_obstacle_dict["density"]
        if type(solid_density_value) not in (float, int):
            raise ValueError(
                "density must be float or int for obstacle type ellipse: " +
                user_obstacle_name
            )
        self.solid_density_value = control.precision(solid_density_value)

        if "static" not in user_obstacle_dict:
            raise ValueError(
                "static missing in obstacle: " + user_obstacle_name
            )
        static = user_obstacle_dict["static"]
        if not isinstance(static, (bool, np.bool_)):
            raise ValueError(
                "static must be True/False for obstacle type ellipse: " +
                user_obstacle_name
            )
        self.static = static

        self.mass = (
            np.pi * self.semi_major_axis * self.semi_minor_axis *
            self.solid_density_value
        )
        self.moment_of_inertia = self.mass * (
            self.semi_major_axis * self.semi_major_axis +
            self.semi_minor_axis * self.semi_minor_axis
        ) / 4

        if not self.static:
            if "solid_motion_dict" not in user_obstacle_dict:
                raise ValueError(
                    "solid_motion_dict missing in obstacle: " +
                    user_obstacle_name
                )
            solid_motion_dict = user_obstacle_dict["solid_motion_dict"]
            for key in [
                "type",
                "degree_of_freedom",
                "linear_velocity",
                "angular_velocity"
            ]:
                if key not in solid_motion_dict:
                    raise ValueError(
                        key + " missing in solid_motion_dict: " +
                        user_obstacle_name
                    )
            self.motion_type = solid_motion_dict["type"]
            if self.motion_type not in ["fixed_velocity", "calculated"]:
                raise ValueError(
                    "Unsupported motion type: " + self.motion_type +
                    " in obstacle: " + user_obstacle_name
                )
            self.degree_of_freedom = solid_motion_dict["degree_of_freedom"]
            if self.degree_of_freedom not in [
                "rotation",
                "translation",
                "both"
            ]:
                raise ValueError(
                    "Unsupported degree of freedom: " + self.degree_of_freedom
                    + " in obstacle: " + user_obstacle_name
                )
            self.linear_velocity = solid_motion_dict["linear_velocity"]
            if not isinstance(self.linear_velocity, list):
                raise ValueError(
                    "linear_velocity must be list [ux, uy]: " +
                    user_obstacle_name
                )
            self.linear_velocity = np.array(
                self.linear_velocity, dtype=control.precision
            )
            self.angular_velocity = solid_motion_dict["angular_velocity"]
            if not isinstance(self.angular_velocity, (int, float)):
                raise ValueError(
                    "angular_velocity must be int/float: " +
                    user_obstacle_name
                )
            self.angular_velocity = np.array(
                self.angular_velocity, dtype=control.precision
            )

            if self.motion_type == "calculated":
                self.calculated = True
            if self.degree_of_freedom == "rotation":
                self.rotation_allowed = True
            elif self.degree_of_freedom == "translation":
                self.translation_allowed = True
            elif self.degree_of_freedom == "both":
                self.rotation_allowed = True
                self.translation_allowed = True

        self.reconstruct_args = (
            self.center,
            self.semi_major_axis,
            self.semi_minor_axis,
            self.inclination_angle
        )

        construct_ellipse(
            domain.size,
            domain.shape,
            domain.offset,
            mesh.grid_global_shape,
            boundary.x_periodic,
            boundary.y_periodic,
            geometry.fields.solid,
            geometry.fields.solid_id,
            geometry.fields.ghost_node,
            obstacle_fields.solid_density,
            obstacle_fields.solid_velocity,
            np.array([self.linear_velocity]),
            np.array([[self.angular_velocity]]),
            np.array([[self.solid_density_value]]),
            np.array([self.center]),
            self.semi_major_axis,
            self.semi_minor_axis,
            np.array([[self.inclination_angle]]),
            self.id,
            0
        )

    @property
    def properties(self):
        return {
            "obstacle id": self.id,
            "obstacle name": self.name,
            "obstacle type": self.type,
            "density": self.solid_density_value,
            "center": [float(item) for item in self.center],
            "semi-major axis": self.semi_major_axis,
            "semi-minor axis": self.semi_minor_axis,
            "inclination angle": np.rad2deg(self.inclination_angle),
            "static obstacle": self.static
        }

    @property
    def motion_properties(self):
        return {
            "motion_type": self.motion_type,
            "degree_of_freedom": self.degree_of_freedom,
            "linear_velocity": [float(item) for item in self.linear_velocity],
            "angular_velocity": self.angular_velocity
        }

    @property
    def device_attrs(self):
        return [
            "id",
            "semi_major_axis",
            "semi_minor_axis"
        ]


def create_custom_obstacle():
    pass
