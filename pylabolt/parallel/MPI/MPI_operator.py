import numpy as np
from mpi4py import MPI

from pylabolt.utils.helpers import print_log, deep_getattr
import pylabolt.parallel.MPI.MPI_kernels_cpu as MPI_kernels_cpu
import pylabolt.parallel.MPI.MPI_kernels_gpu as MPI_kernels_gpu


class HaloBuffer:
    def __init__(
        self,
        state,
        field_dict,
        aliases,
        owner,
        dtype
    ):
        """
        Container for MPI communication buffers
        Attributes:

        """
        self.field_dict = field_dict
        self.aliases = aliases
        self.owner = owner
        self.layout = {}
        self.components = 0
        self.offset = 0
        for key in self.field_dict:
            self.components += self.field_dict[key]
            self.register_field(key)
            self.offset += self.field_dict[key]
        self.send_buff_left_right = np.zeros(
            (state.proc_domain.shape[1], self.components),
            dtype=dtype
        )
        self.recv_buff_left_right = np.zeros(
            (state.proc_domain.shape[1], self.components),
            dtype=dtype
        )
        self.send_buff_top_bottom = np.zeros(
            (state.proc_domain.shape[0], self.components),
            dtype=dtype
        )
        self.recv_buff_top_bottom = np.zeros(
            (state.proc_domain.shape[0], self.components),
            dtype=dtype
        )

    def register_field(
        self,
        key
    ):
        """
        Registers field layout in the buffer
        Args:

        Returns:

        """
        self.layout.update({
            key: (self.offset, self.offset + self.field_dict[key])
        })


class MPIOperator:
    def __init__(
        self,
        solver_config,
        comm,
        state
    ):
        """
        MPI operator - operations for MPI communication
        Attributes:

        """
        self.comm = comm
        bool_field_dict = {
            "solid": 1,
            "solid_boundary": 1,
            "fluid_boundary": 1
        }
        bool_field_aliases = {
            "solid": "solid",
            "solid_boundary": "solid_boundary",
            "fluid_boundary": "fluid_boundary"
        }
        bool_field_owner = {
            "solid": "geometry.fields",
            "solid_boundary": "geometry.fields",
            "fluid_boundary": "geometry.fields"
        }
        self.bool_buffer = HaloBuffer(
            state,
            bool_field_dict,
            bool_field_aliases,
            bool_field_owner,
            np.bool_
        )

        int_field_dict = {
            "solid_id": 1
        }
        int_field_aliases = {
            "solid_id": "solid_id"
        }
        int_field_owner = {
            "solid_id": "geometry.fields"
        }
        self.int_buffer = HaloBuffer(
            state,
            int_field_dict,
            int_field_aliases,
            int_field_owner,
            int
        )

        float_field_dict = {}
        float_field_aliases = {}
        float_field_owner = {}
        dim = len(state.proc_domain.shape)
        for physics_type in solver_config.physics:
            physics_float_dict = FLOAT_DICT[physics_type]
            for field_alias in physics_float_dict:
                field_config = physics_float_dict[field_alias]
                components = field_config[0]
                field_names = field_config[1]
                if components == "dim":
                    float_field_dict.update({field_alias: dim})
                elif components == "lattice_directions":
                    float_field_dict.update({
                        field_alias: state.lattice.no_of_directions
                    })
                elif components == 1:
                    float_field_dict.update({field_alias: 1})
                for field_name in field_names:
                    float_field_aliases.update({
                        field_name: field_alias
                    })
                    float_field_owner.update({
                        field_name: physics_type + ".fields"
                    })

        for field_alias in state.obstacle.fields.fields_list:
            field = deep_getattr(state.obstacle.fields, field_alias)
            float_field_dict.update({field_alias: len(field.shape)})
            float_field_aliases.update({field_alias: field_alias})
            float_field_owner.update({field_alias: "obstacle.fields"})

        # Example of float_field_dict and float_field_aliases
        #
        # float_field_dict.update({
        #     "pop_fluid": state.lattice.no_of_directions,
        #     "velocity": 2,
        #     "pressure": 1,
        #     "density": 1
        # })
        # float_field_aliases.update({
        #     "pop_fluid": "pop_fluid",
        #     "pop_fluid_new": "pop_fluid",
        #     "velocity": "velocity",
        #     "pressure": "pressure",
        #     "density": "density"
        # })

        self.float_buffer = HaloBuffer(
            state,
            float_field_dict,
            float_field_aliases,
            float_field_owner,
            state.control.precision
        )

        self.find_neighbor_ranks(state)

    def find_neighbor_ranks(
        self,
        state
    ):
        """
        Finds and sets neighboring ranks
        Args:

        Returns:

        """
        i_proc = state.proc_domain.i_proc
        j_proc = state.proc_domain.j_proc
        no_of_procs_x = state.proc_domain.no_of_procs_x
        no_of_procs_y = state.proc_domain.no_of_procs_y
        if i_proc == 0 and not state.boundary.x_periodic:
            self.left_rank = None
        else:
            i_proc_nb = (i_proc - 1 + no_of_procs_x) % no_of_procs_x
            self.left_rank = i_proc_nb * no_of_procs_y + j_proc

        if i_proc == no_of_procs_x - 1 and not state.boundary.x_periodic:
            self.right_rank = None
        else:
            i_proc_nb = (i_proc + 1 + no_of_procs_x) % no_of_procs_x
            self.right_rank = i_proc_nb * no_of_procs_y + j_proc

        if j_proc == 0 and not state.boundary.y_periodic:
            self.bottom_rank = None
        else:
            j_proc_nb = (j_proc - 1 + no_of_procs_y) % no_of_procs_y
            self.bottom_rank = i_proc * no_of_procs_y + j_proc_nb

        if j_proc == no_of_procs_y - 1 and not state.boundary.y_periodic:
            self.top_rank = None
        else:
            j_proc_nb = (j_proc + 1 + no_of_procs_y) % no_of_procs_y
            self.top_rank = i_proc * no_of_procs_y + j_proc_nb

    def halo_exchange_cpu(
        self,
        state,
        backend,
        bool_buffers=None,
        int_buffers=None,
        float_buffers=None
    ):
        """
        Exchanges fields between mpi processors for CPU backend
        Args:

        Returns:

        """
        self.comm.Barrier()
        if bool_buffers is not None:
            buffer_object = self.bool_buffer
            args = (bool_buffers, buffer_object, state)
            if state.proc_domain.i_proc % 2 == 0:
                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)
            else:
                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)

                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

            self.comm.Barrier()
            if state.proc_domain.j_proc % 2 == 0:
                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)
            else:
                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)

                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

        if int_buffers is not None:
            buffer_object = self.int_buffer
            args = (int_buffers, buffer_object, state)
            if state.proc_domain.i_proc % 2 == 0:
                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)
            else:
                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)

                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

            self.comm.Barrier()
            if state.proc_domain.j_proc % 2 == 0:
                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)
            else:
                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)

                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

        if float_buffers is not None:
            # TODO: generalize this to other physics
            if ("pop_fluid" in float_buffers and
                    "pop_fluid_new" in float_buffers):
                self.comm.Barrier()
                raise RuntimeError(
                    f"{'Developer error!'}"
                    f"{' pop and pop_new cannot be halo-exchanged'}"
                    f"{' at the same step!'}"
                )
            buffer_object = self.float_buffer
            args = (float_buffers, buffer_object, state)
            if state.proc_domain.i_proc % 2 == 0:
                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)
            else:
                # ------- Send to right, receive from right ------- #
                self._exchange_right(*args)

                # ------- Send to left, receive from left ------- #
                self._exchange_left(*args)

            self.comm.Barrier()
            if state.proc_domain.j_proc % 2 == 0:
                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)
            else:
                # ------- Send to top, receive from top ------- #
                self._exchange_top(*args)

                # ------- Send to bottom, receive from bottom ------- #
                self._exchange_bottom(*args)

    def _exchange_left(
        self,
        buffer_names,
        buffer_object: HaloBuffer,
        state
    ):
        """
        Exchange left mpi processor boundary
        Args:

        Returns:

        """
        if self.left_rank is not None:
            source_x = 1
            dest_x = 0
            if self.left_rank == state.proc_domain.mpi_rank:
                dest_x = state.proc_domain.shape[0] - 1
            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                send_copy_y = MPI_kernels_cpu.send_copy_y_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_y = MPI_kernels_cpu.send_copy_y_vector
                send_copy_y(
                    buffer_object.send_buff_left_right,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    x=source_x
                )

            self.comm.Sendrecv(
                sendbuf=buffer_object.send_buff_left_right,
                dest=self.left_rank,
                sendtag=0,
                recvbuf=buffer_object.recv_buff_left_right,
                source=self.left_rank,
                recvtag=0
            )

            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                recv_copy_y = MPI_kernels_cpu.recv_copy_y_scalar
                if (layout_end - layout_start) > 1:
                    recv_copy_y = MPI_kernels_cpu.recv_copy_y_vector
                recv_copy_y(
                    buffer_object.recv_buff_left_right,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    x=dest_x
                )

    def _exchange_right(
        self,
        buffer_names,
        buffer_object,
        state
    ):
        """
        Exchange right mpi processor boundary
        Args:

        Returns:

        """
        if self.right_rank is not None:
            source_x = (state.proc_domain.shape[0] - 2)
            dest_x = (state.proc_domain.shape[0] - 1)
            if self.right_rank == state.proc_domain.mpi_rank:
                dest_x = 0
            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                send_copy_y = MPI_kernels_cpu.send_copy_y_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_y = MPI_kernels_cpu.send_copy_y_vector
                send_copy_y(
                    buffer_object.send_buff_left_right,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    x=source_x
                )

            self.comm.Sendrecv(
                sendbuf=buffer_object.send_buff_left_right,
                dest=self.right_rank,
                sendtag=0,
                recvbuf=buffer_object.recv_buff_left_right,
                source=self.right_rank,
                recvtag=0
            )

            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                recv_copy_y = MPI_kernels_cpu.recv_copy_y_scalar
                if (layout_end - layout_start) > 1:
                    recv_copy_y = MPI_kernels_cpu.recv_copy_y_vector
                recv_copy_y(
                    buffer_object.recv_buff_left_right,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    x=dest_x
                )

    def _exchange_top(
        self,
        buffer_names,
        buffer_object,
        state
    ):
        """
        Exchange top mpi processor boundary
        Args:

        Returns:

        """
        if self.top_rank is not None:
            source_y = (state.proc_domain.shape[1] - 2)
            dest_y = (state.proc_domain.shape[1] - 1)
            if self.top_rank == state.proc_domain.mpi_rank:
                dest_y = 0
            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                send_copy_x = MPI_kernels_cpu.send_copy_x_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_x = MPI_kernels_cpu.send_copy_x_vector
                send_copy_x(
                    buffer_object.send_buff_top_bottom,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    y=source_y
                )

            self.comm.Sendrecv(
                sendbuf=buffer_object.send_buff_top_bottom,
                dest=self.top_rank,
                sendtag=0,
                recvbuf=buffer_object.recv_buff_top_bottom,
                source=self.top_rank,
                recvtag=0
            )

            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                recv_copy_x = MPI_kernels_cpu.recv_copy_x_scalar
                if (layout_end - layout_start) > 1:
                    recv_copy_x = MPI_kernels_cpu.recv_copy_x_vector
                recv_copy_x(
                    buffer_object.recv_buff_top_bottom,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    y=dest_y
                )

    def _exchange_bottom(
        self,
        buffer_names,
        buffer_object,
        state
    ):
        """
        Exchange top mpi processor boundary
        Args:

        Returns:

        """
        if self.bottom_rank is not None:
            source_y = 1
            dest_y = 0
            if self.bottom_rank == state.proc_domain.mpi_rank:
                dest_y = state.proc_domain.shape[1] - 1
            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                send_copy_x = MPI_kernels_cpu.send_copy_x_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_x = MPI_kernels_cpu.send_copy_x_vector
                send_copy_x(
                    buffer_object.send_buff_top_bottom,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    y=source_y
                )

            self.comm.Sendrecv(
                sendbuf=buffer_object.send_buff_top_bottom,
                dest=self.bottom_rank,
                sendtag=0,
                recvbuf=buffer_object.recv_buff_top_bottom,
                source=self.bottom_rank,
                recvtag=0
            )

            for field_name in buffer_names:
                buffer_alias = buffer_object.aliases[field_name]
                layout_start, layout_end = \
                    buffer_object.layout[buffer_alias]
                owner_object = deep_getattr(
                    state, buffer_object.owner[buffer_alias]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                recv_copy_x = MPI_kernels_cpu.recv_copy_x_scalar
                if (layout_end - layout_start) > 1:
                    recv_copy_x = MPI_kernels_cpu.recv_copy_x_vector
                recv_copy_x(
                    buffer_object.recv_buff_top_bottom,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape,
                    y=dest_y
                )

    def halo_exchange_gpu(
        self,
        state,
        backend,
        bool_buffers=None,
        int_buffers=None,
        float_buffers=None
    ):
        """
        Supports only single GPU execution
        Thus, only performs periodic wrapping of ghost node data
        No MPI communication involved, only copying kernels
        Args:

        Returns:

        """
        if (float_buffers is not None and "pop_fluid" in float_buffers and
                "pop_fluid_new" in float_buffers):
            self.comm.Barrier()
            raise RuntimeError(
                f"{'Developer error!'}"
                f"{' pop and pop_new cannot be halo-exchanged'}"
                f"{' at the same step!'}"
            )
        if state.boundary.x_periodic:
            if bool_buffers is not None:
                buffer_object = self.bool_buffer
                args = (bool_buffers, buffer_object, state, backend)
                self._exchange_y_gpu(*args)
            if int_buffers is not None:
                buffer_object = self.int_buffer
                args = (int_buffers, buffer_object, state, backend)
                self._exchange_y_gpu(*args)
            if float_buffers is not None:
                buffer_object = self.float_buffer
                args = (float_buffers, buffer_object, state, backend)
                self._exchange_y_gpu(*args)

        if state.boundary.y_periodic:
            if bool_buffers is not None:
                buffer_object = self.bool_buffer
                args = (bool_buffers, buffer_object, state, backend)
                self._exchange_x_gpu(*args)
            if int_buffers is not None:
                buffer_object = self.int_buffer
                args = (int_buffers, buffer_object, state, backend)
                self._exchange_x_gpu(*args)
            if float_buffers is not None:
                buffer_object = self.float_buffer
                args = (float_buffers, buffer_object, state, backend)
                self._exchange_x_gpu(*args)

    def _exchange_y_gpu(
        self,
        buffer_names,
        buffer_object,
        state,
        backend
    ):
        """
        Periodic boundary copying in horizontal direction on GPU
        Then, the loop runs across y-direction to exchange vertical
        boundaries
        Args:

        Returns:

        """
        for field_name in buffer_names:
            buffer_alias = buffer_object.aliases[field_name]
            layout_start, layout_end = \
                buffer_object.layout[buffer_alias]
            owner_object = deep_getattr(
                state, buffer_object.owner[buffer_alias]
            )
            field_to_copy = deep_getattr(owner_object, field_name + "_device")
            exchange_y = MPI_kernels_gpu.exchange_y_scalar
            if (layout_end - layout_start) > 1:
                exchange_y = MPI_kernels_gpu.exchange_y_vector
            exchange_y[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](
                field_to_copy,
                state.proc_domain.shape_device
            )

    def _exchange_x_gpu(
        self,
        buffer_names,
        buffer_object,
        state,
        backend
    ):
        """
        Periodic boundary copying in vertical direction on GPU
        Then, the loop runs across y-direction to exchange horizontal
        boundaries
        Args:

        Returns:

        """
        for field_name in buffer_names:
            buffer_alias = buffer_object.aliases[field_name]
            layout_start, layout_end = \
                buffer_object.layout[buffer_alias]
            owner_object = deep_getattr(
                state, buffer_object.owner[buffer_alias]
            )
            field_to_copy = deep_getattr(owner_object, field_name + "_device")
            exchange_x = MPI_kernels_gpu.exchange_x_scalar
            if (layout_end - layout_start) > 1:
                exchange_x = MPI_kernels_gpu.exchange_x_vector
            exchange_x[
                backend.blocks,
                backend.threads_per_block,
                backend.numba_stream
            ](
                field_to_copy,
                state.proc_domain.shape_device
            )

    def reduce(
        self,
        local_array,
        operation="sum"
    ):
        """
        Performs specified reduction operation across all
        MPI ranks
        Args:

        Returns:

        """
        global_array = np.zeros_like(local_array)
        if operation == "sum":
            self.comm.Allreduce(local_array, global_array, op=MPI.SUM)
        return global_array

    def compile(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        JIT compile MPI operator kernels
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            for buffer, field_name, compilation_type in [
                (self.bool_buffer, "solid", "bool_scalar"),
                (self.int_buffer, "solid_id", "int_scalar"),
                (self.float_buffer, "solid_density", "float_scalar"),
                (self.float_buffer, "solid_velocity", "float_vector")
            ]:
                layout_start, layout_end = \
                    buffer.layout[field_name]
                owner_object = deep_getattr(
                    state, buffer.owner[field_name]
                )
                field_to_copy = deep_getattr(owner_object, field_name)
                args = (
                    buffer.send_buff_top_bottom,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape
                )
                compile_args = backend.make_compile_args(args)
                send_copy_x = MPI_kernels_cpu.send_copy_x_scalar
                recv_copy_x = MPI_kernels_cpu.recv_copy_x_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_x = MPI_kernels_cpu.send_copy_x_vector
                    recv_copy_x = MPI_kernels_cpu.recv_copy_x_vector
                send_copy_x(*compile_args, y=0)
                recv_copy_x(*compile_args, y=0)

                layout_start, layout_end = \
                    buffer.layout[field_name]
                field_to_copy = deep_getattr(owner_object, field_name)
                args = (
                    buffer.send_buff_left_right,
                    field_to_copy,
                    layout_start,
                    layout_end,
                    state.proc_domain.shape
                )
                compile_args = backend.make_compile_args(args)
                send_copy_y = MPI_kernels_cpu.send_copy_y_scalar
                recv_copy_y = MPI_kernels_cpu.recv_copy_y_scalar
                if (layout_end - layout_start) > 1:
                    send_copy_y = MPI_kernels_cpu.send_copy_y_vector
                    recv_copy_y = MPI_kernels_cpu.recv_copy_y_vector
                send_copy_y(*compile_args, x=0)
                recv_copy_y(*compile_args, x=0)

            self.kernel_signatures = {
                MPI_kernels_cpu.send_copy_x_scalar.__name__:
                    set(MPI_kernels_cpu.send_copy_x_scalar.signatures),
                MPI_kernels_cpu.send_copy_x_vector.__name__:
                    set(MPI_kernels_cpu.send_copy_x_vector.signatures),
                MPI_kernels_cpu.send_copy_y_scalar.__name__:
                    set(MPI_kernels_cpu.send_copy_y_scalar.signatures),
                MPI_kernels_cpu.send_copy_y_vector.__name__:
                    set(MPI_kernels_cpu.send_copy_y_vector.signatures),
                MPI_kernels_cpu.recv_copy_x_scalar.__name__:
                    set(MPI_kernels_cpu.recv_copy_x_scalar.signatures),
                MPI_kernels_cpu.recv_copy_x_vector.__name__:
                    set(MPI_kernels_cpu.recv_copy_x_vector.signatures),
                MPI_kernels_cpu.recv_copy_y_scalar.__name__:
                    set(MPI_kernels_cpu.recv_copy_y_scalar.signatures),
                MPI_kernels_cpu.recv_copy_y_vector.__name__:
                    set(MPI_kernels_cpu.recv_copy_y_vector.signatures)
            }

        elif backend.backend_type == "gpu":
            for buffer, field_name, compilation_type in [
                (self.bool_buffer, "solid", "bool_scalar"),
                (self.int_buffer, "solid_id", "int_scalar"),
                (self.float_buffer, "density", "float_scalar"),
                (self.float_buffer, "pop_fluid", "float_vector")
            ]:
                layout_start, layout_end = \
                    buffer.layout[field_name]
                owner_object = deep_getattr(
                    state, buffer.owner[field_name]
                )
                field_to_copy = deep_getattr(
                    owner_object, field_name + "_device"
                )
                args = (
                    field_to_copy,
                    state.proc_domain.shape_device
                )
                compile_args = backend.make_compile_args(args)
                exchange_x = MPI_kernels_gpu.exchange_x_scalar
                exchange_y = MPI_kernels_gpu.exchange_y_scalar
                if (layout_end - layout_start) > 1:
                    exchange_x = MPI_kernels_gpu.exchange_x_vector
                    exchange_y = MPI_kernels_gpu.exchange_y_vector
                exchange_x[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )
                exchange_y[
                    backend.blocks,
                    backend.threads_per_block,
                    backend.numba_stream
                ](
                    *compile_args
                )

            self.kernel_signatures = {
                MPI_kernels_gpu.exchange_x_scalar.__name__:
                    set(MPI_kernels_gpu.exchange_x_scalar.signatures),
                MPI_kernels_gpu.exchange_x_vector.__name__:
                    set(MPI_kernels_gpu.exchange_x_vector.signatures),
                MPI_kernels_gpu.exchange_y_scalar.__name__:
                    set(MPI_kernels_gpu.exchange_y_scalar.signatures),
                MPI_kernels_gpu.exchange_y_vector.__name__:
                    set(MPI_kernels_gpu.exchange_y_vector.signatures)
            }

        print_log("Compiled MPI operator",
                  state.proc_domain.mpi_rank, verbose)

    def set_backend(
        self,
        state,
        backend,
        verbose=True
    ):
        """
        Sets backend for MPI operator
        Args:

        Returns:

        """
        if backend.backend_type == "cpu":
            self.halo_exchange = self.halo_exchange_cpu
        elif backend.backend_type == "gpu":
            self.halo_exchange = self.halo_exchange_gpu

        print_log("Backend set for MPI operator",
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
        if backend.backend_type == "cpu":
            MPI_kernels_module = MPI_kernels_cpu
        elif backend.backend_type == "gpu":
            MPI_kernels_module = MPI_kernels_gpu
        for kernel_name in self.kernel_signatures:
            kernel = deep_getattr(MPI_kernels_module, kernel_name)
            if set(kernel.signatures) != self.kernel_signatures[kernel_name]:
                raise RuntimeError(
                    f"Developer error! {kernel_name} in"
                    " MPI operator compiled a new signature!"
                )
        print_log("Kernel signatures verified for MPI operator",
                  state.proc_domain.mpi_rank, verbose)


FLOAT_DICT = {
    # For each physics type
    # alias_name : (num_components, list of fields represented by alias)
    "fluid": {
        "pop_fluid": ("lattice_directions", ("pop_fluid", "pop_fluid_new")),
        "velocity": ("dim", ("velocity",)),
        "density": (1, ("density",)),
        "pressure": (1, ("pressure",))
    },
    "phase": {
        "pop_phase": ("lattice_directions", ("pop_phase", "pop_phase_new")),
        "phase_field": (1, ("phase_field",)),
        "grad_phase_field": ("dim", ("grad_phase_field",))
    }
}
