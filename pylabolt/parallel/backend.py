import numpy as np
import numba
from numba import cuda
try:
    import cupy as cp
    _ = cp.cuda.runtime.getDeviceCount()
    HAS_GPU = True
except (ImportError, Exception):
    HAS_GPU = False
    cp = None

from pylabolt.utils.helpers import print_log


REDUCE_BLOCK_SIZE = 256


class Backend:
    def __init__(
        self,
        comm,
        state,
        backend,
        n_threads,
        verbose=True
    ):
        """
        Container for hardware backend information
        Attributes:

        """
        self.backend_type = backend
        self.no_of_threads = n_threads
        self.state = state
        print_log(f"{'Backend':<25}: {self.backend_type}",
                  state.proc_domain.mpi_rank, verbose=verbose)
        try:
            if self.backend_type == "cpu":
                numba.set_num_threads(self.no_of_threads)
                print_log(f"{'Threads-per-rank':<25}: {self.no_of_threads}",
                          state.proc_domain.mpi_rank, verbose=verbose)
            if self.backend_type == "gpu":
                if not HAS_GPU:
                    raise ValueError(
                        "GPU backend chosen, but NVIDIA GPU/drivers/CUDA" +
                        " not detected!"
                    )
                if state.proc_domain.mpi_size > 1:
                    raise ValueError(
                        "Multi-GPU execution is not supported yet! \n" +
                        "nx: 1 and ny: 1 is required for GPU backend"
                    )
                print_log("GPU info:", state.proc_domain.mpi_rank, verbose=verbose)
                cuda.detect()
                if n_threads != 1:
                    self.threads_per_block = n_threads
                    self.reduce_threads_per_block = REDUCE_BLOCK_SIZE
                else:
                    self.threads_per_block = 256
                    self.boundary_threads_per_block = 64
                    self.reduce_threads_per_block = REDUCE_BLOCK_SIZE
                self.blocks = int(
                    np.ceil(state.proc_domain.size / self.threads_per_block)
                )
                boundary_size = 2 * (
                    state.proc_domain.shape[0] + state.proc_domain.shape[1]
                )
                self.boundary_blocks = int(
                    np.ceil(boundary_size / self.boundary_threads_per_block)
                )
                self.reduce_blocks = int(
                    np.ceil(state.proc_domain.size / self.reduce_threads_per_block)
                )
                print_log(f"{'Threads-per-block':<25}: "
                          f"{self.threads_per_block}",
                          state.proc_domain.mpi_rank, verbose=verbose)
                print_log(f"{'No-of-blocks':<25}: {self.blocks}",
                          state.proc_domain.mpi_rank, verbose=verbose)
                self.cupy_stream = cp.cuda.Stream(non_blocking=True)
                self.numba_stream = cuda.external_stream(self.cupy_stream.ptr)
        except Exception as e:
            print_log("-" * 80, state.proc_domain.mpi_rank, verbose=True)
            print_log("FATAL ERROR!", state.proc_domain.mpi_rank, verbose=True)
            print_log(str(e), state.proc_domain.mpi_rank, verbose=True)
            comm.Barrier()
            comm.Abort()

    def make_compile_args(
        self,
        args
    ):
        """
        Make disposable compilation args for kernels
        Args:

        Returns:

        """
        compile_args = []
        if self.backend_type == "cpu":
            for arg in args:
                if isinstance(arg, np.ndarray):
                    compile_args.append(np.copy(arg))
                else:
                    compile_args.append(arg)
        if self.backend_type == "gpu":
            for arg in args:
                if isinstance(arg, cuda.cudadrv.devicearray.DeviceNDArray):
                    temp = cuda.device_array_like(arg)
                    temp.copy_to_device(arg)
                    compile_args.append(temp)
                elif isinstance(arg, np.ndarray):
                    raise RuntimeError(
                        "Developer Error! Unallocated device array" +
                        " encountered during compilation"
                    )
                else:
                    compile_args.append(arg)
        compile_args = tuple(compile_args)
        return compile_args

    def allocate_to_device(
        self,
        arg,
        soa=None
    ):
        """
        Allocate device memory for given host argument
        Args:

        Returns:

        """
        if not isinstance(arg, np.ndarray):
            return arg
        if soa is None:
            soa = arg.ndim > 1 and arg.shape[0] == self.state.proc_domain.size
        if soa:
            arg = np.asfortranarray(arg)
        return cuda.to_device(arg)

    def synchronize(
        self
    ):
        """
        Performs host-side synchronization for GPU backend
        Args:

        Returns:

        """
        if self.backend_type == "gpu":
            self.cupy_stream.synchronize()
