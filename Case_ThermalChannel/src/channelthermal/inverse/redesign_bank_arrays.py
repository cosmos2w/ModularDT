"""Read selected rows from the immutable compressed FIT response arrays."""

from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npy_format


def take_npz_rows(path, names, indices):
    """Materialize only the requested records from C-order numeric archives."""
    unique, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
    splits = np.flatnonzero(np.diff(unique) != 1) + 1
    runs = np.split(unique, splits)
    results = {}
    with ZipFile(path) as archive:
        for name in names:
            with archive.open(f"{name}.npy") as stream:
                version = npy_format.read_magic(stream)
                readers = {(1, 0): npy_format.read_array_header_1_0, (2, 0): npy_format.read_array_header_2_0}
                if version not in readers:
                    raise ValueError(f"Unsupported inherited array format {version} in {name}")
                shape, fortran, dtype = readers[version](stream)
                if not shape or fortran or dtype.hasobject:
                    raise ValueError(f"Expected a numeric row-major array in {name}")
                start = stream.tell()
                if len(unique) and (unique[0] < 0 or unique[-1] >= shape[0]):
                    raise ValueError(f"Inherited FIT rows are out of range in {name}")
                row_bytes = np.prod(shape[1:], dtype=np.int64).item() * dtype.itemsize
                table = np.empty((len(unique), *shape[1:]), dtype=dtype)
                offset = 0
                for run in runs:
                    if not len(run):
                        continue
                    stream.seek(start + int(run[0]) * row_bytes)
                    value = np.frombuffer(stream.read(len(run) * row_bytes), dtype=dtype)
                    table[offset:offset + len(run)] = value.reshape(len(run), *shape[1:])
                    offset += len(run)
                results[name] = table[inverse]
    return results
