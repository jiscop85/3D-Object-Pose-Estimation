"""Python side of the C++ core. The library is built with CMake on first use."""
import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

CPP = Path(__file__).resolve().parents[1] / "cpp"
_f64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
_f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")


@lru_cache(maxsize=1)
def library():
    path, sources = CPP / "build" / "libposebench_core.so", [CPP / "core.cpp", CPP / "CMakeLists.txt"]
    if not path.exists() or path.stat().st_mtime < max(s.stat().st_mtime for s in sources):
        for command in (["cmake", "-S", str(CPP), "-B", str(CPP / "build")], ["cmake", "--build", str(CPP / "build")]):
            subprocess.run(command, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(path))
    i = ctypes.c_int32
    lib.pb_rasterize.argtypes = [_f64, _i32, i, _f64, i, i, i, _f32, _i32, _i32]
    lib.pb_nearest.argtypes = [_f64, i, _f64, i, _f64, _i32]
    lib.pb_rasterize.restype = lib.pb_nearest.restype = None
    return lib


class ZBuffer:
    """Depth, object id (0 = empty) and face id of everything drawn so far."""

    def __init__(self, camera):
        self.camera = camera
        shape = (camera.height, camera.width)
        self.depth = np.full(shape, np.inf, np.float32)
        self.object_id = np.zeros(shape, np.int32)
        self.face_id = np.full(shape, -1, np.int32)

    def draw(self, vertices, faces, rotation, translation, object_id=1):
        v = np.ascontiguousarray(vertices @ np.asarray(rotation).T + translation, np.float64)
        c = self.camera
        library().pb_rasterize(v, np.ascontiguousarray(faces, np.int32), len(faces),
                               np.array([c.fx, c.fy, c.cx, c.cy], np.float64), c.width, c.height, object_id,
                               self.depth, self.object_id, self.face_id)
        return self


def render_depth(mesh, rotation, translation, camera):
    """Depth of one object alone, 0 where it is not seen."""
    d = ZBuffer(camera).draw(mesh.vertices, mesh.faces, rotation, translation).depth
    return np.where(np.isfinite(d), d, 0)


def nearest(query, reference):
    q, r = (np.ascontiguousarray(z, np.float64) for z in (query, reference))
    d, i = np.empty(len(q)), np.empty(len(q), np.int32)
    library().pb_nearest(q, len(q), r, len(r), d, i)
    return d, i
