"""Record which model/data files a process really opens (Python-level audit hook + /proc maps)."""
import os, sys

EXT = (".pt", ".pth", ".pt2", ".npz", ".npy", ".pkl", ".safetensors", ".onnx", ".trcd", ".ply", ".bin", ".ckpt",
       ".obj", ".tar", ".model", ".task", ".tflite")


class FileAudit:
    def __init__(self):
        self.files = {}

    def install(self):
        def hook(event, args):
            if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
                self._add(os.fsdecode(args[0]), args[1] if len(args) > 1 else None)
        sys.addaudithook(hook)
        return self

    def _add(self, p, mode="r"):
        if p.lower().endswith(EXT) and not (isinstance(mode, str) and any(c in mode for c in "wax")):
            self.files.setdefault(os.path.abspath(p), None)

    def add(self, p):
        """Register a file opened by native code, which the Python hook cannot see."""
        self.files.setdefault(os.path.abspath(p), None)

    def report(self):
        try:
            with open("/proc/self/maps") as f:
                for line in f:
                    parts = line.split(None, 5)
                    if len(parts) == 6:
                        self._add(parts[5].strip())
        except OSError:
            pass
        out = []
        for p in sorted(self.files):
            rp = os.path.realpath(p)
            if os.path.isfile(rp):
                out.append({"path": p, "bytes": os.path.getsize(rp)})
        return out
