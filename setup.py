# The binding (eca_pca/_core.c, CPython's limited API: one cp311-abi3 wheel for 3.11+) linked with the engine,
# src/engine.cpp, and src/dispatch.cpp, built for baseline x86-64 so the import can refuse an older CPU before any engine
# code runs. Two modules: _core, the engine for x86-64-v3 (AVX2 + FMA: every CPU of Sherlock has them), and _core_v4,
# the engine for x86-64-v4, which only imports on AVX512-FP16 CPUs (Sapphire Rapids and later). No OpenMP:
# src/pool.hpp.
import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

FLAGS = ["-O3", "-g0", "-std=gnu++17", "-pthread", "-fvisibility=hidden", "-fno-math-errno"]
ISA = {"eca_pca._core": ["-march=x86-64-v3", "-mtune=generic"],
       "eca_pca._core_v4": ["-march=x86-64-v4", "-mtune=sapphirerapids"]}


class BuildExt(build_ext):
    def build_extension(self, ext):
        cc, tmp = self.compiler, os.path.join(self.build_temp, ext.name)  # each module its own engine objects
        v4 = [("EP_V4", None)] if ext.name.endswith("_v4") else []
        ext.extra_objects = cc.compile(["src/engine.cpp"], output_dir=tmp, include_dirs=["src"],
                                       extra_postargs=FLAGS + ISA[ext.name])
        ext.extra_objects += cc.compile(["src/dispatch.cpp"], output_dir=tmp, include_dirs=["src"], macros=v4,
                                        extra_postargs=FLAGS + ["-march=x86-64"])
        super().build_extension(ext)
        # the same engine without the binding, for C callers (eca_pca/eca_pca_capi.h): libeca_pca.so, libeca_pca_v4.so
        lib = os.path.join(os.path.dirname(self.get_ext_fullpath(ext.name)), f"libeca_pca{'_v4' if v4 else ''}.so")
        cc.link_shared_object(ext.extra_objects, lib, libraries=["dl"], extra_postargs=["-pthread", "-Wl,-Bsymbolic"],
                              target_lang="c++")


# language="c++": _core.c is C, and without it libstdc++ is not linked in. -Bsymbolic: each module calls its own
# ep_init/ep_run (and its own template copies) even when Python loads modules RTLD_GLOBAL and a failed _core_v4 import
# has left its symbols in the global scope.
def core(name):
    return Extension(f"eca_pca.{name}", ["eca_pca/_core.c"], py_limited_api=True, language="c++",
                     define_macros=[("Py_LIMITED_API", "0x030B0000"), ("EP_MOD", name)],
                     extra_compile_args=["-march=x86-64", "-g0"],
                     extra_link_args=["-pthread", "-ldl", "-Wl,-Bsymbolic"])


setup(ext_modules=[core("_core"), core("_core_v4")],
      cmdclass={"build_ext": BuildExt}, options={"bdist_wheel": {"py_limited_api": "cp311"}})
