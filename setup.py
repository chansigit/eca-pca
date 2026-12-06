# The binding (eca_pca/_core.c, CPython's limited API: one cp311-abi3 wheel for 3.11+) linked with the engine,
# src/engine.cpp, built for x86-64-v3 (AVX2 + FMA: every CPU of Sherlock has them), and src/dispatch.cpp, built for
# baseline x86-64 so the import can refuse an older CPU before any engine code runs. No OpenMP: src/pool.hpp.
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

FLAGS = ["-O3", "-g0", "-std=gnu++17", "-pthread", "-fvisibility=hidden", "-fno-math-errno"]


class BuildExt(build_ext):
    def build_extension(self, ext):
        cc = self.compiler
        ext.extra_objects = cc.compile(["src/engine.cpp"], output_dir=self.build_temp, include_dirs=["src"],
                                       extra_postargs=FLAGS + ["-march=x86-64-v3", "-mtune=generic"])
        ext.extra_objects += cc.compile(["src/dispatch.cpp"], output_dir=self.build_temp, include_dirs=["src"],
                                        extra_postargs=FLAGS + ["-march=x86-64"])
        super().build_extension(ext)


# language="c++": _core.c is C, and without it libstdc++ is not linked in
setup(ext_modules=[Extension("eca_pca._core", ["eca_pca/_core.c"], py_limited_api=True, language="c++",
                             define_macros=[("Py_LIMITED_API", "0x030B0000")], extra_compile_args=["-march=x86-64", "-g0"],
                             extra_link_args=["-pthread", "-ldl"])],
      cmdclass={"build_ext": BuildExt}, options={"bdist_wheel": {"py_limited_api": "cp311"}})
