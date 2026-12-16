// find_cublaslt LIB...: the path of the first LIB that loads and is libcublasLt 12.9 or later (Hopper's
// VEC128 / BLK128x128 scales), as gpu/cublaslt.py's load_library takes it; exit 1 if none is. host/cublaslt.sh
// builds and runs it, so that the host programs link the library the Python engine would load.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stddef.h>
#include <stdio.h>

int main(int argc, char **argv) {
  for (int i = 1; i < argc; i++) {
    void *lib = dlopen(argv[i], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      continue;
    }
    size_t (*version)(void) = (size_t (*)(void))dlsym(lib, "cublasLtGetVersion");
    struct link_map *map = NULL;
    if (!version || dlinfo(lib, RTLD_DI_LINKMAP, &map) != 0 || !map) {
      fprintf(stderr, "%s: not a libcublasLt\n", argv[i]);
      continue;
    }
    size_t v = version();
    if (v < 120900) {
      fprintf(stderr, "%s: version %zu < 120900 (no Hopper block scales)\n", argv[i], v);
      continue;
    }
    printf("%s\n", map->l_name);
    return 0;
  }
  return 1;
}
