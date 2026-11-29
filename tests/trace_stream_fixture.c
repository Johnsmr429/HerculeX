#include "../unroll/trace_backend.h"

int hx_trace_run(int argc, char **argv, const HxSurfaceSource *source) {
    if (argc != 1 || !argv[0] || !source || !source->read)
        return 1;
    int64_t first[12] = {16, 22, 32, 36, 40, 49, 16, 20, 32, 36, 40, 49};
    int64_t last[12] = {18, 24, 32, 36, 40, 49, 20, 24, 32, 36, 40, 49};
    HxSurfaceView view = {0};
    if (source->read(source->context, first, &view) || !view.host || !view.data || view.row != 9 ||
        view.plane != 36 || view.data[2 * view.plane + view.row + 7] != 88)
        return 1;
    return source->read(source->context, last, &view) != 1;
}
