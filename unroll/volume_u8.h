#pragma once

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint8_t *data;
    int64_t shape[3];
    size_t bytes, offset;
} VolumeU8;

static int volume_u8_open(const char *path, VolumeU8 *v, int writable) {
    int fd = open(path, writable ? O_RDWR : O_RDONLY);
    if (fd < 0)
        return 0;
    unsigned char header[4096];
    struct stat st;
    ssize_t n = pread(fd, header, sizeof(header) - 1, 0);
    int ok = n >= 12 && !fstat(fd, &st) && !memcmp(header, "\x93NUMPY", 6) && header[6] >= 1 &&
        header[6] <= 3;
    if (ok) {
        size_t start = header[6] == 1 ? 10 : 12;
        size_t length = header[8] + ((size_t)header[9] << 8);
        if (start == 12)
            length += ((size_t)header[10] << 16) + ((size_t)header[11] << 24);
        v->offset = start + length;
        ok = v->offset <= (size_t)n;
        if (ok) {
            header[v->offset] = 0;
            const char *dict = (const char *)header + start, *shape = strstr(dict, "'shape': (");
            long long z, y, x;
            char end;
            ok = strstr(dict, "'descr': '|u1'") && strstr(dict, "'fortran_order': False") &&
                shape && sscanf(shape, "'shape': (%lld, %lld, %lld %c", &z, &y, &x, &end) == 4 &&
                end == ')' && z > 0 && y > 0 && x > 0 && st.st_size > (off_t)v->offset &&
                (st.st_size - (off_t)v->offset) / z / y >= x;
            if (ok) {
                v->shape[0] = z;
                v->shape[1] = y;
                v->shape[2] = x;
                v->bytes = v->offset + (size_t)z * y * x;
                void *map = mmap(NULL, v->bytes, writable ? PROT_READ | PROT_WRITE : PROT_READ,
                    MAP_SHARED, fd, 0);
                ok = map != MAP_FAILED;
                if (ok)
                    v->data = (uint8_t *)map + v->offset;
            }
        }
    }
    close(fd);
    return ok;
}

static int volume_u8_create(const char *path, const int64_t shape[3]) {
    unsigned char header[256] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1};
    int n = snprintf((char *)header + 10, sizeof(header) - 10,
        "{'descr': '|u1', 'fortran_order': False, 'shape': (%lld, %lld, %lld), }",
        (long long)shape[0], (long long)shape[1], (long long)shape[2]);
    size_t size = (10 + n + 1 + 63) / 64 * 64;
    header[8] = (unsigned char)(size - 10);
    memset(header + 10 + n, ' ', size - 10 - n);
    header[size - 1] = '\n';
    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0666);
    if (fd < 0)
        return 0;
    int ok = write(fd, header, size) == (ssize_t)size &&
        !ftruncate(fd, size + shape[0] * shape[1] * shape[2]);
    return !close(fd) && ok;
}
