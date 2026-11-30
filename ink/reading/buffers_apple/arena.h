static i64 ink_file_threshold(void) {
    i64 pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && size > 0 ? pages * size / 1024 : 16 * 1024 * 1024;
}

static Arena ink_file_arena(const char *folder, size_t size) {
    char path[PATH_MAX];
    int length = snprintf(path, sizeof(path), "%s/arena.XXXXXX", folder);
    need(length > 0 && (size_t)length < sizeof(path), "ink scratch path is too long");
    int fd = mkstemp(path);
    need(fd >= 0, "cannot open ink scratch in %s: %s", folder, strerror(errno));
    int detached = !unlink(path);
    int sized = detached && !ftruncate(fd, (off_t)size);
    void *base = sized ? mmap(0, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    int failure = errno;
    close(fd);
    need(base != MAP_FAILED, "cannot map ink scratch in %s: %s", folder, strerror(failure));
    return (Arena){.base = base, .size = size};
}
