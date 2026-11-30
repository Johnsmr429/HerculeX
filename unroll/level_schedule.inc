#include <limits.h>

const char hx_usage_unwrap[] =
    "Run Trace 1.6 level segmentation through published pages on the native lane.";

typedef struct {
    char *sample;
    char *scan;
} Scroll;

char *hx_chosen_scan(const char *sample) {
    int output[2];
    if (pipe(output))
        return NULL;
    pid_t pid = fork();
    if (pid == 0) {
        close(output[0]);
        dup2(output[1], STDOUT_FILENO);
        close(output[1]);
        execl("./run.sh", "./run.sh", "scans.catalog.scan_choice", "chosen", sample, NULL);
        _exit(127);
    }
    close(output[1]);
    FILE *stream = fdopen(output[0], "r");
    char line[1024] = {0};
    int read = stream && fgets(line, sizeof(line), stream) != NULL;
    if (stream)
        fclose(stream);
    int code = pid < 0 ? 1 : wait_for(pid);
    if (code || !read)
        return NULL;
    char held[512], scan[512];
    if (sscanf(line, "%511s %511s", held, scan) != 2 || strcmp(held, sample) != 0)
        return NULL;
    return strdup(scan);
}

static int hand_curl(Roots *roots, const char *sample, const char *scan) {
    char *path = NULL;
    if (asprintf(&path, "%s/%s/%s/curl.json", roots->route, sample, scan) < 0)
        return 0;
    json_object *document = json_object_from_file(path), *curl, *rule;
    free(path);
    int ok = document && json_object_object_get_ex(document, "curl", &curl) &&
        abs(json_object_get_int(curl)) == 1 && json_object_object_get_ex(document, "rule", &rule) &&
        !strcmp(json_object_get_string(rule), "set by hand");
    if (document)
        json_object_put(document);
    return ok;
}

static int axis_on_hand(const char *sample, const char *scan) {
    char *arguments[] = {
        "./run.sh", "unroll.winding.umbilicus", "check", (char *)sample, (char *)scan, NULL};
    return run(arguments) == 0;
}

static int parse_scroll(Scroll *scroll, const char *word) {
    const char *split = strchr(word, ':');
    scroll->sample = split ? strndup(word, (size_t)(split - word)) : strdup(word);
    scroll->scan = split && split[1] ? strdup(split + 1) : NULL;
    return scroll->sample != NULL;
}

static void free_scrolls(Scroll *scrolls, int count) {
    for (int i = 0; i < count; i++) {
        free(scrolls[i].sample);
        free(scrolls[i].scan);
    }
    free(scrolls);
}

static int unwrap_ready(Roots *roots, Scroll *scroll) {
    if (!scroll->scan)
        scroll->scan = hx_chosen_scan(scroll->sample);
    int ok = 1;
    if (!scroll->scan || !hand_curl(roots, scroll->sample, scroll->scan)) {
        fprintf(stderr, "  ./run.sh unroll.winding.run_levels curl %s %s 1   (or -1)\n",
            scroll->sample, scroll->scan ? scroll->scan : "SCAN");
        ok = 0;
    }
    if (scroll->scan && !axis_on_hand(scroll->sample, scroll->scan)) {
        fprintf(stderr,
            "  no umbilicus on hand: add the scan's line to records/umbilici, then ./run.sh "
            "unroll.winding.umbilicus %s %s\n",
            scroll->sample, scroll->scan);
        ok = 0;
    }
    return ok;
}

#include "schedule_apple/level.inc"
#include "schedule_cuda/level.inc"

static void unwrap_usage(FILE *out) {
    fputs("Usage: ./run.sh unwrap --mode level SCROLL[:SCAN] ... [--reads-per-gpu N]\n", out);
}

int hx_unwrap_main(int argc, char **argv) {
    if (argc < 2 || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        unwrap_usage(argc < 2 ? stderr : stdout);
        return argc < 2;
    }
    int reads = 1, count = 0;
    Scroll *scrolls = calloc((size_t)argc, sizeof(*scrolls));
    for (int i = 1; scrolls && i < argc; i++) {
        if (!strcmp(argv[i], "--reads-per-gpu") && i + 1 < argc) {
            char *end;
            long value = strtol(argv[++i], &end, 10);
            reads = *end || value < 1 || value > 1000 ? 0 : (int)value;
        } else if (!parse_scroll(&scrolls[count++], argv[i])) {
            free_scrolls(scrolls, count);
            return 1;
        }
    }
    if (!scrolls || !count || reads < 1) {
        free_scrolls(scrolls, count);
        unwrap_usage(stderr);
        return 2;
    }
    Roots roots;
    if (!route_open(&roots)) {
        free_scrolls(scrolls, count);
        return 1;
    }
    struct utsname system;
    int is_apple = uname(&system) == 0 && !strcmp(system.sysname, "Darwin");
    int all_ready = 1;
    for (int i = 0; i < count; i++) {
        if (!unwrap_ready(&roots, &scrolls[i])) {
            all_ready = 0;
            if (!is_apple) {
                free(scrolls[i].scan);
                scrolls[i].scan = NULL;
            }
        }
    }
    if (is_apple && !all_ready) {
        fputs("Not ready to unwrap:\n", stderr);
        release_roots(&roots);
        free_scrolls(scrolls, count);
        return 2;
    }
    const char *lane = is_apple ? "apple" : "cuda";
    const char *asked = getenv("HERCULEX_LANE");
    if (asked && *asked && strcmp(asked, lane) != 0) {
        fprintf(stderr, "HERCULEX_LANE=%s, but this machine runs the %s lane\n", asked, lane);
        release_roots(&roots);
        free_scrolls(scrolls, count);
        return 1;
    }
    printf("%s lane: ", lane);
    for (int i = 0; i < count; i++)
        printf("%s%s", i ? ", " : "", scrolls[i].sample);
    putchar('\n');
    fflush(stdout);
    int code = is_apple ? apple(scrolls, count) : cuda(&roots, scrolls, count, reads);
    release_roots(&roots);
    free_scrolls(scrolls, count);
    return code;
}
