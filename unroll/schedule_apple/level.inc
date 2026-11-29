static char *job_name(const char *scroll, const char *stage, const char *suffix) {
    char *name = NULL;
    if (asprintf(&name, "%s-%s%s", scroll, stage, suffix) < 0)
        return NULL;
    return name;
}

static int board_job(Scroll *scroll, const char *stage, const char *suffix) {
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    double ram_gb = (double)sysconf(_SC_PHYS_PAGES) * sysconf(_SC_PAGESIZE) / (1 << 30);
    double fit_gb = ram_gb / 2 > 5 ? ram_gb / 2 : 5;
    char cores[32], fit_memory[32], draw_cpus[64], draw_extra[64], compose[64];
    snprintf(cores, sizeof(cores), "%ld", online > 3 ? online - 2 : 1);
    snprintf(fit_memory, sizeof(fit_memory), "%.1f", fit_gb);
    snprintf(draw_cpus, sizeof(draw_cpus), "HERCULEX_LEVEL_DRAW_CPUS=%s", cores);
    snprintf(
        draw_extra, sizeof(draw_extra), "HERCULEX_LEVEL_DRAW_EXTRA=%.0f", (fit_gb - 5) * (1 << 30));
    snprintf(compose, sizeof(compose), "HERCULEX_COMPOSE_PROCESSES=%s", cores);
    char *name = job_name(scroll->sample, stage, suffix);
    char *after = NULL;
    const char *after_stage = !strcmp(stage, "pieces") || !strcmp(stage, "fetch") ? "sheets"
        : !strcmp(stage, "sheet")                                                 ? "pieces"
                                                                                  : NULL;
    if (after_stage)
        after = job_name(scroll->sample, after_stage, suffix);
    char model[512];
    snprintf(model, sizeof(model), "HERCULEX_INK_MODEL=%s", suffix[0] ? suffix + 1 : "reader-v3");
    char *arguments[48] = {0};
    size_t n = 0;
    arguments[n++] = "./run.sh";
    arguments[n++] = "board";
    arguments[n++] = "add";
    arguments[n++] = name;
    if (!strcmp(stage, "sheets")) {
        arguments[n++] = "--gpu";
        arguments[n++] = "--link";
        arguments[n++] = "--share";
        arguments[n++] = "--memory";
        arguments[n++] = "5";
        arguments[n++] = "--setting";
        arguments[n++] = "HERCULEX_LIST_CT_BRICKS=1";
    } else if (!strcmp(stage, "pieces")) {
        arguments[n++] = "--memory";
        arguments[n++] = fit_memory;
        arguments[n++] = "--cores";
        arguments[n++] = cores;
        arguments[n++] = "--restartable";
        arguments[n++] = "--setting";
        arguments[n++] = draw_cpus;
        arguments[n++] = "--setting";
        arguments[n++] = draw_extra;
    } else if (!strcmp(stage, "fetch")) {
        arguments[n++] = "--link";
        arguments[n++] = "--share";
        arguments[n++] = "--memory";
        arguments[n++] = "2";
        arguments[n++] = "--cores";
        arguments[n++] = "2";
        arguments[n++] = "--restartable";
        arguments[n++] = "--setting";
        arguments[n++] = "HERCULEX_PREFETCH_WHILE_FITTING=1";
    } else {
        arguments[n++] = "--gpu";
        arguments[n++] = "--engine";
        arguments[n++] = "--link";
        arguments[n++] = "--memory";
        arguments[n++] = "3.6";
        arguments[n++] = "--cores";
        arguments[n++] = cores;
        arguments[n++] = "--setting";
        arguments[n++] = "HERCULEX_KEEP_STACKS=0";
        arguments[n++] = "--setting";
        arguments[n++] = compose;
        if (suffix[0]) {
            arguments[n++] = "--setting";
            arguments[n++] = model;
        }
    }
    if (after) {
        arguments[n++] = "--after";
        arguments[n++] = after;
    }
    arguments[n++] = "--";
    arguments[n++] = "./run.sh";
    arguments[n++] = "unroll.level_pipeline";
    arguments[n++] = "run";
    arguments[n++] = (char *)stage;
    arguments[n++] = scroll->sample;
    arguments[n++] = "--scan";
    arguments[n++] = scroll->scan;
    arguments[n] = NULL;
    int code = name ? run(arguments) : 1;
    free(after);
    free(name);
    return code;
}

static int apple(Scroll *scrolls, int count) {
    for (int i = 0; i < count; i++) {
        char *ready[] = {"./run.sh", "unroll.winding.run_levels", "ready", scrolls[i].sample,
            scrolls[i].scan, NULL};
        if (run(ready))
            return 1;
    }
    const char *model = getenv("HERCULEX_INK_MODEL");
    if (!model || !*model)
        model = "reader-v3";
    char *suffix = NULL;
    if (asprintf(&suffix, "%s%s", !strcmp(model, "reader-v3") ? "" : "-",
            !strcmp(model, "reader-v3") ? "" : model) < 0)
        return 1;
    const char *stages[] = {"sheets", "pieces", "fetch", "sheet"};
    int code = 0;
    for (int i = 0; i < count && !code; i++) {
        for (size_t k = 0; k < sizeof(stages) / sizeof(*stages) && !code; k++)
            code = board_job(&scrolls[i], stages[k], suffix);
    }
    free(suffix);
    if (!code)
        puts("Follow them with ./run.sh board status; each page reaches the start page when its "
             "sheet job ends.");
    return code;
}
