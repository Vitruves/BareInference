// The command line: one table of options makes the parser, "bare help" and the shell completions.
#ifndef CLI_H
#define CLI_H
#include <stdio.h>
#include "model.h"

#define BARE_RELEASE "A1"

enum {
    INFERE = 1, CONVERSATIONAL = 2, SERVER = 4, CONVERT = 8, QUANTIZ = 16, AUDIT = 32, COMPLETIONS = 64, HELP = 128,
    DECIDE = 256,
    RUN = INFERE | CONVERSATIONAL | SERVER,
    LOADS = RUN | DECIDE,
    EVERY = 511
};
enum { SIDE_MIXED, SIDE_CPU, SIDE_GPU };
enum { MAX_STOPS = 16, MAX_CHOICES = 255, MAX_ARGS = 2 };

typedef struct {
    int id;
    const char *name, *also;        // also: another spelling, not shown
    const char *args, *help, *more; // more: a few lines for "bare help <command>"
    int least, most;                // arguments without --
    const char *files, *words;      // what the first argument can be: extensions, or words
    int (*run)(int n, char **arg);
} command;

typedef struct {
    int of;                         // the commands that have it
    const char *name;               // without --; NULL = a title in the help
    char letter;                    // of the short form, or 0
    const char *arg;                // its value, NULL = none
    char kind;                      // b: *to = low; i, u: whole numbers; f: float; s: text; S: texts
    void *to;
    double low, high;
    const char *help;               // NULL = not shown
    const char *choices;            // space-separated values, or "file:ext1 ext2", or NULL
} option;

extern const command commands[];    // ends with id 0
extern const option options[];      // ends with of 0

extern struct options {
    int64_t tokens, context, threads, draft, spec_topm, top_k, repeat_last, port;
    float temp, top_p, min_p, presence, repeat, freq;       // out of range = the model's own
    float memory;                   // GB, 0 = what is free now
    uint64_t seed; int has_seed;
    const char *system, *draft_model, *bp4_mode, *host, *output, *stops[MAX_STOPS]; int n_stops;
    const char *ask, *choices[MAX_CHOICES]; int n_choices, scale;
    int side, fast, spec, warmup, jinja, raw, think, show_prompt, bench, stats;
    int format;                     // PACK_*
    int app, run, help, version, verbose;
} opt;

int cmd_infere(int n, char **arg);
int cmd_conversational(int n, char **arg);
int cmd_server(int n, char **arg);
int cmd_decide(int n, char **arg);
int cmd_convert(int n, char **arg);
int cmd_quantiz(int n, char **arg);
int cmd_audit(int n, char **arg);
int cmd_completions(int n, char **arg);
int cmd_help(int n, char **arg);

const command *cli_command(const char *name);
const char *cli_suggest_command(const char *s);
int cli_parse(const command *c, int argc, char **argv, char **arg);         // -> how many arguments without --
_Noreturn void cli_wrong(const command *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void cli_usage(const command *c, FILE *to);                                 // c = NULL: all commands
void cli_version(FILE *to);                                                 // -V / --version (extended with -v/-vv)
void cli_formats(FILE *to);                                                 // detailed .bare format & compression guide
double cli_now(void);
const char *cli_type(int64_t type);                                         // Q4_0, B4, ...
int64_t cli_cores(int level);                                               // 0 performance, 1 efficiency
void cli_load_start(int cpu_mode, int spec_mode);                           // animated loading dots on stderr TTY
void cli_pack_start(void);                                                  // animated convert/quantiz dots on stderr TTY
void cli_prefill_start(int64_t n_tokens, int is_gpu);                       // animated prompt-prefill dots on stderr TTY
void cli_prefill_done(int64_t done_tokens);                                 // update completed prefill tokens
void cli_load_stage(double stage);                                          // 0.0 .. 1.0 loading milestone
void cli_load_stop(void);                                                   // stop indicator and clear line
void cli_progress_pause(void);                                              // lock & clear active dots line before printing a warning
void cli_progress_resume(void);                                             // unlock after printing a warning
#endif
