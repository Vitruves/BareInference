// BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
// This file is public so that it can be read. It is not open source: without a prior written permission, the
// BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
// any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
// bare completions: scripts for fish, zsh and bash, made from the tables of options.c.
#include "cli.h"
#include <string.h>

// Inside single quotes. special: characters that also need a backslash.
static void quoted(const char *s, const char *special, int fish) {
    for (; *s; s++) {
        if (*s == '\'') fputs(fish ? "\\'" : "'\\''", stdout);
        else { if (strchr(special, *s) || (fish && *s == '\\')) putchar('\\'); putchar(*s); }
    }
}

static void names(const command *c, const char *between) { printf("%s%s%s", c->name, c->also ? between : "", c->also ? c->also : ""); }

// Emits space-separated option flags that take a value (e.g. "--tokens -n --temp ..."), deduplicated.
static void emit_val_opts(void) {
    for (const option *o = options; o->of; o++) {
        if (!o->name || !o->arg) continue;
        int dup_name = 0, dup_letter = 0;
        for (const option *p = options; p < o; p++) {
            if (!p->name || !p->arg) continue;
            if (!strcmp(p->name, o->name)) dup_name = 1;
            if (o->letter && p->letter == o->letter) dup_letter = 1;
        }
        if (!dup_name) printf(" --%s", o->name);
        if (o->letter && !dup_letter) printf(" -%c", o->letter);
    }
}

static void fish(void) {
    puts("# Install for both ./bare (local repo, not in $PATH) and bare:\n"
         "#   ./bare completions fish > ~/.config/fish/conf.d/bare.fish\n"
         "# If bare is installed in $PATH, ~/.config/fish/completions/bare.fish also works.\n"
         "# (Fish skips autoloading completions/bare.fish when 'bare' is not found in $PATH.)\n"
         "function __bare_first\n"
         "    test (count (commandline -opc)) -eq 1\n"
         "end\n"
         "function __bare_in\n"
         "    set -l words (commandline -opc)\n"
         "    test (count $words) -gt 1; and contains -- $words[2] $argv\n"
         "end");
    fputs("function __bare_is_val_opt\n    contains -- $argv[1]", stdout);
    emit_val_opts();
    puts("\nend\n"
         "function __bare_expect_val\n"
         "    set -l words (commandline -opc)\n"
         "    test (count $words) -ge 3; and not string match -q -- '*=*' $words[-1]; and __bare_is_val_opt $words[-1]\n"
         "end\n"
         "function __bare_pos_count\n"
         "    set -l words (commandline -opc)\n"
         "    if test (count $words) -lt 3\n"
         "        echo 0\n"
         "        return\n"
         "    end\n"
         "    set -l n 0\n"
         "    set -l skip 0\n"
         "    set -l plain 0\n"
         "    for w in $words[3..-1]\n"
         "        if test $skip -eq 1\n"
         "            set skip 0\n"
         "        else if test $plain -eq 1\n"
         "            set n (math $n + 1)\n"
         "        else if test \"$w\" = --\n"
         "            set plain 1\n"
         "        else if string match -q -- '-*' $w\n"
         "            if not string match -q -- '*=*' $w; and __bare_is_val_opt $w\n"
         "                set skip 1\n"
         "            end\n"
         "        else\n"
         "            set n (math $n + 1)\n"
         "        end\n"
         "    end\n"
         "    echo $n\n"
         "end\n"
         "function __bare_need_pos\n"
         "    not __bare_expect_val; and not string match -q -- '-*' (commandline -ct); and test (__bare_pos_count) -eq $argv[1]\n"
         "end\n"
         "function __bare_files\n"
         "    set -l tok (commandline -ct | string replace -r -- '^-[^=]*=' '')\n"
         "    set -l all (complete -C \"__fish_command_without_completions $tok\")\n"
         "    set -l pat (string join '|' -- $argv)\n"
         "    for f in $all\n"
         "        if string match -qr -- \"(/|\\\\.($pat))(\\t.*)?\\$\" $f\n"
         "            echo -- $f\n"
         "        end\n"
         "    end\n"
         "end\n"
         "complete -c bare -e\n"
         "complete -c bare -f\n"
         "complete -c bare -n __bare_first -s V -l version -d 'print version'\n"
         "complete -c bare -n __bare_first -s h -l help -d 'show help'\n"
         "complete -c bare -n __bare_first -s v -l verbose -d 'increase verbosity (-v, -vv, -vvv)'");
    for (const command *c = commands; c->id; c++) {
        printf("complete -c bare -n __bare_first -a %s -d '", c->name);
        quoted(c->help, "", 1);
        puts("'");
    }
    for (const command *c = commands; c->id; c++) {
        if (c->files) {
            printf("complete -c bare -n '__bare_in ");
            names(c, " ");
            printf("; and __bare_need_pos 0' -a '(__bare_files %s)'\n", c->files);
        }
        if (c->words) {
            printf("complete -c bare -n '__bare_in ");
            names(c, " ");
            printf("; and __bare_need_pos 0' -a '%s'\n", c->words);
        }
        for (const option *o = options; o->of; o++) {
            if (!(o->of & c->id) || !o->name || !o->help) continue;
            printf("complete -c bare -n '__bare_in ");
            names(c, " ");
            printf("' -l %s", o->name);
            if (o->letter) printf(" -s %c", o->letter);
            if (o->arg) {
                if (o->choices && !strcmp(o->choices, "path")) {
                    fputs(" -r -F", stdout);
                } else {
                    fputs(" -x", stdout);
                    if (o->choices && !strncmp(o->choices, "file:", 5))
                        printf(" -a '(__bare_files %s)'", o->choices + 5);
                    else if (o->choices) {
                        fputs(" -a '", stdout);
                        quoted(o->choices, "", 1);
                        putchar('\'');
                    }
                }
            }
            fputs(" -d '", stdout);
            quoted(o->help, "", 1);
            puts("'");
        }
    }
}

static void zsh(void) {
    puts("#compdef bare\n"
         "# eval \"$(./bare completions zsh)\" in ~/.zshrc (after compinit),\n"
         "# or save as _bare in a directory of $fpath\n"
         "_bare() {\n"
         "  local -a commands\n"
         "  commands=(");
    for (const command *c = commands; c->id; c++) { printf("    '%s:", c->name); quoted(c->help, ":", 0); puts("'"); }
    puts("  )\n"
         "  if (( CURRENT == 2 )); then\n"
         "    _describe -t commands command commands\n"
         "    _arguments '(-V --version)'{-V,--version}'[print version]' '(-h --help)'{-h,--help}'[show help]' '*'{-v,--verbose}'[increase verbosity (-v, -vv, -vvv)]'\n"
         "    return\n"
         "  fi\n"
         "  shift words; (( CURRENT-- ))\n"
         "  case $words[1] in");
    for (const command *c = commands; c->id; c++) {
        printf("    "); names(c, "|"); printf(") _arguments -S");
        for (const option *o = options; o->of; o++) {
            if (!(o->of & c->id) || !o->name || !o->help) continue;
            printf(" \\\n      ");
            if (o->letter) {
                if (o->kind == '+') printf("'*'{-%c,--%s}'[", o->letter, o->name);
                else printf("'(-%c --%s)'{-%c,--%s}'[", o->letter, o->name, o->letter, o->name);
            } else printf("'%s--%s[", (o->kind == 'S' || o->kind == '+') ? "*" : "", o->name);
            quoted(o->help, "[]:", 0);
            putchar(']');
            if (o->arg) {
                if (o->choices && !strcmp(o->choices, "path")) {
                    printf(":%s:_files", o->arg);
                } else if (o->choices && !strncmp(o->choices, "file:", 5)) {
                    printf(":%s:_files -g \"*.(", o->arg);
                    for (const char *f = o->choices + 5; *f; f++) putchar(*f == ' ' ? '|' : *f);
                    fputs(")\"", stdout);
                } else if (o->choices) {
                    printf(":%s:(%s)", o->arg, o->choices);
                } else {
                    printf(":%s:", o->arg);
                }
            }
            putchar('\'');
        }
        if (c->files) {
            if (c->id == CONVERT) {
                printf(" \\\n      '1:model:_alternative \"files:model file:_files -g \\\"*.(");
                for (const char *f = c->files; *f; f++) putchar(*f == ' ' ? '|' : *f);
                printf(")\\\"\" \"directories:model folder:_files -/\"'");
            } else {
                printf(" \\\n      '1:file:_files -g \"*.(");
                for (const char *f = c->files; *f; f++) putchar(*f == ' ' ? '|' : *f);
                printf(")\"'");
            }
        }
        if (c->words) printf(" \\\n      '1:word:(%s)'", c->words);
        if (c->most > 1) {
            if (c->id == DECIDE) printf(" \\\n      '2:state or request.json:_files -g \"*.json\"'");
            else printf(" \\\n      '2:%s:%s'", c->id == INFERE ? "prompt" : "output", c->id == INFERE ? "" : "_files");
        }
        puts(" ;;");
    }
    puts("  esac\n"
         "}\n"
         "if [[ $funcstack[1] == _bare ]]; then _bare \"$@\"; else compdef _bare bare ./bare; fi");
}

static void bash(void) {
    puts("# eval \"$(./bare completions bash)\" in ~/.bashrc\n"
         "_bare() {\n"
         "  local cur=\"${COMP_WORDS[COMP_CWORD]}\" prev=\"${COMP_WORDS[COMP_CWORD-1]}\" words=\n"
         "  COMPREPLY=()\n"
         "  if [ \"$COMP_CWORD\" -eq 1 ]; then");
    printf("    words='");
    for (const command *c = commands; c->id; c++) printf("%s ", c->name);
    puts("-V --version -h --help -v -vv -vvv --verbose'\n"
         "  else\n"
         "    case \"$prev\" in");
    for (const option *o = options; o->of; o++) {
        if (!o->name || !o->arg || !o->choices) continue;
        if (!strcmp(o->choices, "path") || !strncmp(o->choices, "file:", 5)) {
            if (o->letter) printf("      --%s|-%c) return ;;\n", o->name, o->letter);
            else printf("      --%s) return ;;\n", o->name);
        } else {
            printf("      --%s) COMPREPLY=($(compgen -W '%s' -- \"$cur\")); return ;;\n", o->name, o->choices);
        }
    }
    puts("    esac\n"
         "    case \"${COMP_WORDS[1]}\" in");
    for (const command *c = commands; c->id; c++) {
        printf("      "); names(c, "|"); printf(") words='");
        if (c->words) printf("%s ", c->words);
        for (const option *o = options; o->of; o++) if ((o->of & c->id) && o->name && o->help) {
            printf("--%s ", o->name);
            if (o->kind == '+') fputs("-v -vv -vvv ", stdout);
        }
        puts("' ;;");
    }
    puts("    esac\n"
         "    case \"${COMP_WORDS[1]}\" in help|completions) ;; *) [ \"${cur#-}\" = \"$cur\" ] && return ;; esac   # file names\n"
         "  fi\n"
         "  COMPREPLY=($(compgen -W \"$words\" -- \"$cur\"))\n"
         "}\n"
         "complete -o default -F _bare bare ./bare");
}

int cmd_completions(int n, char **arg) {
    (void)n;
    if (!strcmp(arg[0], "fish")) fish();
    else if (!strcmp(arg[0], "zsh")) zsh();
    else if (!strcmp(arg[0], "bash")) bash();
    else cli_wrong(cli_command("completions"), "no completions for '%s' (expected fish, zsh or bash)", arg[0]);
    return 0;
}
