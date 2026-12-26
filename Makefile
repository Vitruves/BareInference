# BareInference build configuration (Apple Silicon M2/M3/M4+)
# Override on command line, e.g.: make -j8 CPU=apple-m2 LTO=0  |  make install PREFIX=~/.local

CPU      ?= native
LTO      ?= thin
PREFIX   ?= $(HOME)/.local
BINDIR   ?= $(PREFIX)/bin
DATADIR  ?= $(PREFIX)/share/bare
DESTDIR  ?=
MODEL    ?= models/Qwen3-0.6B-Q8_0.gguf

LTO_FLAG := $(if $(filter thin,$(LTO)),-flto=thin,$(if $(filter full 1 yes,$(LTO)),-flto,))

INC      = $(addprefix -Isrc/,core format cpu gpu text spec cli arch)
# Aggressive native Apple Silicon SIMD/FP optimization (preserves -INFINITY & NaN for masked logits & audit)
OPTFLAGS = -O3 -mcpu=$(CPU) \
           -fno-math-errno -fno-trapping-math -fno-signed-zeros \
           -freciprocal-math -fassociative-math -ffp-contract=fast \
           -fvectorize -fslp-vectorize -funroll-loops \
           -fomit-frame-pointer -fstrict-aliasing

CFLAGS   = $(OPTFLAGS) $(LTO_FLAG) -Wall -Wextra $(INC)
ASFLAGS  = -O3 -mcpu=$(CPU) -Wall -Wextra $(INC)
LDFLAGS  = -O3 -mcpu=$(CPU) $(LTO_FLAG) -Wl,-dead_strip
METAL    = -O3 -std=metal3.2 -ffast-math -ffp-contract=fast \
           -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast \
           -Wall -Wno-parentheses -Ibuild/gen
LIBS     = -framework CoreFoundation -framework Metal -lobjc

GEN_S    = build/gen/bk_neon.S
GEN_H    = build/gen/bk_metal.h
SRC      = $(filter-out %.agx.S,$(wildcard src/*/*.S src/*/*.c))
AGX_S    = $(wildcard src/gpu/*.agx.S)
OBJ      = $(SRC:%=build/%.o) build/gen/bk_neon.S.o
AIR      = $(patsubst %.metal,build/%.air,$(wildcard src/gpu/*.metal))

all: bare build/gpu.archive

$(GEN_S): src/dsl/kernels.bk src/dsl/bkc.py
	@mkdir -p build/gen
	python3 src/dsl/bkc.py src/dsl/kernels.bk $(GEN_S) $(GEN_H)
$(GEN_H): $(GEN_S)
	@touch $@

build/gen/bk_neon.S.o: $(GEN_S) Makefile
	clang $(ASFLAGS) -MMD -MP -c $< -o $@

bare: $(OBJ) build/src/main.c.o
	clang $(LDFLAGS) $^ $(LIBS) -o $@

build/%.c.o: %.c Makefile
	@mkdir -p $(@D)
	clang $(CFLAGS) -MMD -MP -c $< -o $@

build/%.S.o: %.S Makefile
	@mkdir -p $(@D)
	clang $(ASFLAGS) -MMD -MP -c $< -o $@
build/src/gpu/metal_pass.S.o: build/gpu.metallib

build/%.air: %.metal src/gpu/formats.h src/format/iq2.h src/format/iq3.h $(GEN_H) Makefile
	@mkdir -p $(@D)
	xcrun metal $(METAL) -c $< -o $@
build/gpu.metallib: $(AIR)
	xcrun metallib $^ -o $@

build/src/gpu/%.agx.S.o: src/gpu/%.agx.S src/gpu/agx.h Makefile
	@mkdir -p $(@D)
	clang -O3 -mcpu=$(CPU) -Isrc/gpu -c -x assembler-with-cpp $< -o $@
build/agx: tools/agx.m $(AGX_S:%=build/%.o) Makefile
	@mkdir -p $(@D)
	clang -O3 -mcpu=$(CPU) -Wall -Wextra -fobjc-arc -framework Foundation -framework Metal tools/agx.m $(AGX_S:%=build/%.o) -o $@
build/gpu.archive: build/agx build/gpu.metallib
	build/agx build/gpu.metallib $@ || rm -f $@

# ---- Install / Uninstall ----

install: all
	install -d "$(DESTDIR)$(BINDIR)" "$(DESTDIR)$(DATADIR)"
	install -m 755 bare "$(DESTDIR)$(BINDIR)/bare"
	@if [ -f build/gpu.archive ]; then \
		install -m 644 build/gpu.archive "$(DESTDIR)$(DATADIR)/gpu.archive"; \
	fi
	@install -d "$(DESTDIR)$(PREFIX)/share/fish/vendor_completions.d" \
	            "$(DESTDIR)$(PREFIX)/share/zsh/site-functions" \
	            "$(DESTDIR)$(PREFIX)/share/bash-completion/completions"
	@./bare completions fish > "$(DESTDIR)$(PREFIX)/share/fish/vendor_completions.d/bare.fish"
	@./bare completions zsh  > "$(DESTDIR)$(PREFIX)/share/zsh/site-functions/_bare"
	@./bare completions bash > "$(DESTDIR)$(PREFIX)/share/bash-completion/completions/bare"
	@if [ -z "$(DESTDIR)" ] && [ -d "$(HOME)/.config/fish" ]; then \
		mkdir -p "$(HOME)/.config/fish/conf.d" "$(HOME)/.config/fish/completions"; \
		./bare completions fish > "$(HOME)/.config/fish/conf.d/bare.fish"; \
		./bare completions fish > "$(HOME)/.config/fish/completions/bare.fish"; \
	fi
	@echo "Installed:"
	@echo "  binary      -> $(DESTDIR)$(BINDIR)/bare"
	@if [ -f build/gpu.archive ]; then echo "  AGX archive -> $(DESTDIR)$(DATADIR)/gpu.archive"; fi
	@echo "  completions -> fish, zsh, bash (under $(DESTDIR)$(PREFIX)/share)"

uninstall:
	rm -f "$(DESTDIR)$(BINDIR)/bare" \
	      "$(DESTDIR)$(DATADIR)/gpu.archive" \
	      "$(DESTDIR)$(PREFIX)/share/fish/vendor_completions.d/bare.fish" \
	      "$(DESTDIR)$(PREFIX)/share/zsh/site-functions/_bare" \
	      "$(DESTDIR)$(PREFIX)/share/bash-completion/completions/bare"
	@rmdir "$(DESTDIR)$(DATADIR)" 2>/dev/null || true
	@if [ -z "$(DESTDIR)" ]; then \
		rm -f "$(HOME)/.config/fish/conf.d/bare.fish" "$(HOME)/.config/fish/completions/bare.fish"; \
	fi
	@echo "Uninstalled bare from $(DESTDIR)$(PREFIX)"

audit: all
	./bare audit

# ---- Tests (independent: make -j4 test) ----

test: test-kernels test-gpu test-tokens test-logits test-screen test-amx test-packed test-stress
test-stress: build/stress
	build/stress $(MODEL)
	build/stress $(MODEL) fast
test-kernels: build/test_kernels
	build/test_kernels
test-gpu: build/test_gpu
	build/test_gpu
test-tokens test-logits test-screen test-amx test-packed: test-%: build/compare
	build/compare $* $(MODEL)

build/test_kernels build/stress: build/%: tests/%.c $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) $^ $(LIBS) -o $@
build/test_gpu: tests/test_gpu.m $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) -Wno-missing-field-initializers -fobjc-arc $^ -framework CoreFoundation -framework Metal -framework Foundation -o $@
# The passes of src/arch against a build of llama.cpp: make build/arch REF=/path/to/llama.cpp (with build/bin/libllama.dylib)
REF ?= $(HOME)/llama.cpp
build/arch: tests/arch.c $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) -Wno-deprecated-declarations -I$(REF)/include -I$(REF)/ggml/include $^ -L$(REF)/build/bin -lllama -lggml -lggml-base $(LIBS) -Wl,-rpath,$(REF)/build/bin -o $@
# The tokenizer against the same build: build/words FILE.gguf...
build/words: tests/words.c $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) -Wno-deprecated-declarations -I$(REF)/include -I$(REF)/ggml/include $^ -L$(REF)/build/bin -lllama -lggml -lggml-base $(LIBS) -Wl,-rpath,$(REF)/build/bin -o $@
# Chat templates against Python's jinja2: make build/templates && python3 tests/templates.py $(REF)/models/templates
build/templates: tests/templates.c $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) $^ $(LIBS) -o $@
# Runs both engines in one process; needs llama.cpp from Homebrew.
LLAMA = $(shell brew --prefix)
build/compare: tests/compare.c $(OBJ)
	clang $(CFLAGS) $(LDFLAGS) -Wno-deprecated-declarations -I$(LLAMA)/include $^ -L$(LLAMA)/lib -lllama -lggml -lggml-base $(LIBS) -framework Accelerate -Wl,-rpath,$(LLAMA)/lib -o $@

clean:
	rm -rf bare build

help:
	@printf "BareInference Makefile\n\n"
	@printf "Targets:\n"
	@printf "  make [all]           Build ./bare and build/gpu.archive (M3 AGX3 kernels)\n"
	@printf "  make bare            Build ./bare only\n"
	@printf "  make install         Build and install bare, gpu.archive, and fish/zsh/bash completions\n"
	@printf "  make uninstall       Remove installed bare, gpu.archive, and completions\n"
	@printf "  make audit           Run './bare audit' (CPU/SIMD/AMX/GPU precision self-test)\n"
	@printf "  make test            Run full test suite (kernels, GPU, compare vs llama.cpp, stress)\n"
	@printf "  make test-kernels    Test CPU NEON/AMX/tile kernels against double precision\n"
	@printf "  make test-gpu        Test all Metal & AGX GPU kernels against double precision\n"
	@printf "  make test-stress     Multi-threaded P+E helper stress test\n"
	@printf "  make clean           Remove ./bare and build/\n"
	@printf "  make help            Show this help\n\n"
	@printf "Variables (current defaults):\n"
	@printf "  CPU=%-14s Target Apple Silicon CPU (-mcpu=\$$CPU; 'native' enables all local SIMD)\n" "$(CPU)"
	@printf "  LTO=%-14s Link-time optimization: thin, full, or 0\n" "$(LTO)"
	@printf "  PREFIX=%-11s Install prefix (BINDIR=$(BINDIR), DATADIR=$(DATADIR))\n" "$(PREFIX)"
	@printf "  DESTDIR=%-10s Staging root for packaging\n" "$(DESTDIR)"
	@printf "  MODEL=%-12s Model used by 'make test'\n\n" "$(MODEL)"
	@printf "Active build flags:\n"
	@printf "  CFLAGS  = %s\n" "$(CFLAGS)"
	@printf "  LDFLAGS = %s\n" "$(LDFLAGS)"
	@printf "  METAL   = %s\n" "$(METAL)"

-include $(shell find build -name '*.d' 2>/dev/null)
.PHONY: all install uninstall audit test test-kernels test-gpu test-tokens test-logits test-screen test-amx test-packed test-stress clean help
