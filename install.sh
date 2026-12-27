#!/bin/sh
# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
# BareInference installer for macOS (Apple Silicon)
#
#   curl -fsSL https://raw.githubusercontent.com/Vitruves/BareInference/main/install.sh | sh
#
# Auto-detects Mac compatibility before installing and verifies CPU/SIMD/AMX/GPU,
# with 'bare audit' right after; removes everything automatically if incompatible.

set -eu

main() {
    REPO="${BARE_REPO:-Vitruves/BareInference}"
    PREFIX="${BARE_PREFIX:-${PREFIX:-$HOME/.local}}"
    REF="${BARE_REF:-}"
    BINDIR="$PREFIX/bin"
    DATADIR="$PREFIX/share/bare"
    TMPDIR_WORK=""
    INSTALLED=0

    # ---- 1. Auto-detect Mac compatibility ----
    check_mac_compatibility

    # ---- 2. Prepare temp workspace (always cleaned up) ----
    TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/bare-install.XXXXXX")"
    trap 'cleanup_on_exit' EXIT INT TERM

    # ---- 3. Obtain & install bare (local checkout -> release binary -> native source build) ----
    if [ -z "$REF" ] && [ -f Makefile ] && [ -f src/main.c ] && [ -f src/dsl/bkc.py ]; then
        check_build_tools
        info "building from local checkout ($NCPU threads)..."
        build_source "." "$NCPU"
        install_artifacts "./bare" "./build/gpu.archive"
    elif try_release_binary; then
        :
    else
        check_build_tools
        SRC_REF="${REF:-main}"
        TARBALL="$TMPDIR_WORK/src.tar.gz"
        download_source "$SRC_REF" "$TARBALL"

        info "extracting source..."
        tar -xzf "$TARBALL" -C "$TMPDIR_WORK"
        SRC_DIR=""
        for d in "$TMPDIR_WORK"/*; do
            if [ -d "$d" ] && [ -f "$d/Makefile" ] && [ -f "$d/src/main.c" ]; then
                SRC_DIR="$d"
                break
            fi
        done
        if [ -z "$SRC_DIR" ]; then
            err "downloaded archive does not look like BareInference"
            exit 1
        fi

        info "building natively for $CHIP ($NCPU threads)..."
        build_source "$SRC_DIR" "$NCPU"
        install_artifacts "$SRC_DIR/bare" "$SRC_DIR/build/gpu.archive"
    fi

    # ---- 4. Verify hardware compatibility with 'bare audit'; remove everything if incompatible ----
    info "verifying CPU, AMX/SME, and Metal GPU..."
    if ! "$BINDIR/bare" audit; then
        remove_installed
        INSTALLED=0
        err "this Mac is not compatible (hardware audit failed) — installed files removed"
        exit 1
    fi

    INSTALLED=0
    finish_install
}

# ---- Styled messages (non-bold red / orange / green "bare" prefix) ----

use_color() {
    if [ -n "${NO_COLOR:-}" ]; then return 1; fi
    if [ -n "${CLICOLOR_FORCE:-}" ] && [ "${CLICOLOR_FORCE}" != "0" ]; then return 0; fi
    if [ "${TERM:-}" = "dumb" ]; then return 1; fi
    [ -t "$1" ]
}

orange_code() {
    case "${COLORTERM:-}:${TERM:-}" in
        *truecolor*|*24bit*|*256*|*xterm*|*kitty*|*ghostty*|*alacritty*|*wezterm*|*tmux*|*screen*)
            printf '\033[38;5;208m' ;;
        *)
            printf '\033[33m' ;;
    esac
}

err() {
    if use_color 2; then
        printf '\033[31mbare\033[0m: %s\n' "$*" >&2
    else
        printf 'bare: %s\n' "$*" >&2
    fi
}

warn() {
    if use_color 2; then
        printf '%sbare\033[0m: %s\n' "$(orange_code)" "$*" >&2
    else
        printf 'bare: %s\n' "$*" >&2
    fi
}

ok() {
    if use_color 1; then
        printf '\033[32mbare\033[0m: %s\n' "$*"
    else
        printf 'bare: %s\n' "$*"
    fi
}

info() {
    if use_color 2; then
        printf '\033[2mbare: %s\033[0m\n' "$*" >&2
    else
        printf 'bare: %s\n' "$*" >&2
    fi
}

# ---- Cleanup / rollback ----

remove_installed() {
    rm -f \
        "$BINDIR/bare" \
        "$DATADIR/gpu.archive" \
        "$PREFIX/share/fish/vendor_completions.d/bare.fish" \
        "$PREFIX/share/zsh/site-functions/_bare" \
        "$PREFIX/share/bash-completion/completions/bare"
    rmdir "$DATADIR" 2>/dev/null || true
    if [ "$PREFIX" = "$HOME/.local" ]; then
        rm -f "$HOME/.config/fish/conf.d/bare.fish" "$HOME/.config/fish/completions/bare.fish"
    fi
}

cleanup_on_exit() {
    if [ "${INSTALLED:-0}" -eq 1 ]; then
        remove_installed
    fi
    if [ -n "${TMPDIR_WORK:-}" ]; then
        rm -rf "$TMPDIR_WORK"
    fi
}

# ---- Mac compatibility auto-detection ----

check_mac_compatibility() {
    OS="$(uname -s)"
    ARCH="$(uname -m)"

    if [ "$OS" != "Darwin" ]; then
        err "incompatible OS: macOS on Apple Silicon is required (detected: $OS $ARCH)"
        exit 1
    fi

    ROSETTA="$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)"
    if [ "$ARCH" != "arm64" ]; then
        if [ "$ROSETTA" = "1" ]; then
            err "this shell is running under Rosetta 2 (x86_64) on Apple Silicon"
            info "re-run natively: curl -fsSL https://raw.githubusercontent.com/$REPO/main/install.sh | arch -arm64 sh"
        else
            err "incompatible Mac: Apple Silicon is required (detected: Intel $ARCH)"
        fi
        exit 1
    fi

    CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "Apple Silicon")"
    MACOS="$(sw_vers -productVersion 2>/dev/null || echo "0.0")"
    MACOS_MAJOR="$(printf '%s' "$MACOS" | cut -d. -f1)"
    NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
    PCORES="$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo "$NCPU")"
    ECORES="$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo 0)"
    RAM_GB="$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))"

    I8MM="$(sysctl -n hw.optional.arm.FEAT_I8MM 2>/dev/null || echo 0)"
    FP16="$(sysctl -n hw.optional.arm.FEAT_FP16 2>/dev/null || echo 0)"
    DOTPROD="$(sysctl -n hw.optional.arm.FEAT_DotProd 2>/dev/null || echo 0)"
    SME="$(sysctl -n hw.optional.arm.FEAT_SME 2>/dev/null || echo 0)"

    if [ "$FP16" != "1" ] || [ "$DOTPROD" != "1" ]; then
        err "incompatible CPU: $CHIP is missing required ARM64 NEON FP16/DotProd extensions"
        exit 1
    fi

    case "$MACOS_MAJOR" in
        ''|*[!0-9]*) ;;
        *)
            if [ "$MACOS_MAJOR" -lt 15 ]; then
                err "incompatible macOS: macOS 15 or later is required for Metal 3.2 (detected: macOS $MACOS)"
                exit 1
            fi ;;
    esac

    MATRIX="AMX"
    if [ "$SME" = "1" ]; then
        MATRIX="SME"
    fi
    ok "compatible Mac: $CHIP (${PCORES}P+${ECORES}E cores, ${RAM_GB} GB, macOS $MACOS · NEON$([ "$I8MM" = "1" ] && echo " i8mm"), $MATRIX, Metal)"
}

# ---- Build & install helpers ----

need_cmd() {
    command -v "$1" >/dev/null 2>&1
}

check_build_tools() {
    if ! need_cmd clang || ! need_cmd make; then
        err "Xcode Command Line Tools are required — run 'xcode-select --install'"
        exit 1
    fi
    if ! xcrun metal --version >/dev/null 2>&1; then
        err "Metal toolchain is required — install Xcode or run 'xcodebuild -downloadComponent MetalToolchain'"
        exit 1
    fi
    if ! need_cmd python3; then
        err "python3 is required to generate NEON/Metal kernels"
        exit 1
    fi
}

try_release_binary() {
    [ "$I8MM" = "1" ] || return 1           # the binary is built for the M2 and later; an M1 builds its own from source
    need_cmd curl || return 1
    if [ -n "$REF" ]; then
        BASE_URL="https://github.com/$REPO/releases/download/$REF"
    else
        BASE_URL="https://github.com/$REPO/releases/latest/download"
    fi
    ASSET_URL="$BASE_URL/bare-macos-arm64.tar.gz"
    SUMS_URL="$BASE_URL/SHA256SUMS"
    BIN_TAR="$TMPDIR_WORK/bare-macos-arm64.tar.gz"

    if ! curl -fsSL "$ASSET_URL" -o "$BIN_TAR" 2>/dev/null; then
        return 1
    fi

    info "downloaded prebuilt release binary"
    if curl -fsSL "$SUMS_URL" -o "$TMPDIR_WORK/SHA256SUMS" 2>/dev/null; then
        EXPECTED="$(awk '/bare-macos-arm64\.tar\.gz/ { print $1; exit }' "$TMPDIR_WORK/SHA256SUMS")"
        if [ -n "$EXPECTED" ]; then
            ACTUAL="$(shasum -a 256 "$BIN_TAR" | awk '{ print $1 }')"
            if [ "$EXPECTED" != "$ACTUAL" ]; then
                err "SHA-256 mismatch for bare-macos-arm64.tar.gz"
                exit 1
            fi
        fi
    fi

    BIN_DIR="$TMPDIR_WORK/bin_extract"
    mkdir -p "$BIN_DIR"
    tar -xzf "$BIN_TAR" -C "$BIN_DIR"
    if [ ! -f "$BIN_DIR/bare" ]; then
        return 1
    fi
    install_artifacts "$BIN_DIR/bare" "$BIN_DIR/gpu.archive"
    return 0
}

download_source() {
    ref="$1"
    dest="$2"
    if ! need_cmd curl; then
        err "curl is required to download BareInference"
        exit 1
    fi
    info "downloading $REPO ($ref)..."
    for url in \
        "https://github.com/$REPO/archive/refs/heads/$ref.tar.gz" \
        "https://github.com/$REPO/archive/refs/tags/$ref.tar.gz" \
        "https://github.com/$REPO/archive/$ref.tar.gz"
    do
        if curl -fsSL "$url" -o "$dest" 2>/dev/null; then
            return 0
        fi
    done
    err "could not download $REPO@$ref from GitHub"
    exit 1
}

build_source() {
    dir="$1"
    jobs="$2"
    LOG="$TMPDIR_WORK/build.log"
    if ! (cd "$dir" && make -j"$jobs" all) >"$LOG" 2>&1; then
        err "build failed (last 30 lines):"
        tail -n 30 "$LOG" >&2
        exit 1
    fi
}

install_artifacts() {
    bin_src="$1"
    agx_src="$2"

    INSTALLED=1
    install -d "$BINDIR" "$DATADIR"
    install -m 755 "$bin_src" "$BINDIR/bare"
    if [ -f "$agx_src" ]; then
        install -m 644 "$agx_src" "$DATADIR/gpu.archive"
    fi

    install -d \
        "$PREFIX/share/fish/vendor_completions.d" \
        "$PREFIX/share/zsh/site-functions" \
        "$PREFIX/share/bash-completion/completions"
    "$BINDIR/bare" completions fish > "$PREFIX/share/fish/vendor_completions.d/bare.fish"
    "$BINDIR/bare" completions zsh  > "$PREFIX/share/zsh/site-functions/_bare"
    "$BINDIR/bare" completions bash > "$PREFIX/share/bash-completion/completions/bare"

    if [ "$PREFIX" = "$HOME/.local" ] && [ -d "$HOME/.config/fish" ]; then
        mkdir -p "$HOME/.config/fish/conf.d" "$HOME/.config/fish/completions"
        "$BINDIR/bare" completions fish > "$HOME/.config/fish/conf.d/bare.fish"
        "$BINDIR/bare" completions fish > "$HOME/.config/fish/completions/bare.fish"
    fi
}

finish_install() {
    VER="$("$BINDIR/bare" -V 2>/dev/null || echo "bare")"
    ok "installed $VER -> $BINDIR/bare"
    case ":${PATH:-}:" in
        *":$BINDIR:"*)
            info "run 'bare help' to get started" ;;
        *)
            warn "$BINDIR is not in your PATH"
            SH_NAME="$(basename "${SHELL:-zsh}")"
            case "$SH_NAME" in
                fish)
                    info "add it with: fish_add_path $BINDIR" ;;
                bash)
                    info "add it with: echo 'export PATH=\"$BINDIR:\$PATH\"' >> ~/.bash_profile && source ~/.bash_profile" ;;
                *)
                    info "add it with: echo 'export PATH=\"$BINDIR:\$PATH\"' >> ~/.zshrc && source ~/.zshrc" ;;
            esac ;;
    esac
}

main "$@"
