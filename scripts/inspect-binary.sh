#!/bin/sh
# Fail on accidental developer-library links or a higher OS/glibc requirement.
set -eu
binary=$1
target=$2
report=$3
case "$target" in
  aarch64-apple-darwin)
    test "$(uname -s)" = Darwin
    file "$binary" | grep -q 'Mach-O 64-bit executable arm64'
    otool -L "$binary" > "$report"
    otool -l "$binary" >> "$report"
    sed 's|^.*\/game-screen-pick:$|game-screen-pick:|' "$report" > "$report.normalized"
    mv "$report.normalized" "$report"
    # System dylibs/frameworks are supplied by macOS, never Homebrew or an rpath.
    otool -L "$binary" | awk 'NR > 1 {print $1}' | while IFS= read -r dependency; do
      case "$dependency" in /usr/lib/*|/System/Library/Frameworks/*) ;;
        *) printf 'Unsupported dynamic library: %s\n' "$dependency" >&2; exit 1 ;;
      esac
    done
    minimum=$(otool -l "$binary" | awk '/cmd LC_BUILD_VERSION/ {build=1} build && $1 == "minos" {print $2; build=0}')
    test "$minimum" = 14.0
    ;;
  x86_64-unknown-linux-gnu)
    test "$(uname -s)" = Linux
    file "$binary" | grep -q 'ELF 64-bit LSB.*x86-64'
    readelf -d "$binary" > "$report"
    readelf --version-info "$binary" >> "$report"
    # Loader addresses vary with ASLR; retain every resolved library and path.
    ldd_output=$(ldd "$binary")
    printf '%s\n' "$ldd_output" | sed -E 's/ \(0x[0-9a-f]+\)//g' >> "$report"
    # GTK and WebKit load additional system libraries. Reject dependencies on
    # unresolvable files or build-host paths, including on a machine with them installed.
    if ! printf '%s\n' "$ldd_output" | awk '
      $2 == "=>" && $3 !~ /^\/(usr\/)?lib[0-9]*\// {bad=1}
      $1 ~ /^\// && $1 !~ /^\/(usr\/)?lib[0-9]*\// {bad=1}
      END {exit bad}'; then
      printf 'Unsupported or unresolved dynamic library\n' >&2; exit 1
    fi
    # linuxdeploy can set a single package-relative search path for the AppImage.
    if ! readelf -d "$binary" | awk '
      /\((RPATH|RUNPATH)\)/ && $NF != "[$ORIGIN/../lib]" {bad=1}
      END {exit bad}'; then
      printf 'Unexpected runtime library search path\n' >&2; exit 1
    fi
    readelf --version-info "$binary" | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sort -u \
      | awk -F_ '{split($2,v,"."); if (v[1] > 2 || (v[1] == 2 && (v[2] > 35 || (v[2] == 35 && v[3] > 0)))) bad=1} END {exit bad}'
    ;;
  x86_64-pc-windows-msvc|aarch64-pc-windows-msvc)
    binary=$(cygpath -w "$binary")
    report=$(cygpath -w "$report")
    pwsh -NoLogo -NoProfile -File "$(dirname "$0")/inspect-windows-binary.ps1" \
      -Binary "$binary" -Target "$target" -Report "$report"
    ;;
  *) printf 'Unsupported target: %s\n' "$target" >&2; exit 1 ;;
esac
