// 0o-engine CUDA launcher (fully static, no host library requirements).
//
// Everything the server needs except the NVIDIA driver is embedded:
//   - the server, with the CUDA runtime and cuBLAS linked statically
//   - glibc's dynamic loader and libraries from the build host
//
// On startup the launcher:
//   1. checks that the NVIDIA kernel driver is loaded and new enough for
//      CUDA 12 (>= 525), and prints the one-line setup command if not
//   2. extracts the runtime to ~/.cache/0o/runtime/<payload-id>/ if needed
//   3. exec()s the bundled loader on the server, so the host glibc version
//      does not matter. host library paths (ld.so.cache, LD_LIBRARY_PATH) are
//      still searched after the bundled ones, which is how the host's
//      libcuda.so.1 (part of the driver) is found. the environment is not
//      changed, so programs the server starts use the host's own libraries.

#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#ifndef OO_PAYLOAD_ID
#define OO_PAYLOAD_ID "dev"
#endif

#ifndef OO_TARGET_NAME
#define OO_TARGET_NAME "0o-engine-p100"
#endif

// CUDA 12.x minor-version compatibility floor (R525)
#define OO_DRIVER_MIN_MAJOR 525

#define PAYLOAD(sym) \
    extern const char _binary_##sym##_start[]; \
    extern const char _binary_##sym##_end[];

PAYLOAD(p_server)
PAYLOAD(p_ld)
PAYLOAD(p_libc)
PAYLOAD(p_libm)
PAYLOAD(p_libdl)
PAYLOAD(p_libpthread)
PAYLOAD(p_librt)

struct payload {
    const char * name;
    const char * start;
    const char * end;
    mode_t       mode;
};

static const struct payload payloads[] = {
    { "0o-engine-real",          _binary_p_server_start,     _binary_p_server_end,     0755 },
    { "ld-linux-x86-64.so.2",    _binary_p_ld_start,         _binary_p_ld_end,         0755 },
    { "libc.so.6",               _binary_p_libc_start,       _binary_p_libc_end,       0644 },
    { "libm.so.6",               _binary_p_libm_start,       _binary_p_libm_end,       0644 },
    { "libdl.so.2",              _binary_p_libdl_start,      _binary_p_libdl_end,      0644 },
    { "libpthread.so.0",         _binary_p_libpthread_start, _binary_p_libpthread_end, 0644 },
    { "librt.so.1",              _binary_p_librt_start,      _binary_p_librt_end,      0644 },
};

#define N_PAYLOADS (sizeof(payloads) / sizeof(payloads[0]))

static const char * SETUP_HELP =
    "\n"
    "the only requirement is the NVIDIA driver (version 525 to 580; 580 is the\n"
    "last driver series that supports Pascal GPUs such as the Tesla P100).\n"
    "install it with the command for your distribution, then reboot:\n"
    "\n"
    "  Ubuntu / Debian:\n"
    "    sudo apt install -y nvidia-driver-580 && sudo reboot\n"
    "\n"
    "  Fedora (RPM Fusion legacy 580xx driver):\n"
    "    sudo dnf install -y https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm https://mirrors.rpmfusion.org/nonfree/fedora/rpmfusion-nonfree-release-$(rpm -E %fedora).noarch.rpm && sudo dnf install -y akmod-nvidia-580xx xorg-x11-drv-nvidia-580xx-cuda && sudo reboot\n"
    "\n"
    "  Arch (AUR legacy 580xx driver):\n"
    "    sudo pacman -S --needed linux-headers && yay -S nvidia-580xx-dkms nvidia-580xx-utils && sudo reboot\n"
    "\n"
    "check it with: nvidia-smi\n";

static void die(const char * msg) {
    fprintf(stderr, OO_TARGET_NAME ": %s\n", msg);
    exit(1);
}

// returns the loaded NVIDIA kernel driver major version, 0 if none is loaded
static int nvidia_driver_major(void) {
    FILE * f = fopen("/proc/driver/nvidia/version", "r");
    if (f == NULL) {
        return 0;
    }
    char line[512] = {0};
    int major = -1;
    if (fgets(line, sizeof(line), f) != NULL) {
        // "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.178.04  ..."
        const char * p = strstr(line, "Kernel Module");
        if (p != NULL) {
            p += strlen("Kernel Module");
            while (*p == ' ' || *p == '\t') {
                p++;
            }
            if (sscanf(p, "%d", &major) != 1) {
                major = -1;
            }
        }
    }
    fclose(f);
    return major; // -1: loaded but unparseable (open kernel module variants etc.)
}

static int path_exists(const char * path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static void write_blob(const char * path, const char * start, const char * end, mode_t mode) {
    char tmp[1300];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int) getpid());
    FILE * f = fopen(tmp, "wb");
    if (f == NULL) {
        die(strerror(errno));
    }
    size_t n = end - start;
    if (fwrite(start, 1, n, f) != n || fclose(f) != 0) {
        unlink(tmp);
        die("failed to write runtime payload (disk full?)");
    }
    chmod(tmp, mode);
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        die(strerror(errno));
    }
}

int main(int argc, char ** argv) {
    // 1. NVIDIA driver check
    const int drv = nvidia_driver_major();
    if (drv == 0 && getenv("OO_SKIP_DRIVER_CHECK") == NULL) {
        fprintf(stderr, OO_TARGET_NAME ": no NVIDIA driver is loaded.\n%s", SETUP_HELP);
        return 1;
    }
    if (drv > 0 && drv < OO_DRIVER_MIN_MAJOR) {
        fprintf(stderr, OO_TARGET_NAME ": the NVIDIA driver %d is too old (CUDA 12 needs >= %d).\n%s",
                drv, OO_DRIVER_MIN_MAJOR, SETUP_HELP);
        return 1;
    }

    // 2. extract the runtime if missing
    const char * workspace = getenv("OO_WORKSPACE");
    char dir[1024];
    if (workspace != NULL && workspace[0] != '\0') {
        snprintf(dir, sizeof(dir), "%s/runtime/%s", workspace, OO_PAYLOAD_ID);
    } else {
        const char * home = getenv("HOME");
        if (home == NULL) {
            die("HOME is not set (or set OO_WORKSPACE)");
        }
        snprintf(dir, sizeof(dir), "%s/.cache/0o/runtime/%s", home, OO_PAYLOAD_ID);
    }

    char stamp_path[1200];
    snprintf(stamp_path, sizeof(stamp_path), "%s/.extracted", dir);

    int complete = path_exists(stamp_path);
    char paths[N_PAYLOADS][1200];
    for (size_t i = 0; i < N_PAYLOADS; i++) {
        snprintf(paths[i], sizeof(paths[i]), "%s/%s", dir, payloads[i].name);
        complete = complete && path_exists(paths[i]);
    }

    if (!complete) {
        char cmd[1200];
        snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", dir);
        if (system(cmd) != 0) {
            die("failed to create runtime directory");
        }
        for (size_t i = 0; i < N_PAYLOADS; i++) {
            write_blob(paths[i], payloads[i].start, payloads[i].end, payloads[i].mode);
        }
        FILE * st = fopen(stamp_path, "w");
        if (st != NULL) {
            fputs(OO_PAYLOAD_ID, st);
            fclose(st);
        }
    }

    // 3. exec: <dir>/ld-linux-x86-64.so.2 --library-path <dir>[:$LD_LIBRARY_PATH]
    //          --argv0 <argv[0]> <dir>/0o-engine-real args...
    char libpath[8192];
    const char * host_lp = getenv("LD_LIBRARY_PATH");
    if (host_lp != NULL && host_lp[0] != '\0') {
        snprintf(libpath, sizeof(libpath), "%s:%s", dir, host_lp);
    } else {
        snprintf(libpath, sizeof(libpath), "%s", dir);
    }

    char ** nargv = calloc((size_t) argc + 7, sizeof(char *));
    if (nargv == NULL) {
        die("out of memory");
    }
    int k = 0;
    nargv[k++] = paths[1];
    nargv[k++] = "--library-path";
    nargv[k++] = libpath;
    nargv[k++] = "--argv0";
    nargv[k++] = argv[0];
    nargv[k++] = paths[0];
    for (int i = 1; i < argc; i++) {
        nargv[k++] = argv[i];
    }
    nargv[k] = NULL;

    execv(paths[1], nargv);
    fprintf(stderr, OO_TARGET_NAME ": failed to start %s: %s\n", paths[0], strerror(errno));
    return 1;
}
