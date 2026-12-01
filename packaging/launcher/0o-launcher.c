// 0o-engine-gpu launcher (fully static, runs on any glibc).
//
// The real server binary and the vulkan loader are embedded as payloads.
// On startup the launcher:
//   1. checks the host glibc is new enough for the real binary (>= 2.36)
//   2. checks a vulkan driver (ICD) is present, warns if not
//   3. extracts the runtime to ~/.cache/0o/runtime/<payload-id>/ if needed
//   4. exec()s the real server with the loader next to it (its RPATH=$ORIGIN
//      finds libvulkan.so.1 there)
//
// this exists because "libvulkan.so.1 not found" and "GLIBC_2.36 not found"
// happen before any application code can run - only a statically linked
// pre-loader can check and repair the environment.

#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>

#ifndef OO_PAYLOAD_ID
#define OO_PAYLOAD_ID "dev"
#endif

#define OO_GLIBC_MIN_MAJOR 2
#define OO_GLIBC_MIN_MINOR 36

extern const char _binary_server_bin_start[];
extern const char _binary_server_bin_end[];
extern const char _binary_loader_bin_start[];
extern const char _binary_loader_bin_end[];

static void die(const char * msg) {
    fprintf(stderr, "0o-engine-gpu: %s\n", msg);
    exit(1);
}

// returns host glibc version as major*1000+minor, or -1 if undetectable
static int host_glibc_version(void) {
    FILE * f = popen("ldd --version 2>/dev/null", "r");
    if (f == NULL) {
        return -1;
    }
    char line[256] = {0};
    int ver = -1;
    if (fgets(line, sizeof(line), f) != NULL) {
        int major = 0, minor = 0;
        char * p = line + strlen(line);
        // parse trailing version number, e.g. "ldd (Ubuntu GLIBC 2.35-0ubuntu3) 2.35"
        while (p > line && (*p < '0' || *p > '9')) { p--; }
        char * end = p;
        while (p > line && ((*p >= '0' && *p <= '9') || *p == '.')) { p--; }
        if (sscanf(p + 1, "%d.%d", &major, &minor) == 2) {
            (void) end;
            ver = major * 1000 + minor;
        }
    }
    pclose(f);
    return ver;
}

static int path_exists(const char * path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static int dir_has_json(const char * path) {
    char cmd[512];
    snprintf(cmd, sizeof(cmd), "ls '%s'/*.json 2>/dev/null | head -1", path);
    FILE * f = popen(cmd, "r");
    if (f == NULL) {
        return 0;
    }
    char buf[512];
    int found = fgets(buf, sizeof(buf), f) != NULL;
    pclose(f);
    return found;
}

static void write_blob(const char * path, const char * start, const char * end, mode_t mode) {
    FILE * f = fopen(path, "wb");
    if (f == NULL) {
        die(strerror(errno));
    }
    size_t n = end - start;
    if (fwrite(start, 1, n, f) != n) {
        die("failed to write runtime payload (disk full?)");
    }
    fclose(f);
    chmod(path, mode);
}

int main(int argc, char ** argv) {
    // 1. glibc check (the real binary needs >= 2.36)
    int glibc = host_glibc_version();
    if (glibc >= 0 && glibc < OO_GLIBC_MIN_MAJOR * 1000 + OO_GLIBC_MIN_MINOR) {
        fprintf(stderr,
                "0o-engine-gpu: this host has glibc %d.%03d, but the GPU build requires >= %d.%d.\n"
                "use 0o-engine-cpu (fully static, runs anywhere) or upgrade the OS.\n",
                glibc / 1000, glibc % 1000, OO_GLIBC_MIN_MAJOR, OO_GLIBC_MIN_MINOR);
        return 1;
    }

    // 2. vulkan driver (ICD) check - warn only, lavapipe/testing may still work
    if (!dir_has_json("/usr/share/vulkan/icd.d") && !dir_has_json("/etc/vulkan/icd.d") &&
        getenv("VK_ICD_FILENAMES") == NULL && getenv("VK_DRIVER_FILES") == NULL) {
        fprintf(stderr, "0o-engine-gpu: warning: no vulkan driver (ICD) found in "
                        "/usr/share/vulkan/icd.d - is a GPU driver installed?\n");
    }

    // 3. extract the runtime if missing
    const char * workspace = getenv("OO_WORKSPACE");
    char dir[1024];
    if (workspace != NULL && workspace[0] != '\0') {
        snprintf(dir, sizeof(dir), "%s/runtime/%s", workspace, OO_PAYLOAD_ID);
    } else {
        const char * home = getenv("HOME");
        if (home == NULL) {
            die("HOME is not set");
        }
        snprintf(dir, sizeof(dir), "%s/.cache/0o/runtime/%s", home, OO_PAYLOAD_ID);
    }

    char server_path[1200], loader_path[1200], stamp_path[1200];
    snprintf(server_path, sizeof(server_path), "%s/0o-engine-real", dir);
    snprintf(loader_path, sizeof(loader_path), "%s/libvulkan.so.1", dir);
    snprintf(stamp_path, sizeof(stamp_path), "%s/.extracted", dir);

    if (!path_exists(stamp_path) || !path_exists(server_path) || !path_exists(loader_path)) {
        char cmd[1200];
        snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", dir);
        if (system(cmd) != 0) {
            die("failed to create runtime directory");
        }
        write_blob(server_path, _binary_server_bin_start, _binary_server_bin_end, 0755);
        write_blob(loader_path, _binary_loader_bin_start, _binary_loader_bin_end, 0644);
        FILE * st = fopen(stamp_path, "w");
        if (st != NULL) {
            fputs(OO_PAYLOAD_ID, st);
            fclose(st);
        }
    }

    // 4. exec the real server (its RPATH $ORIGIN finds libvulkan.so.1 in dir)
    execv(server_path, argv);
    fprintf(stderr, "0o-engine-gpu: failed to start %s: %s\n", server_path, strerror(errno));
    return 1;
}
