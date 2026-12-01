#include "hf-gguf.h"

#include "common.h"
#include "hf-gguf-files.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

struct hf_gguf_request {
    std::string repo;
    std::string name;
};

hf_gguf_request parse_hf_gguf_input(std::string input) {
    const size_t suffix = input.find_first_of("?#");
    if (suffix != std::string::npos) {
        input.resize(suffix);
    }
    while (!input.empty() && input.back() == '/') {
        input.pop_back();
    }

    const std::string https_prefix = "https://huggingface.co/";
    const std::string http_prefix  = "http://huggingface.co/";
    if (input.rfind(https_prefix, 0) == 0) {
        input.erase(0, https_prefix.size());
    } else if (input.rfind(http_prefix, 0) == 0) {
        input.erase(0, http_prefix.size());
    } else if (input.find("://") != std::string::npos) {
        throw std::invalid_argument("expected a Hugging Face URL or an org/model repository name");
    }

    const size_t tree = input.find("/tree/");
    if (tree != std::string::npos) {
        input.resize(tree);
    }
    while (!input.empty() && input.back() == '/') {
        input.pop_back();
    }

    std::vector<std::string> parts;
    size_t begin = 0;
    while (begin <= input.size()) {
        const size_t end = input.find('/', begin);
        parts.push_back(input.substr(begin, end == std::string::npos ? end : end - begin));
        if (end == std::string::npos) {
            break;
        }
        begin = end + 1;
    }
    const auto valid_part = [](const std::string & part) {
        return !part.empty() && part != "." && part != ".." &&
               std::all_of(part.begin(), part.end(), [](unsigned char c) {
                   return std::isalnum(c) || c == '-' || c == '_' || c == '.';
               });
    };
    if (parts.size() != 2 || !valid_part(parts[0]) || !valid_part(parts[1])) {
        throw std::invalid_argument("expected org/model or https://huggingface.co/org/model");
    }
    return {input, parts[1]};
}

#ifndef _WIN32
int run_process(const std::vector<std::string> & args) {
    if (args.empty()) {
        return -1;
    }
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const std::string & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
    }
    argv.push_back(nullptr);

    const pid_t pid = fork();
    if (pid < 0) {
        throw std::runtime_error(std::string("fork failed: ") + std::strerror(errno));
    }
    if (pid == 0) {
        execvp(argv[0], argv.data());
        fprintf(stderr, "hf-gguf: failed to execute %s: %s\n", argv[0], std::strerror(errno));
        _exit(127);
    }

    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) {
        throw std::runtime_error(std::string("waitpid failed: ") + std::strerror(errno));
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 1;
}
#endif

void write_embedded_file(const fs::path & destination, const char * contents) {
    if (fs::exists(destination)) {
        std::ifstream current(destination, std::ios::binary | std::ios::ate);
        const std::streamoff size = current.tellg();
        if (current && size >= 0 && static_cast<size_t>(size) == std::strlen(contents)) {
            std::string existing(static_cast<size_t>(size), '\0');
            current.seekg(0);
            current.read(existing.data(), size);
            if (current && existing == contents) {
                return;
            }
        }
    }

    fs::create_directories(destination.parent_path());
    const fs::path temporary = destination.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << contents;
        if (!output) {
            throw std::runtime_error("failed to write " + temporary.string());
        }
    }
    std::error_code ec;
    fs::rename(temporary, destination, ec);
    if (ec) {
        fs::remove(temporary);
        throw std::runtime_error("failed to install " + destination.string() + ": " + ec.message());
    }
}

} // namespace

int server_run_hf_gguf(const std::string & input, const std::string & hf_token, bool q8) {
#ifdef _WIN32
    (void) input;
    (void) hf_token;
    (void) q8;
    LOG_ERR("hf-gguf: this conversion helper currently requires Linux or macOS\n");
    return 1;
#else
    fs::path intermediate;
    fs::path quantized;
    try {
        const hf_gguf_request request = parse_hf_gguf_input(input);
        // 0o: --hf-gguf-8bit writes Q8_0 instead of Q4_K_M
        const std::string quant = q8 ? "Q8_0" : "Q4_K_M";
        const fs::path output = fs::current_path() / (request.name + "-" + quant + ".gguf");
        if (fs::exists(output)) {
            LOG_INF("hf-gguf: %s already exists; nothing to do\n", output.c_str());
            return 0;
        }

        fs::path root;
        if (const char * workspace = std::getenv("OO_WORKSPACE"); workspace && *workspace) {
            root = fs::path(workspace) / "hf-gguf";
        } else if (const char * xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
            root = fs::path(xdg) / "0o" / "hf-gguf";
        } else if (const char * home = std::getenv("HOME"); home && *home) {
            root = fs::path(home) / ".cache" / "0o" / "hf-gguf";
        } else {
            root = fs::path(fs_get_cache_directory()) / "0o" / "hf-gguf";
        }
        const fs::path converter = root / "converter";
        for (size_t i = 0; i < oo_hf_gguf_embedded_files_count; ++i) {
            const auto & file = oo_hf_gguf_embedded_files[i];
            write_embedded_file(converter / file.path, file.contents);
        }

        const char * python_env = std::getenv("OO_HF_GGUF_PYTHON");
        const std::string python = python_env && *python_env ? python_env : "python3";
        const fs::path venv = root / "venv";
        fs::create_directories(root);
        if (run_process({python, "-m", "venv", "--system-site-packages", venv.string()}) != 0) {
            throw std::runtime_error("failed to create the isolated Python environment; install python3-venv and retry");
        }
        const fs::path venv_python = venv / "bin" / "python3";
        if (!hf_token.empty()) {
            setenv("HF_TOKEN", hf_token.c_str(), 1);
        }
        setenv("PYTHONNOUSERSITE", "1", 1);
        if (run_process({venv_python.string(), (converter / "tools/server/hf_gguf_bootstrap.py").string()}) != 0) {
            throw std::runtime_error("failed to prepare the Python conversion dependencies");
        }

        const std::string unique = std::to_string(static_cast<long long>(getpid()));
        intermediate = fs::current_path() / ("." + request.name + "-" + unique + "-F16.tmp.gguf");
        quantized    = fs::current_path() / ("." + request.name + "-" + unique + "-" + quant + ".tmp.gguf");
        LOG_INF("hf-gguf: converting %s from Hugging Face\n", request.repo.c_str());
        if (run_process({venv_python.string(),
                         (converter / "tools/server/hf_gguf_runner.py").string(),
                         request.repo,
                         converter.string(),
                         intermediate.string()}) != 0) {
            throw std::runtime_error("Hugging Face download or GGUF conversion failed");
        }

        llama_model_quantize_params params = llama_model_quantize_default_params();
        params.ftype = q8 ? LLAMA_FTYPE_MOSTLY_Q8_0 : LLAMA_FTYPE_MOSTLY_Q4_K_M;
        params.nthread = std::max(1u, std::thread::hardware_concurrency());
        LOG_INF("hf-gguf: quantizing to %s\n", output.c_str());
        llama_backend_init();
        const uint32_t result = llama_model_quantize(intermediate.c_str(), quantized.c_str(), &params);
        llama_backend_free();
        if (result != 0) {
            throw std::runtime_error(quant + " quantization failed");
        }

        fs::rename(quantized, output);
        fs::remove(intermediate);
        LOG_INF("hf-gguf: created %s\n", output.c_str());
        return 0;
    } catch (const std::exception & e) {
        LOG_ERR("hf-gguf: %s\n", e.what());
        std::error_code ec;
        if (!intermediate.empty()) {
            fs::remove(intermediate, ec);
        }
        if (!quantized.empty()) {
            fs::remove(quantized, ec);
        }
        return 1;
    }
#endif
}
