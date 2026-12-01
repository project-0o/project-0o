# Generate a C++ source file containing the Python converter. OO_HF_GGUF_SOURCE
# is the repository root and OO_HF_GGUF_OUTPUT is the generated .cpp path.
file(GLOB_RECURSE oo_hf_gguf_sources CONFIGURE_DEPENDS
    RELATIVE "${OO_HF_GGUF_SOURCE}"
    "${OO_HF_GGUF_SOURCE}/conversion/*.py"
    "${OO_HF_GGUF_SOURCE}/gguf-py/*.py"
)
list(APPEND oo_hf_gguf_sources
    convert_hf_to_gguf.py
    tools/server/hf_gguf_bootstrap.py
    tools/server/hf_gguf_runner.py
)

file(WRITE "${OO_HF_GGUF_OUTPUT}"
    "#include \"hf-gguf-files.h\"\n\n"
    "const oo_hf_gguf_embedded_file oo_hf_gguf_embedded_files[] = {\n"
)
foreach(oo_hf_gguf_path IN LISTS oo_hf_gguf_sources)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${OO_HF_GGUF_SOURCE}/${oo_hf_gguf_path}"
    )
    file(READ "${OO_HF_GGUF_SOURCE}/${oo_hf_gguf_path}" oo_hf_gguf_contents)
    string(FIND "${oo_hf_gguf_contents}" ")OO_HF_GGUF_EMBED\"" oo_hf_gguf_delimiter_pos)
    if(NOT oo_hf_gguf_delimiter_pos EQUAL -1)
        message(FATAL_ERROR "Embedded converter delimiter found in ${oo_hf_gguf_path}")
    endif()
    file(APPEND "${OO_HF_GGUF_OUTPUT}"
        "    { \"${oo_hf_gguf_path}\", R\"OO_HF_GGUF_EMBED(${oo_hf_gguf_contents})OO_HF_GGUF_EMBED\" },\n"
    )
endforeach()
file(APPEND "${OO_HF_GGUF_OUTPUT}"
    "};\n\n"
    "const size_t oo_hf_gguf_embedded_files_count = sizeof(oo_hf_gguf_embedded_files) / sizeof(oo_hf_gguf_embedded_files[0]);\n"
)
