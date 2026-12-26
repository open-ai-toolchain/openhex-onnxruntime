#!/usr/bin/env python3
"""Idempotently integrate the OpenHex EP into an ONNX Runtime v1.20.x source tree.

Only structural hooks are added; no QNN headers, libraries, or build flags are used.
"""
import argparse
import shutil
import sys
from pathlib import Path

MARKER = "# OpenHex ONNX Runtime integration (direct Hexagon NPU, no QNN dependency)"
MARKER_CPP = "// OpenHex ONNX Runtime integration (direct Hexagon NPU, no QNN dependency)"


def insert_once(text: str, anchor: str, addition: str) -> str:
    if addition.strip() in text:
        return text
    if anchor not in text:
        raise RuntimeError(f"Anchor not found:\n{anchor}")
    return text.replace(anchor, anchor + addition, 1)


def patch_file(path: Path, replacements: list[tuple[str, str]]) -> None:
    text = path.read_text()
    orig = text
    for anchor, addition in replacements:
        text = insert_once(text, anchor, addition)
    if text != orig:
        path.write_text(text)
        print(f"patched  {path}")
    else:
        print(f"unchanged {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ort-src", required=True, help="Path to ONNX Runtime source root")
    ap.add_argument("--openhex-root", required=True, help="Path to OpenHex project root")
    args = ap.parse_args()

    ort = Path(args.openhex_root)
    src = Path(args.ort_src).resolve()
    if not (src / "cmake" / "CMakeLists.txt").exists():
        raise RuntimeError(f"Not an ORT source tree: {src}")

    # 1. Copy OpenHex EP sources + ORT glue into ORT's provider directory.
    dst = src / "onnxruntime" / "core" / "providers" / "openhex"
    shutil.copytree(ort / "src" / "openhex_ep", dst / "openhex_ep", dirs_exist_ok=True)
    # Direct HTP FastRPC interface: shared op descriptor + generated client stub/header.
    htp_dst = dst / "openhex_ep" / "htp"
    htp_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ort / "htp" / "openhex_htp_common.h", htp_dst / "openhex_htp_common.h")
    shutil.copy2(ort / "htp" / "generated" / "openhex_htp.h", htp_dst / "openhex_htp.h")
    shutil.copy2(ort / "htp" / "generated" / "openhex_htp_stub.c", htp_dst / "openhex_htp_stub.c")
    shutil.copytree(ort / "ort_integration" / "core" / "providers" / "openhex",
                    dst, dirs_exist_ok=True)
    shutil.copy2(ort / "ort_integration" / "cmake" / "onnxruntime_providers_openhex.cmake",
                 src / "cmake" / "onnxruntime_providers_openhex.cmake")
    print(f"copied   OpenHex EP -> {dst}")

    # 2. CMake option + compile flags.
    patch_file(src / "cmake" / "CMakeLists.txt", [
        ('option(onnxruntime_USE_QNN "Build with QNN support" OFF)',
         '\n' + MARKER + '\noption(onnxruntime_USE_OPENHEX "Build with OpenHex (direct Hexagon NPU) support" OFF)\n'),
        ('if (onnxruntime_USE_QNN)\n    list(APPEND ORT_PROVIDER_FLAGS -DUSE_QNN=1)',
         '\n' + MARKER + '\nif (onnxruntime_USE_OPENHEX)\n'
         '    list(APPEND ORT_PROVIDER_FLAGS -DUSE_OPENHEX=1 -DOPENHEX_WITH_ORT_INTERNAL=1)\n'
         '    list(APPEND ORT_PROVIDER_CMAKE_FLAGS -Donnxruntime_USE_OPENHEX=1)\n'
         '    list(APPEND ONNXRUNTIME_PROVIDER_NAMES openhex)\n'
         'endif()\n'),
    ])

    # 3. Provider library + include.
    patch_file(src / "cmake" / "onnxruntime_providers.cmake", [
        ('if(onnxruntime_USE_QNN)\n  set(PROVIDERS_QNN onnxruntime_providers_qnn)\nendif()',
         '\n' + MARKER + '\nif(onnxruntime_USE_OPENHEX)\n'
         '  set(PROVIDERS_OPENHEX onnxruntime_providers_openhex)\nendif()\n'),
        ('if (onnxruntime_USE_QNN)\n  include(onnxruntime_providers_qnn.cmake)\nendif()',
         '\n' + MARKER + '\nif (onnxruntime_USE_OPENHEX)\n'
         '  include(onnxruntime_providers_openhex.cmake)\nendif()\n'),
    ])

    # 4. Link into runtime libraries.
    for rel, anchor in [
        ("cmake/onnxruntime.cmake", "  ${PROVIDERS_QNN}"),
        ("cmake/onnxruntime_unittests.cmake", "    ${PROVIDERS_QNN}"),
        ("cmake/onnxruntime_python.cmake", "    ${PROVIDERS_QNN}"),
    ]:
        p = src / rel
        if p.exists() and anchor in p.read_text():
            patch_file(p, [(anchor, '\n' + MARKER + '\n' + anchor.replace("QNN", "OPENHEX"))])

    # 5. Provider type constant + availability reporting.
    patch_file(src / "include" / "onnxruntime" / "core" / "graph" / "constants.h", [
        ('constexpr const char* kQnnExecutionProvider = "QNNExecutionProvider";',
         '\n' + MARKER_CPP + '\nconstexpr const char* kOpenHexExecutionProvider = "OpenHexExecutionProvider";'),
    ])
    # OpenHex tensors live in host-visible (rpcmem-mapped) memory and are copied by the
    # provider, so ORT must treat the EP as CPU-based and not insert device Memcpy nodes.
    patch_file(src / "onnxruntime" / "core" / "framework" / "utils.cc", [
        ('         provider_type == onnxruntime::kQnnExecutionProvider ||',
         '\n' + MARKER_CPP + '\n         provider_type == onnxruntime::kOpenHexExecutionProvider ||'),
    ])
    patch_file(src / "onnxruntime" / "core" / "providers" / "get_execution_providers.cc", [
        ('        {\n            kQnnExecutionProvider,\n#ifdef USE_QNN\n            true,\n#else\n            false,\n#endif\n        },',
         '\n' + MARKER_CPP + '\n        {\n            kOpenHexExecutionProvider,\n'
         '#ifdef USE_OPENHEX\n            true,\n#else\n            false,\n#endif\n        },'),
    ])

    # 6. Factory creator declaration + C API registration.
    patch_file(src / "onnxruntime" / "core" / "providers" / "provider_factory_creators.h", [
        ('#if defined(USE_QNN)\n#include "core/providers/qnn/qnn_provider_factory_creator.h"\n#endif',
         '\n' + MARKER_CPP + '\n#if defined(USE_OPENHEX)\n'
         '#include "core/providers/openhex/openhex_provider_factory_creator.h"\n#endif'),
    ])
    patch_file(src / "onnxruntime" / "core" / "session" / "provider_registration.cc", [
        ('  } else if (strcmp(provider_name, "QNN") == 0) {\n'
         '#if defined(USE_QNN)\n'
         '    options->provider_factories.push_back(QNNProviderFactoryCreator::Create(provider_options, &(options->value)));\n'
         '#else\n'
         '    status = create_not_supported_status();\n'
         '#endif',
         '\n  } else if (strcmp(provider_name, "OpenHex") == 0) {\n'
         + MARKER_CPP + '\n'
         '#if defined(USE_OPENHEX)\n'
         '    options->provider_factories.push_back(OpenHexProviderFactoryCreator::Create(provider_options, &(options->value)));\n'
         '#else\n'
         '    status = create_not_supported_status();\n'
         '#endif'),
    ])
    print("OpenHex EP integration complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
