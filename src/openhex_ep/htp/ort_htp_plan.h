#pragma once
#include <memory>

#include "openhex_ep/htp/htp_executor.h"

namespace onnxruntime {
class GraphViewer;
class Node;
}  // namespace onnxruntime

namespace openhex {

// True when this node can be executed by the OpenHex HTP kernel set (float output, static shape).
bool IsOrtHtpNodeSupported(const onnxruntime::Node& node);

// True when this node can be executed with a runtime-built plan (dynamic/symbolic shapes allowed).
bool IsOrtHtpNodeSupportedDynamic(const onnxruntime::GraphViewer& graph,
                                  const onnxruntime::Node& node);

// Build a self-contained HTP execution plan for a fused node / filtered graph.
std::shared_ptr<HtpGraphPlan> BuildOrtHtpPlan(const onnxruntime::GraphViewer& graph,
                                              const onnxruntime::Node& fused_node);

// Build a shape-independent template for graphs with dynamic shapes.
std::shared_ptr<HtpGraphTemplate> BuildOrtHtpTemplate(const onnxruntime::GraphViewer& graph,
                                                       const onnxruntime::Node& fused_node);

}  // namespace openhex
