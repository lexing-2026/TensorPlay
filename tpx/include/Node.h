#pragma once
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>
#include <functional>
#include <typeinfo>
#include <string>
#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
#include <cxxabi.h>
#endif
#include "Macros.h"
#include "Edge.h"
#include "Tensor.h"
#include "AnomalyMode.h"

namespace tensorplay {
namespace tpx {

using Tensor = tensorplay::Tensor;
using variable_list = std::vector<Tensor>;
using edge_list = std::vector<Edge>;

// nodes the gradients arriving from consumers correspond to the node's
// forward OUTPUTS, so their zero-fill metadata is captured at output-attach
// time (PyNode::attach_outputs) rather than derived from next_edges.
struct OutputSlotMeta {
    std::vector<int64_t> shape;
    DType dtype{DType::Undefined};
    DeviceType device_type = DeviceType::CPU;
    int64_t device_index = -1;
    bool valid = false;
};

// Thread-local monotonically increasing sequence number, assigned at Node
inline uint64_t get_and_increment_sequence_nr() {
    static thread_local uint64_t counter = 0;
    return counter++;
}

#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
// backward nodes as e.g. "MulBackward0", never namespace-qualified).
inline std::string demangle_node_name(const char* mangled);
#endif

class TENSORPLAY_API Node : public std::enable_shared_from_this<Node> {
public:
    // gradients before apply(), post-hooks may rewrite the outputs after.
    using PreHookFn = std::function<variable_list(variable_list&&)>;
    using PostHookFn = std::function<variable_list(const variable_list&, variable_list&&)>;

    Node() : sequence_nr_(get_and_increment_sequence_nr()) { init_anomaly_metadata(); }
    explicit Node(uint64_t sequence_nr) : sequence_nr_(sequence_nr) { init_anomaly_metadata(); }

    // undefined input gradients through as-is instead of zero-filling them
    // from the edge's recorded InputMetadata.
    bool materialize_grads() const { return materialize_grads_; }
    void set_materialize_grads(bool v) { materialize_grads_ = v; }

    // view wrappers / tpx::as_strided so in-place ops can reject mutations
    // of views of leaf variables (check_inplace, VariableTypeUtils.h).
    bool is_view_fn() const { return is_view_fn_; }
    void set_view_fn(bool v) { is_view_fn_ = v; }

    // views returned by multi-output ops (unbind/split/chunk) can never be
    // modified in-place; check_inplace reports them with forward_op_name().
    bool is_multi_output_view() const { return multi_output_view_; }
    void set_multi_output_view(bool v) { multi_output_view_ = v; }
    const std::string& forward_op_name() const { return forward_op_name_; }
    void set_forward_op_name(std::string n) { forward_op_name_ = std::move(n); }

    // Backward-input (output-slot) metadata, filled by custom-function nodes
    // at attach time; empty for generated derivative nodes.
    const std::vector<OutputSlotMeta>& output_metas() const { return output_metas_; }
    std::vector<OutputSlotMeta>& output_metas() { return output_metas_; }

    virtual variable_list apply(variable_list&& inputs) = 0;

    // anomaly-mode error messages.
    virtual std::string name() const {
#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)
        return demangle_node_name(typeid(*this).name());
#else
        std::string full = typeid(*this).name();
        for (const char* prefix : {"struct ", "class "}) {
            if (full.rfind(prefix, 0) == 0) {
                full.erase(0, std::char_traits<char>::length(prefix));
                break;
            }
        }
        const auto pos = full.rfind("::");
        return pos == std::string::npos ? full : full.substr(pos + 2);
#endif
    }

    void add_next_edge(Edge edge) {
        update_topological_nr(edge);
        next_edges_.push_back(std::move(edge));
    }

    void add_next_edge_list(std::vector<Edge> edges) {
        for (const Edge& edge : edges) {
            update_topological_nr(edge);
        }
        next_edges_.insert(next_edges_.end(), std::make_move_iterator(edges.begin()), std::make_move_iterator(edges.end()));
    }

    const std::vector<Edge>& next_edges() const { return next_edges_; }

    // Whether the gradient for forward input `i` is wanted by the backward
    // pass running this node: its edge leads somewhere and, when grad() asked
    // for only some inputs, what lies behind the edge is on the way to one of
    // them.  A formula is evaluated only for the inputs this answers yes for,
    // so an input nobody asked about never reaches a formula that would
    // refuse it.
    bool should_compute_output(size_t i) const;

    // The stream this node consumes its inputs on: the recorded stream of
    // the first input edge that carries one, preferring an accelerator
    // device when present.  The engine switches the evaluating worker to this
    // stream so kernels read gradients produced on the caller's stream.
    std::optional<Stream> stream() const {
        std::optional<Stream> first;
        for (const auto& edge : next_edges_) {
            if (!edge.stream.has_value()) continue;
            const auto& s = *edge.stream;
            if (s.device_type() == DeviceType::CUDA ||
                s.device_type() == DeviceType::Vulkan) {
                return s;
            }
            if (!first.has_value()) {
                first = s;
            }
        }
        return first;
    }

    // Number of gradient inputs this node expects, indexed by input_nr.
    virtual size_t num_inputs() const { return next_edges_.size(); }

    // Virtual so generated/hand-written nodes can also free the forward
    // tensors they saved (SavedVariable::reset_data) when the graph is
    // not kept.  The edges stay: a second pass over a graph that saved
    // nothing still reaches its leaves, and one that saved something fails
    // when it unpacks.
    virtual void release_variables() {}

    uint64_t sequence_nr() const { return sequence_nr_; }
    void set_sequence_nr(uint64_t nr) { sequence_nr_ = nr; }

    uint64_t topological_nr() const { return topological_nr_; }

    // Hook registration (thread-safe enough for graph-construction time; the
    // engine reads them during backward while the graph is immutable).
    void add_pre_hook(PreHookFn hook) { pre_hooks_.push_back(std::move(hook)); }
    void add_post_hook(PostHookFn hook) { post_hooks_.push_back(std::move(hook)); }
    // Hooks a tensor registered on the gradient this node receives; the
    // engine runs them before the node's own pre-hooks.  A leaf's
    // accumulator answers with the leaf's own hook list.
    virtual std::vector<PreHookFn>& tensor_pre_hooks() { return tensor_pre_hooks_; }
    void add_tensor_pre_hook(PreHookFn hook) {
        tensor_pre_hooks().push_back(std::move(hook));
    }
    const std::vector<PreHookFn>& pre_hooks() const { return pre_hooks_; }
    // One hook per output slot whose tensor retains its gradient
    // (retain_grad); the engine runs them after the tensor hooks, so the
    // retained gradient is the one those hooks hand on, and before the
    // node's own pre-hooks.
    std::unordered_map<uint32_t, PreHookFn>& retains_grad_hooks() { return retains_grad_hooks_; }
    const std::vector<PostHookFn>& post_hooks() const { return post_hooks_; }

    // Python objects behind the hooks, owned by the bindings layer.  Opaque
    // here: the engine only runs the closures.  The slot exists so the node's
    // Python wrapper can report those objects to the collector, which is what
    // makes a hook that captured its own node collectable.
    const std::shared_ptr<void>& py_hook_state() const { return py_hook_state_; }
    void set_py_hook_state(std::shared_ptr<void> state) {
        py_hook_state_ = std::move(state);
    }

    // Debug metadata for anomaly mode, created lazily on first access.
    AnomalyMetadata* anomaly_metadata() {
        if (!anomaly_metadata_) {
            anomaly_metadata_ = std::make_unique<AnomalyMetadata>();
        }
        return anomaly_metadata_.get();
    }

private:
    // capture where (in which stack) this node was created and record the
    // node being evaluated (if any) as its parent.
    void init_anomaly_metadata() {
        if (AnomalyMode::is_enabled()) {
            anomaly_metadata()->store_stack();
            if (auto parent = get_current_evaluating_node()) {
                anomaly_metadata()->assign_parent(parent);
            }
        }
    }

    void update_topological_nr(const Edge& edge) {
        if (!edge.is_valid()) return;
        auto topo_nr = edge.function->topological_nr();
        if (topological_nr_ <= topo_nr) {
            topological_nr_ = topo_nr + 1;
        }
    }

protected:
    std::vector<Edge> next_edges_;
    uint64_t sequence_nr_ = 0;
    bool materialize_grads_ = true;
    bool is_view_fn_ = false;
    bool multi_output_view_ = false;
    std::string forward_op_name_;
    std::vector<OutputSlotMeta> output_metas_;
    uint64_t topological_nr_ = 0;

private:
    std::vector<PreHookFn> tensor_pre_hooks_;
    std::vector<PreHookFn> pre_hooks_;
    std::unordered_map<uint32_t, PreHookFn> retains_grad_hooks_;
    std::vector<PostHookFn> post_hooks_;
    std::shared_ptr<void> py_hook_state_;
    std::unique_ptr<AnomalyMetadata> anomaly_metadata_ = nullptr;
};

#if defined(__GNUG__) && !defined(TP_NO_CXA_DEMANGLE)

inline std::string demangle_node_name(const char* mangled) {
    int status = 0;
    char* demangled = ::abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    if (status != 0 || !demangled) return mangled;
    std::string full(demangled);
    free(demangled);
    // Keep only the unqualified class name.
    auto pos = full.rfind("::");
    return pos == std::string::npos ? full : full.substr(pos + 2);
}
#endif

} // namespace tpx
} // namespace tensorplay
