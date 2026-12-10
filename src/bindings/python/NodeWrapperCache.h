#pragma once

#include <Python.h>

#include <memory>

namespace tensorplay::tpx {
class Node;
}

// One Python wrapper per graph node, as long as anything in Python refers to
// it.  The cache holds a borrowed pointer only: the wrapper's lifetime is the
// reference count the interpreter gives it, and its deallocator empties the
// entry, so no cycle through the cache can keep a finished wrapper alive.
//
// Returns a new (owned) reference.
PyObject* node_wrapper_cached(const std::shared_ptr<tensorplay::tpx::Node>& node);

// Drop the association recorded for the node this wrapper wraps.  Called from
// the wrapper's deallocator before the C++ holder is released, while the node
// address is still valid.
void node_wrapper_forget(PyObject* self);

// Report the Python references held by a node whose only native ownership
// path goes through the traversing Python object.
int visit_node_python_references(
    const tensorplay::tpx::Node& node, visitproc visit, void* arg);
