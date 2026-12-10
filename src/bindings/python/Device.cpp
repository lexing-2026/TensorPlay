#include "python_bindings.h"
#include "tensorplay/ops/Config.h"
#include "Context.h"
#include "Device.h" // For Device class and cuda namespace declarations
#include "MemoryHistory.h"
#include "MemorySnapshot.h"
#include "PrivateUse1Hooks.h"
#include "cpu/vec/intrinsics.h"

#include <cstdint>
#include <optional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef USE_VULKAN
#include "VulkanMemory.h"
#include "VulkanRuntime.h"
#endif

#ifdef USE_CUDA
#include "CUDAMemPool.h"
#include "CUDARuntime.h"
#include "CUDAGenerator.h"
#include <cuda_runtime.h>

// What a device is asked about is not a fixed list of five numbers.  A tile
// kernel is bounded by the registers a thread has and by the shared memory a
// block may ask for; a persistent launch is capped by how many
// multiprocessors there are; a group of tiles is chosen so that programs
// running together share an operand, which depends on the second-level cache.
// Every consumer that needs one of those and cannot read it has to invent a
// number, and an invented number is how a constraint stops constraining
// anything.  So the figures are read once, here, and every consumer reads the
// same ones.
struct CudaDeviceProperties {
    std::string name;
    int major;
    int minor;
    size_t total_memory;
    int multi_processor_count;
    int warp_size;
    int max_threads_per_multi_processor;
    int max_threads_per_block;
    int regs_per_multiprocessor;
    int shared_memory_per_block;
    int shared_memory_per_block_optin;
    int shared_memory_per_multiprocessor;
    int memory_bus_width;
    int memory_clock_rate;
    int clock_rate;
    size_t L2_cache_size;
};

// The runtime query behind these figures costs more than a kernel launch, and
// codegen asks for them per kernel it colors.  A device's figures never change
// while the process runs, so each device is queried once and the answer is
// handed out afterwards.
static const CudaDeviceProperties& cached_device_properties(int device) {
    static std::mutex cache_mutex;
    static std::vector<std::optional<CudaDeviceProperties>> cache(16);
    std::lock_guard<std::mutex> guard(cache_mutex);
    if (device < 0 || device >= static_cast<int>(cache.size())) {
        throw std::runtime_error("Invalid device id");
    }
    std::optional<CudaDeviceProperties>& slot = cache[device];
    if (!slot) {
        cudaDeviceProp prop;
        cudaError_t err = cudaGetDeviceProperties(&prop, device);
        if (err != cudaSuccess) {
            throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(err)));
        }
        CudaDeviceProperties p;
        p.name = prop.name;
        p.major = prop.major;
        p.minor = prop.minor;
        p.total_memory = prop.totalGlobalMem;
        p.multi_processor_count = prop.multiProcessorCount;
        p.warp_size = prop.warpSize;
        p.max_threads_per_multi_processor = prop.maxThreadsPerMultiProcessor;
        p.max_threads_per_block = prop.maxThreadsPerBlock;
        p.regs_per_multiprocessor = prop.regsPerMultiprocessor;
        p.shared_memory_per_block = prop.sharedMemPerBlock;
        p.shared_memory_per_block_optin = prop.sharedMemPerBlockOptin;
        p.shared_memory_per_multiprocessor = prop.sharedMemPerMultiprocessor;
        p.memory_bus_width = prop.memoryBusWidth;
        // Clock fields moved out of cudaDeviceProp in CUDA 12; read them
        // through the device attribute interface instead.
        int memory_clock_khz = 0;
        int clock_khz = 0;
        cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device);
        cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
        p.memory_clock_rate = memory_clock_khz * 1000;
        p.clock_rate = clock_khz * 1000;
        p.L2_cache_size = prop.l2CacheSize;
        slot = std::move(p);
    }
    return *slot;
}
#endif

#ifdef USE_MPS
#include "backend/mps/MPSAllocator.h"
#include "backend/mps/MPSCapture.h"
#include "backend/mps/MPSDevice.h"
#include "backend/mps/MPSEvent.h"
#include "backend/mps/MPSRuntime.h"
#include "backend/mps/MPSShaderCompiler.h"
#include "backend/mps/MPSStream.h"
#endif

namespace {

// A named out-of-tree backend with device hooks is the process's
// accelerator, ahead of any in-tree one: installing such a backend is how a
// process says which device it runs on.
bool privateuse1_is_accelerator() {
    return tensorplay::is_privateuse1_backend_registered() &&
           tensorplay::is_privateuse1_hooks_registered();
}

// Plain frames for a snapshot entry.  Both the allocator snapshot and the
// history recorder expose the same {file, func, line} shape.
template <typename FrameT>
py::list memory_frames_to_list(const std::vector<FrameT>& frames) {
    py::list out;
    for (const auto& frame : frames) {
        py::dict f;
        f["filename"] = frame.file;
        f["line"] = frame.line;
        f["name"] = frame.func;
        out.append(f);
    }
    return out;
}

py::dict memory_segment_to_dict(
    const tensorplay::cuda::MemorySegmentSnapshot& segment,
    bool include_frames) {
    py::dict out;
    out["device"] = segment.device;
    out["address"] =
        static_cast<int64_t>(reinterpret_cast<uintptr_t>(segment.address));
    out["total_size"] = segment.total_size;
    out["allocated_size"] = segment.allocated_size;
    out["active_size"] = segment.active_size;
    out["requested_size"] = segment.requested_size;
    out["stream"] = segment.stream;
    out["segment_type"] = segment.is_large ? "large" : "small";
    out["segment_pool_id"] = py::make_tuple(segment.pool_id, segment.device);
    out["is_expandable"] = segment.is_expandable;
    out["frames"] = py::list();
    py::list blocks;
    for (const auto& block : segment.blocks) {
        py::dict b;
        b["address"] =
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(block.address));
        b["size"] = block.size;
        b["requested_size"] = block.requested_size;
        b["state"] = block.allocated
                         ? "active_allocated"
                         : (block.active ? "active_pending_free" : "inactive");
        b["frames"] = include_frames ? memory_frames_to_list(block.frames)
                                     : py::list();
        blocks.append(b);
    }
    out["blocks"] = blocks;
    return out;
}

py::dict memory_trace_to_dict(
    const tensorplay::cuda::memhist::TraceEntry& entry) {
    py::dict out;
    out["action"] = tensorplay::cuda::memhist::action_name(entry.action);
    if (entry.action == tensorplay::cuda::memhist::Action::Oom) {
        out["device_free"] = static_cast<int64_t>(entry.device_free);
    } else {
        out["addr"] =
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(entry.addr));
    }
    out["size"] = static_cast<int64_t>(entry.size);
    out["stream"] = entry.stream;
    out["device"] = entry.device;
    out["time_us"] = entry.time_us;
    out["frames"] = memory_frames_to_list(
        tensorplay::cuda::memhist::frames(entry.stack));
    out["user_metadata"] = entry.user_metadata;
    out["pool_id"] = py::make_tuple(static_cast<int64_t>(entry.pool_id),
                                    entry.device);
    out["compile_context"] = py::list();
    return out;
}

} // namespace

void init_device(py::module_& m) {
    py::enum_<DeviceType>(m, "DeviceType")
        .value("CPU", DeviceType::CPU)
        .value("CUDA", DeviceType::CUDA)
        .value("HIP", DeviceType::HIP)
        .value("MPS", DeviceType::MPS)
        .value("MTIA", DeviceType::MTIA)
        .value("XPU", DeviceType::XPU)
        .value("HPU", DeviceType::HPU)
        .value("PrivateUse1", DeviceType::PrivateUse1)
        .value("Vulkan", DeviceType::Vulkan)
        .value("META", DeviceType::Meta)
        .value("Unknown", DeviceType::Unknown);

    py::class_<Device>(m, "Device")
        // One raw-args __init__ instead of typed pybind overloads: a bad
        // argument raises a one-line error naming the accepted forms, instead
        // of an aggregate dump of constructor signatures.
        .def("__init__", [](Device& self, py::args args, py::kwargs kwargs) {
            if (kwargs.size() > 0) {
                throw std::invalid_argument(
                    "device() got unexpected keyword arguments");
            }
            std::string spelling;
            if (args.size() == 1) {
                py::object spec = args[0];
                if (py::isinstance<Device>(spec)) {
                    spelling = spec.cast<const Device&>().toString();
                } else if (py::isinstance<py::tuple>(spec)
                           || py::isinstance<py::list>(spec)) {
                    if (py::len(spec) != 2) {
                        throw std::invalid_argument(
                            "device(): (type, index) pair must have 2 "
                            "elements");
                    }
                    const py::sequence pair = spec.cast<py::sequence>();
                    if (!PyUnicode_Check(pair[0].ptr())
                        || !PyIndex_Check(pair[1].ptr())) {
                        throw std::invalid_argument(
                            "device(): (type, index) pair must be a str and "
                            "an integer");
                    }
                    spelling = pair[0].cast<std::string>() + ":"
                               + std::to_string(pair[1].cast<int64_t>());
                } else if (py::isinstance<DeviceType>(spec)) {
                    new (&self) Device(spec.cast<DeviceType>(), -1);
                    return;
                } else if (PyUnicode_Check(spec.ptr())) {
                    spelling = spec.cast<std::string>();
                } else {
                    throw std::invalid_argument(
                        "device() expects a str, Device, DeviceType, or (type, "
                        "index) pair, not "
                        + std::string(Py_TYPE(spec.ptr())->tp_name));
                }
            } else if (args.size() == 2) {
                if (py::isinstance<DeviceType>(args[0])
                    && PyIndex_Check(args[1].ptr())) {
                    new (&self) Device(args[0].cast<DeviceType>(),
                                       args[1].cast<int64_t>());
                    return;
                }
                if (!PyUnicode_Check(args[0].ptr())
                    || !PyIndex_Check(args[1].ptr())) {
                    throw std::invalid_argument(
                        "device() expects a device type spelling and an "
                        "integer index");
                }
                spelling = args[0].cast<std::string>() + ":"
                           + std::to_string(args[1].cast<int64_t>());
            } else {
                throw std::invalid_argument(
                    "device() takes a str, a Device, a (type, index) pair, or "
                    "a type and index");
            }
            new (&self) Device(spelling);
        })
        .def_property_readonly("type", [](const Device& d) {
            return tensorplay::device_type_name(d.type());
        })
        .def_property_readonly("index", &Device::index)
        .def("is_cpu", &Device::is_cpu)
        .def("is_cuda", &Device::is_cuda)
        .def("is_vulkan", &Device::is_vulkan)
        .def("is_meta", &Device::is_meta)
        .def("is_mps", &Device::is_mps)
        .def("is_privateuse1", &Device::is_privateuse1)
        .def("__repr__", &Device::toString)
        .def("__str__", &Device::toString)
        .def(py::self == py::self)
        .def(py::self != py::self)
        // Device is used as a dict key by e.g. the optimizer's
        // _group_tensors_by_device_and_dtype; __eq__ without __hash__ would
        // make it unhashable.
        .def("__hash__", [](const Device& d) {
            return std::hash<std::string>()(d.toString());
        })
        // Picklable (and so copy/deepcopy-able): rebuilt from its spelling,
        // "cpu" or "cuda:1".
        .def("__reduce__", [](const Device& d) {
            return py::make_tuple(py::type::of<Device>(),
                                  py::make_tuple(d.toString()));
        })
        // device object scopes the default device for factory functions, so
        // `with tensorplay.device('cuda'):` allocates on that device.
        .def("__enter__", [](py::object self) {
            tensorplay::globalContext().pushDefaultDevice(self.cast<const Device&>());
            return self;
        })
        .def("__exit__", [](py::object /*self*/, const py::object&, const py::object&, const py::object&) {
            tensorplay::globalContext().popDefaultDevice();
            return py::bool_(false);  // never suppress exceptions
        });

    py::implicitly_convertible<std::string, Device>();
        
    // CUDA submodule
    py::module_ cuda = m.def_submodule("_cuda", "CUDA computation backend");
    
#ifdef USE_CUDA
    py::class_<CudaDeviceProperties>(cuda, "_CudaDeviceProperties")
        .def_readonly("name", &CudaDeviceProperties::name)
        .def_readonly("major", &CudaDeviceProperties::major)
        .def_readonly("minor", &CudaDeviceProperties::minor)
        .def_readonly("total_memory", &CudaDeviceProperties::total_memory)
        .def_readonly("multi_processor_count", &CudaDeviceProperties::multi_processor_count)
        .def_readonly("warp_size", &CudaDeviceProperties::warp_size)
        .def_readonly("max_threads_per_multi_processor", &CudaDeviceProperties::max_threads_per_multi_processor)
        .def_readonly("max_threads_per_block", &CudaDeviceProperties::max_threads_per_block)
        .def_readonly("regs_per_multiprocessor", &CudaDeviceProperties::regs_per_multiprocessor)
        .def_readonly("shared_memory_per_block", &CudaDeviceProperties::shared_memory_per_block)
        .def_readonly("shared_memory_per_block_optin", &CudaDeviceProperties::shared_memory_per_block_optin)
        .def_readonly("shared_memory_per_multiprocessor", &CudaDeviceProperties::shared_memory_per_multiprocessor)
        .def_readonly("memory_bus_width", &CudaDeviceProperties::memory_bus_width)
        .def_readonly("memory_clock_rate", &CudaDeviceProperties::memory_clock_rate)
        .def_readonly("clock_rate", &CudaDeviceProperties::clock_rate)
        .def_readonly("L2_cache_size", &CudaDeviceProperties::L2_cache_size)
        .def("__repr__", [](const CudaDeviceProperties& p) {
            return "_CudaDeviceProperties(name='" + p.name + "', major=" + std::to_string(p.major) + ", minor=" + std::to_string(p.minor) + ", total_memory=" + std::to_string(p.total_memory) + ", multi_processor_count=" + std::to_string(p.multi_processor_count) + ", warp_size=" + std::to_string(p.warp_size) + ", regs_per_multiprocessor=" + std::to_string(p.regs_per_multiprocessor) + ", shared_memory_per_block_optin=" + std::to_string(p.shared_memory_per_block_optin) + ", L2_cache_size=" + std::to_string(p.L2_cache_size) + ")";
        });

    py::class_<tensorplay::cuda::CUDAEvent>(cuda, "_CudaEvent")
        .def(py::init<bool, bool, bool>(),
             "enable_timing"_a = false, "blocking"_a = false,
             "interprocess"_a = false)
        .def("record", [](tensorplay::cuda::CUDAEvent& event,
                           const std::optional<tensorplay::cuda::CUDAStream>& stream) {
            if (stream) event.record(*stream);
            else event.record();
        }, "stream"_a = py::none())
        .def("wait", [](const tensorplay::cuda::CUDAEvent& event,
                         const std::optional<tensorplay::cuda::CUDAStream>& stream) {
            event.block(stream.value_or(tensorplay::cuda::getCurrentCUDAStream()));
        }, "stream"_a = py::none())
        .def("query", &tensorplay::cuda::CUDAEvent::query)
        .def("synchronize", &tensorplay::cuda::CUDAEvent::synchronize,
             py::call_guard<py::gil_scoped_release>())
        .def("elapsed_time", &tensorplay::cuda::CUDAEvent::elapsed_time, "end_event"_a)
        .def_property_readonly("device", [](const tensorplay::cuda::CUDAEvent& event) -> py::object {
            if (event.device_index() < 0) return py::none();
            return py::cast(Device(DeviceType::CUDA, event.device_index()));
        })
        .def_property_readonly("cuda_event", &tensorplay::cuda::CUDAEvent::id)
        .def("__repr__", [](const tensorplay::cuda::CUDAEvent& event) {
            return "<tensorplay.cuda.Event device=" +
                   (event.device_index() < 0 ? std::string("None")
                                             : std::to_string(event.device_index())) + ">";
        });

    py::class_<tensorplay::cuda::CUDAStream>(cuda, "_CudaStream")
        .def(py::init([](int device, int priority) {
            return tensorplay::cuda::getStreamFromPool(priority, device);
        }), "device"_a = -1, "priority"_a = 0)
        .def_property_readonly("device", [](const tensorplay::cuda::CUDAStream& stream) {
            return stream.device();
        })
        .def_property_readonly("device_index", &tensorplay::cuda::CUDAStream::device_index)
        .def_property_readonly("cuda_stream", &tensorplay::cuda::CUDAStream::id)
        .def_property_readonly("priority", &tensorplay::cuda::CUDAStream::priority)
        .def("query", &tensorplay::cuda::CUDAStream::query)
        .def("synchronize", &tensorplay::cuda::CUDAStream::synchronize,
             py::call_guard<py::gil_scoped_release>())
        .def("wait_event", [](const tensorplay::cuda::CUDAStream& stream,
                              const tensorplay::cuda::CUDAEvent& event) {
            event.block(stream);
        }, "event"_a)
        .def("wait_stream", [](const tensorplay::cuda::CUDAStream& stream,
                               const tensorplay::cuda::CUDAStream& other) {
            tensorplay::cuda::CUDAEvent event;
            event.record(other);
            event.block(stream);
        }, "stream"_a)
        .def("record_event", [](const tensorplay::cuda::CUDAStream& stream,
                                std::optional<tensorplay::cuda::CUDAEvent> event) {
            tensorplay::cuda::CUDAEvent result = event.value_or(tensorplay::cuda::CUDAEvent());
            result.record(stream);
            return result;
        }, "event"_a = py::none())
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def("__repr__", [](const tensorplay::cuda::CUDAStream& stream) {
            return "<tensorplay.cuda.Stream device=cuda:" +
                   std::to_string(stream.device_index()) + " cuda_stream=" +
                   std::to_string(stream.id()) + ">";
        });
#endif

#ifdef USE_CUDA
    // The caching allocator reuses a freed block for allocations on its
    // allocation stream; a block whose storage is also used on another
    // stream must be marked so its reuse waits until that stream's
    // recorded work drains.
    cuda.def("record_stream",
             [](Tensor& self, const tensorplay::cuda::CUDAStream& stream) {
                 if (self.device().type() != DeviceType::CUDA) {
                     TP_THROW(RuntimeError,
                              "record_stream: expected a CUDA tensor");
                 }
                 tensorplay::cuda::recordStream(
                     self.impl()->storage().data(), stream);
             },
             "tensor"_a, "stream"_a);
#endif

    cuda.def("get_version", []() {
#ifdef USE_CUDA
        int ver = 0;
        cudaError_t err = cudaRuntimeGetVersion(&ver);
        if (err != cudaSuccess) return 0;
        return ver;
#else
        return 0;
#endif
    });

    cuda.def("get_driver_version", []() {
#ifdef USE_CUDA
        int ver = 0;
        cudaError_t err = cudaDriverGetVersion(&ver);
        if (err != cudaSuccess) return 0;
        return ver;
#else
        return 0;
#endif
    });

    cuda.def("is_available", []() {
#ifdef USE_CUDA
        int count = 0;
        cudaError_t error = cudaGetDeviceCount(&count);
        if (error != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return count > 0;
#else
        return false;
#endif
    });

    cuda.def("device_count", []() {
#ifdef USE_CUDA
        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess) return 0;
        return count;
#else
        return 0;
#endif
    });

    cuda.def("current_device", []() {
#ifdef USE_CUDA
        int device = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) {
            throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(err)));
        }
        return device;
#else
        throw std::runtime_error("CUDA is not available");
#endif
    });

    // The stream a device is currently running on, as the number a kernel
    // launch is given.  Generated code asks for this by name rather than going
    // through the stream object, because a launch is handed the number and
    // building a stream object only to take it apart again is work on the path
    // where a launch is timed.
    m.def("_cuda_getCurrentRawStream", [](int64_t device_index) -> int64_t {
#ifdef USE_CUDA
        return static_cast<int64_t>(
            tensorplay::cuda::getCurrentCUDAStream(device_index).id());
#else
        throw std::runtime_error("CUDA is not available");
#endif
    });

    cuda.def("set_device", [](int device) {
#ifdef USE_CUDA
        cudaError_t err = cudaSetDevice(device);
        if (err != cudaSuccess) {
             throw std::runtime_error("CUDA error: " + std::string(cudaGetErrorString(err)));
        }
#else
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a);

    cuda.def("get_device_name", [](int device) {
#ifdef USE_CUDA
        return cached_device_properties(device).name;
#else
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = 0);

    cuda.def("get_device_capability", [](int device) {
#ifdef USE_CUDA
        return std::make_pair(cached_device_properties(device).major,
                              cached_device_properties(device).minor);
#else
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = 0);

    cuda.def("get_device_properties", [](int device) {
#ifdef USE_CUDA
        return cached_device_properties(device);
#else
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = 0);

    cuda.def("synchronize", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        tensorplay::cuda::checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
#else
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = -1);

    // Memory functions
    cuda.def("memory_allocated", [](int device) {
#ifdef USE_CUDA
        return tensorplay::cuda::memory_allocated(device);
#else
        return 0;
#endif
    }, "device"_a = -1);

    cuda.def("memory_reserved", [](int device) {
#ifdef USE_CUDA
        return tensorplay::cuda::memory_reserved(device);
#else
        return 0;
#endif
    }, "device"_a = -1);

    cuda.def("max_memory_allocated", [](int device) {
#ifdef USE_CUDA
        return tensorplay::cuda::max_memory_allocated(device);
#else
        return 0;
#endif
    }, "device"_a = -1);

    cuda.def("max_memory_reserved", [](int device) {
#ifdef USE_CUDA
        return tensorplay::cuda::max_memory_reserved(device);
#else
        return 0;
#endif
    }, "device"_a = -1);

    cuda.def("memory_stats", [](int device) -> py::dict {
        py::dict out;
#ifdef USE_CUDA
        for (const auto& [key, value] :
             tensorplay::cuda::memory_stats(device)) {
            out[key.c_str()] = py::cast(value);
        }
#endif
        return out;
    }, "device"_a = -1,
       "Fragmentation-aware allocator accounting (allocated/reserved/peaks, "
       "segment and free-block counts, largest free block, pending bytes, "
       "graph pools)");

    cuda.def("memory_snapshot", [](int device) -> py::list {
        py::list segments;
#ifdef USE_CUDA
        for (const auto& segment : tensorplay::cuda::memory_snapshot(device)) {
            segments.append(memory_segment_to_dict(segment, /*include_frames=*/true));
        }
#else
        (void)device;
#endif
        return segments;
    }, "device"_a = -1,
       "Allocator segment/slice layout (negative device reports every device)");

    // Full snapshot dictionary: layout, recorded history, configuration and
    // host placeholders.  This is the shape the visualization tools consume.
    cuda.def("memory_snapshot_dict", [](int device, bool include_traces) -> py::dict {
        py::dict out;
        py::list segments;
#ifdef USE_CUDA
        for (const auto& segment : tensorplay::cuda::memory_snapshot(device)) {
            segments.append(memory_segment_to_dict(segment, include_traces));
        }
        const auto entries = tensorplay::cuda::memhist::trace(/*cuda=*/true);
        int device_span = tensorplay::cuda::deviceCount();
        if (device_span < 1) device_span = 1;
        for (const auto& entry : entries) {
            if (entry.device + 1 > device_span) device_span = entry.device + 1;
        }
        for (const auto& segment : tensorplay::cuda::memory_snapshot(-1)) {
            if (segment.device + 1 > device_span) device_span = segment.device + 1;
        }
        std::vector<py::list> per_device(static_cast<size_t>(device_span));
        if (include_traces) {
            for (const auto& entry : entries) {
                const int index = entry.device >= 0 ? entry.device : 0;
                if (index >= 0 && index < device_span) {
                    per_device[static_cast<size_t>(index)].append(
                        memory_trace_to_dict(entry));
                }
            }
        }
        py::list device_traces;
        for (auto& list : per_device) device_traces.append(std::move(list));
        out["device_traces"] = std::move(device_traces);
#else
        (void)device;
        (void)include_traces;
        py::list device_traces;
        device_traces.append(py::list());
        out["device_traces"] = std::move(device_traces);
#endif
        out["segments"] = std::move(segments);

        py::dict settings;
        settings["allocator_conf"] = "";
        settings["max_split_size"] = static_cast<int64_t>(0);
        settings["garbage_collection_threshold"] = 0.0;
        settings["expandable_segments"] = false;
        settings["pinned_num_register_threads"] = static_cast<int64_t>(0);
        settings["release_lock_on_cudamalloc"] = false;
        settings["pinned_use_cuda_host_register"] = false;
        settings["graph_capture_record_stream_reuse"] = false;
        settings["max_round_threshold"] = static_cast<int64_t>(0);
        settings["max_cached_size"] = static_cast<int64_t>(0);
        settings["roundup_power2_divisions"] = py::dict();
        out["allocator_settings"] = std::move(settings);
        out["external_annotations"] = py::list();
        out["host_segments"] = py::list();
        out["host_traces"] = py::list();
        return out;
    }, "device"_a = -1, "include_traces"_a = true,
       "Complete allocator snapshot dictionary");

    cuda.def("record_memory_history", [](
        bool enabled, std::optional<std::string> context,
        const std::string& stacks, int64_t max_entries, bool clear_history,
        bool compile_context, bool global_record_annotations,
        const std::vector<std::string>& skip_actions,
        bool record_pinned_host_memory, bool record_cuda, bool record_all) {
        namespace memhist = tensorplay::cuda::memhist;
        memhist::Settings settings;
        settings.enabled = enabled;
        settings.record_all = record_all;
        const std::string ctx = context.value_or(std::string());
        settings.context_state = ctx == "state" || ctx == "all";
        settings.context_alloc = ctx == "alloc" || ctx == "all";
        settings.context_free = ctx == "alloc" || ctx == "all";
        settings.cpp_stacks = stacks == "all";
        settings.compile_context = compile_context;
        settings.global_annotations = global_record_annotations;
        settings.record_cuda = record_cuda;
        settings.record_pinned_host = record_pinned_host_memory;
        settings.max_entries = max_entries > 0
                                   ? static_cast<size_t>(max_entries)
                                   : static_cast<size_t>(-1);
        settings.skip_actions = skip_actions;
        memhist::configure(settings, clear_history);
        // Disabling the recorder also drops the per-thread frames so a later
        // re-enable cannot attribute stale call sites.
        if (!enabled) memhist::set_pending_stack({});
    }, "enabled"_a, "context"_a, "stacks"_a, "max_entries"_a,
       "clear_history"_a, "compile_context"_a, "global_record_annotations"_a,
       "skip_actions"_a, "record_pinned_host_memory"_a, "record_cuda"_a,
       "record_all"_a = false,
       "Enable, disable, or clear allocation history recording");

    cuda.def("allocation_traceback", [](uint64_t data_ptr) -> py::object {
#ifdef USE_CUDA
        auto frames = tensorplay::cuda::memory_allocation_frames(
            reinterpret_cast<void*>(data_ptr));
        if (frames.empty()) return py::none();
        return memory_frames_to_list(frames);
#else
        (void)data_ptr;
        return py::none();
#endif
    }, "data_ptr"_a,
       "Allocation frames for a live pointer, or None");

    cuda.def("annotate_memory", [](uint64_t data_ptr, const std::string& metadata) {
#ifdef USE_CUDA
        // Capture the annotation's own call site while the interpreter lock is
        // held; the allocator interns those frames under its own lock.
        tensorplay::python::tpx_memory_history_capture_site();
        tensorplay::cuda::annotate_allocation(
            reinterpret_cast<void*>(data_ptr), metadata);
#else
        (void)data_ptr;
        (void)metadata;
#endif
    }, "data_ptr"_a, "metadata"_a,
       "Record an annotation event against a live allocation");

    cuda.def("set_memory_metadata", [](const std::string& metadata) {
        tensorplay::cuda::memhist::set_thread_metadata(metadata);
    }, "metadata"_a, "Set this thread's metadata for subsequent trace events");

    cuda.def("get_memory_metadata", []() {
        return tensorplay::cuda::memhist::thread_metadata();
    }, "Return this thread's metadata string");

    cuda.def("memory_metadata_supported", []() { return true; },
       "Whether trace metadata is recorded");

    cuda.def("clear_memory_history", []() {
        tensorplay::cuda::memhist::clear();
    }, "Drop recorded history while keeping the configuration");

    cuda.def("reset_peak_memory_stats", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::reset_peak_memory_stats(device);
#endif
    }, "device"_a = -1);

    cuda.def("reset_accumulated_memory_stats", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::reset_accumulated_memory_stats(device);
#endif
    }, "device"_a = -1);

    cuda.def("set_per_process_memory_fraction", [](double fraction, int device) {
#ifdef USE_CUDA
        tensorplay::cuda::set_per_process_memory_fraction(fraction, device);
#else
        (void)fraction;
        (void)device;
#endif
    }, "fraction"_a, "device"_a = -1);

    cuda.def("get_per_process_memory_fraction", [](int device) -> double {
#ifdef USE_CUDA
        return tensorplay::cuda::get_per_process_memory_fraction(device);
#else
        (void)device;
        return 1.0;
#endif
    }, "device"_a = -1);

    cuda.def("set_allocator_settings", [](const std::string& env) {
#ifdef USE_CUDA
        tensorplay::cuda::set_allocator_settings(env);
#else
        (void)env;
#endif
    }, "env"_a);
    
    cuda.def("empty_cache", []() {
#ifdef USE_CUDA
        tensorplay::cuda::empty_cache();
#endif
    });

    cuda.def("manual_seed", [](uint64_t seed) {
#ifdef USE_CUDA
        tensorplay::cuda::manual_seed(seed);
#endif
    }, "seed"_a);

    cuda.def("manual_seed_all", [](uint64_t seed) {
#ifdef USE_CUDA
        tensorplay::cuda::manual_seed_all(seed);
#endif
    }, "seed"_a);

    cuda.def("get_rng_state", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        return tensorplay::cuda::get_rng_state();
#else
        (void)device;
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = -1);

    cuda.def("set_rng_state", [](const Tensor& state, int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        tensorplay::cuda::set_rng_state(state);
#else
        (void)state;
        (void)device;
        throw std::runtime_error("CUDA is not available");
#endif
    }, "state"_a, "device"_a = -1);

    cuda.def("current_seed", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        return tensorplay::cuda::current_seed();
#else
        (void)device;
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = -1);

    // Where the stream of random values was left off, and the ability to say
    // where it starts.  Both are needed to make a graph of random operations
    // reproducible: the same seed read at the same position gives the same
    // values, and a position is a seed together with how far the stream was
    // already read.  Setting the offset is what lets one operation's answer be
    // folded into the next one's position instead of both reading the same one.
    cuda.def("_get_rng_state_offset", [](int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        return tensorplay::cuda::current_offset();
#else
        (void)device;
        throw std::runtime_error("CUDA is not available");
#endif
    }, "device"_a = -1);

    cuda.def("_set_rng_state_offset", [](uint64_t offset, int device) {
#ifdef USE_CUDA
        tensorplay::cuda::CUDAGuard guard(device);
        tensorplay::cuda::set_offset(offset);
#else
        (void)offset;
        (void)device;
        throw std::runtime_error("CUDA is not available");
#endif
    }, "offset"_a, "device"_a = -1);

#ifdef USE_CUDA
    cuda.def("current_stream", [](int device) {
        return tensorplay::cuda::getCurrentCUDAStream(device);
    }, "device"_a = -1);

    cuda.def("default_stream", [](int device) {
        return tensorplay::cuda::getDefaultCUDAStream(device);
    }, "device"_a = -1);

    cuda.def("set_stream", [](const tensorplay::cuda::CUDAStream& stream) {
        tensorplay::cuda::setCurrentCUDAStream(stream);
    }, "stream"_a);

    cuda.def("get_stream_from_pool", [](int priority, int device) {
        return tensorplay::cuda::getStreamFromPool(priority, device);
    }, "priority"_a = 0, "device"_a = -1);

    cuda.def("get_stream_priority_range", []() {
        int least = 0;
        int greatest = 0;
        tensorplay::cuda::checkCuda(
            cudaDeviceGetStreamPriorityRange(&least, &greatest),
            "cudaDeviceGetStreamPriorityRange");
        return std::make_pair(least, greatest);
    });

    cuda.def("_sleep", &tensorplay::cuda::sleep, "cycles"_a);

    py::class_<tensorplay::cuda::CUDAPluggableAllocator,
               std::shared_ptr<tensorplay::cuda::CUDAPluggableAllocator>>(
        m, "_cuda_CUDAAllocator")
        .def("initialized", &tensorplay::cuda::CUDAPluggableAllocator::initialized);

    m.def(
        "_cuda_customAllocator",
        [](uintptr_t alloc_fn, uintptr_t free_fn) {
            return tensorplay::cuda::CUDAPluggableAllocator::createFromPointers(
                alloc_fn, free_fn);
        },
        "alloc_fn"_a, "free_fn"_a);

    m.def(
        "_cuda_changeCurrentAllocator",
        [](std::shared_ptr<tensorplay::cuda::CUDAPluggableAllocator> alloc) {
            tensorplay::cuda::changeCurrentCUDAAllocator(std::move(alloc));
        },
        "allocator"_a);

    m.def("_cuda_getAllocator",
          &tensorplay::cuda::getCurrentCUDAPluggableAllocator);

    m.def("_cuda_getAllocatorBackend",
          &tensorplay::cuda::getCUDAAllocatorBackend);

    py::class_<tensorplay::cuda::CUDAMemPool,
               std::shared_ptr<tensorplay::cuda::CUDAMemPool>>(m, "_MemPool")
        .def(py::init([](std::shared_ptr<tensorplay::cuda::CUDAPluggableAllocator>
                             allocator,
                         bool is_user_created,
                         bool use_on_oom,
                         bool no_split) {
                 return std::make_shared<tensorplay::cuda::CUDAMemPool>(
                     std::move(allocator), is_user_created, use_on_oom,
                     no_split);
             }),
             "allocator"_a = nullptr,
             "is_user_created"_a = true,
             "use_on_oom"_a = false,
             "no_split"_a = false)
        .def_property_readonly("id", &tensorplay::cuda::CUDAMemPool::id)
        .def_property_readonly("allocator",
                               &tensorplay::cuda::CUDAMemPool::allocator)
        .def("use_count", &tensorplay::cuda::CUDAMemPool::use_count);

    m.def(
        "_cuda_beginAllocateCurrentThreadToPool",
        [](int device, std::pair<uint64_t, int> id) {
            tensorplay::cuda::beginAllocateCurrentThreadToPool(device, id.first);
        },
        "device"_a, "mempool_id"_a);

    m.def(
        "_cuda_endAllocateCurrentThreadToPool",
        [](int device, std::pair<uint64_t, int> id) {
            tensorplay::cuda::endAllocateCurrentThreadToPool(device, id.first);
        },
        "device"_a, "mempool_id"_a);

    m.def(
        "_cuda_releaseMemPool",
        [](int device, std::pair<uint64_t, int> id) {
            tensorplay::cuda::releaseMemPool(device, id.first);
        },
        "device"_a, "mempool_id"_a);

    m.def(
        "_cuda_emptyPoolCache",
        [](int device, std::pair<uint64_t, int> id) {
            tensorplay::cuda::emptyPoolCache(device, id.first);
        },
        "device"_a, "mempool_id"_a);
#endif

    py::module_ mps_mod = m.def_submodule("_mps", "Apple MPS (Metal) computation backend");

#ifdef USE_MPS
    mps_mod.def("is_available", []() {
        return tensorplay::mps::is_available();
    });

    mps_mod.def("device_count", []() {
        return tensorplay::mps::deviceCount();
    });

    mps_mod.def("current_device", []() {
        return tensorplay::mps::currentDevice();
    });

    mps_mod.def("get_device_name", []() {
        return tensorplay::mps::MPSDevice::getInstance()->getName();
    });

    mps_mod.def("get_core_count", []() {
        return tensorplay::mps::MPSDevice::getInstance()->getCoreCount();
    });

    mps_mod.def("synchronize", [](int device) {
        tensorplay::mps::MPSGuard guard(device);
        tensorplay::mps::synchronizeAllMPSStreams(
            tensorplay::mps::SyncType::COMMIT_AND_WAIT);
    }, "device"_a = -1);

    mps_mod.def("memory_allocated", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getCurrentAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("memory_reserved", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getTotalAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("empty_cache", []() {
        tensorplay::mps::getIMPSAllocator()->emptyCache();
    });

    mps_mod.def("current_allocated_memory", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getCurrentAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("driver_allocated_memory", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getDriverAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("recommended_max_memory", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getRecommendedMaxMemory();
    }, "device"_a = 0);

    mps_mod.def("set_memory_fraction", [](double fraction, int device) {
        (void)device;
        tensorplay::mps::getIMPSAllocator()->setMemoryFraction(fraction);
    }, "fraction"_a, "device"_a = 0);

    mps_mod.def("acquire_event", [](bool enable_timing) {
        return tensorplay::mps::acquire_event(enable_timing);
    }, "enable_timing"_a = false);

    mps_mod.def("release_event", [](uint32_t event_id) {
        tensorplay::mps::release_event(event_id);
    }, "event_id"_a);

    mps_mod.def("record_event", [](uint32_t event_id, bool sync_event) {
        tensorplay::mps::record_event(event_id, sync_event);
    }, "event_id"_a, "sync_event"_a = false);

    mps_mod.def("wait_for_event", [](uint32_t event_id, bool sync_event) {
        tensorplay::mps::wait_for_event(event_id, sync_event);
    }, "event_id"_a, "sync_event"_a = false);

    mps_mod.def("synchronize_event", [](uint32_t event_id) {
        tensorplay::mps::synchronize_event(event_id);
    }, "event_id"_a);

    mps_mod.def("query_event", [](uint32_t event_id) {
        return tensorplay::mps::query_event(event_id);
    }, "event_id"_a);

    mps_mod.def("elapsed_time", [](uint32_t start_event_id,
                                   uint32_t end_event_id) {
        return tensorplay::mps::elapsed_time_of_events(start_event_id,
                                                       end_event_id);
    }, "start_event_id"_a, "end_event_id"_a);

    mps_mod.def("peak_memory_allocated", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getPeakAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("peak_memory_reserved", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getPeakTotalAllocatedMemory();
    }, "device"_a = 0);

    mps_mod.def("reset_peak_memory_stats", [](int device) {
        (void)device;
        tensorplay::mps::getIMPSAllocator()->resetPeakMemoryStats();
    }, "device"_a = 0);

    mps_mod.def("get_memory_fraction", [](int device) {
        (void)device;
        return tensorplay::mps::getIMPSAllocator()->getMemoryFraction();
    }, "device"_a = 0);

    mps_mod.def("stream_pool_size", []() {
        return tensorplay::mps::streamPoolSize();
    });

    mps_mod.def("new_stream", []() {
        return tensorplay::mps::getStreamFromPoolId();
    });

    mps_mod.def("current_stream", []() {
        return tensorplay::mps::getCurrentStreamId();
    });

    mps_mod.def("set_stream", [](uint32_t stream_id) {
        if (!tensorplay::mps::setCurrentStreamId(stream_id)) {
            throw std::invalid_argument("no MPS stream with id " +
                                        std::to_string(stream_id));
        }
    }, "stream_id"_a);

    mps_mod.def("synchronize_stream", [](uint32_t stream_id) {
        tensorplay::mps::synchronizeStreamId(
            stream_id, tensorplay::mps::SyncType::COMMIT_AND_WAIT);
    }, "stream_id"_a);

    mps_mod.def("stream_has_pending_work", [](uint32_t stream_id) {
        return tensorplay::mps::streamHasPendingWork(stream_id);
    }, "stream_id"_a);

    mps_mod.def("compile_shader", [](const std::string& source) {
        return tensorplay::mps::compileShaderSource(source);
    }, "source"_a);

    mps_mod.def("load_metallib", [](const std::string& path) {
        return tensorplay::mps::loadMetallib(path);
    }, "path"_a);

    mps_mod.def("has_shader_function", [](const std::string& name) {
        return tensorplay::mps::hasShaderFunction(name);
    }, "name"_a);

    mps_mod.def("empty_shader_cache", []() {
        tensorplay::mps::emptyShaderCache();
    });

    mps_mod.def("is_capture_enabled", []() {
        return tensorplay::mps::isCaptureEnabled();
    });

    mps_mod.def("is_capturing", []() {
        return tensorplay::mps::isCapturing();
    });

    mps_mod.def("start_capture", [](const std::string& name) {
        tensorplay::mps::startCapture(name);
    }, "name"_a);

    mps_mod.def("stop_capture", []() {
        tensorplay::mps::stopCapture();
    });
#else
    mps_mod.def("is_available", []() { return false; });
    mps_mod.def("device_count", []() { return 0; });
    mps_mod.def("current_device", []() {
        throw std::runtime_error("MPS is not available");
    });
    mps_mod.def("get_device_name", []() {
        throw std::runtime_error("MPS is not available");
    });
    mps_mod.def("get_core_count", []() { return 0u; });
    mps_mod.def("synchronize", [](int) {
        throw std::runtime_error("MPS is not available");
    }, "device"_a = -1);
    mps_mod.def("memory_allocated", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("memory_reserved", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("empty_cache", []() {});
    mps_mod.def("current_allocated_memory", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("driver_allocated_memory", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("recommended_max_memory", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("set_memory_fraction", [](double, int) {
        throw std::runtime_error("MPS is not available");
    }, "fraction"_a, "device"_a = 0);
    mps_mod.def("acquire_event", [](bool) -> uint32_t {
        throw std::runtime_error("MPS is not available");
    }, "enable_timing"_a = false);
    mps_mod.def("release_event", [](uint32_t) {
        throw std::runtime_error("MPS is not available");
    }, "event_id"_a);
    mps_mod.def("record_event", [](uint32_t, bool) {
        throw std::runtime_error("MPS is not available");
    }, "event_id"_a, "sync_event"_a = false);
    mps_mod.def("wait_for_event", [](uint32_t, bool) {
        throw std::runtime_error("MPS is not available");
    }, "event_id"_a, "sync_event"_a = false);
    mps_mod.def("synchronize_event", [](uint32_t) {
        throw std::runtime_error("MPS is not available");
    }, "event_id"_a);
    mps_mod.def("query_event", [](uint32_t) -> bool {
        throw std::runtime_error("MPS is not available");
    }, "event_id"_a);
    mps_mod.def("elapsed_time", [](uint32_t, uint32_t) -> double {
        throw std::runtime_error("MPS is not available");
    }, "start_event_id"_a, "end_event_id"_a);
    mps_mod.def("peak_memory_allocated", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("peak_memory_reserved", [](int) { return 0; }, "device"_a = 0);
    mps_mod.def("reset_peak_memory_stats", [](int) {}, "device"_a = 0);
    mps_mod.def("get_memory_fraction", [](int) { return 0.0; }, "device"_a = 0);
    mps_mod.def("stream_pool_size", []() { return 0u; });
    mps_mod.def("new_stream", []() -> uint32_t {
        throw std::runtime_error("MPS is not available");
    });
    mps_mod.def("current_stream", []() -> uint32_t {
        throw std::runtime_error("MPS is not available");
    });
    mps_mod.def("set_stream", [](uint32_t) {
        throw std::runtime_error("MPS is not available");
    }, "stream_id"_a);
    mps_mod.def("synchronize_stream", [](uint32_t) {
        throw std::runtime_error("MPS is not available");
    }, "stream_id"_a);
    mps_mod.def("stream_has_pending_work", [](uint32_t) -> bool {
        throw std::runtime_error("MPS is not available");
    }, "stream_id"_a);
    mps_mod.def("compile_shader", [](const std::string&) -> std::vector<std::string> {
        throw std::runtime_error("MPS is not available");
    }, "source"_a);
    mps_mod.def("load_metallib", [](const std::string&) -> std::vector<std::string> {
        throw std::runtime_error("MPS is not available");
    }, "path"_a);
    mps_mod.def("has_shader_function", [](const std::string&) -> bool {
        throw std::runtime_error("MPS is not available");
    }, "name"_a);
    mps_mod.def("empty_shader_cache", []() {});
    mps_mod.def("is_capture_enabled", []() { return false; });
    mps_mod.def("is_capturing", []() { return false; });
    mps_mod.def("start_capture", [](const std::string&) {
        throw std::runtime_error("MPS is not available");
    }, "name"_a);
    mps_mod.def("stop_capture", []() {});
#endif

    py::module_ vulkan_mod =
        m.def_submodule("_vulkan", "Vulkan computation backend");

#ifdef USE_VULKAN
    vulkan_mod.def("memory_allocated", [](int64_t device) {
        return tensorplay::vulkan::memory_allocated(device);
    }, "device"_a = -1);

    vulkan_mod.def("memory_reserved", [](int64_t device) {
        return tensorplay::vulkan::memory_reserved(device);
    }, "device"_a = -1);

    vulkan_mod.def("memory_cached", [](int64_t device) {
        return tensorplay::vulkan::memory_cached(device);
    }, "device"_a = -1);

    vulkan_mod.def("max_memory_allocated", [](int64_t device) {
        return tensorplay::vulkan::max_memory_allocated(device);
    }, "device"_a = -1);

    vulkan_mod.def("max_memory_reserved", [](int64_t device) {
        return tensorplay::vulkan::max_memory_reserved(device);
    }, "device"_a = -1);

    vulkan_mod.def("max_memory_cached", [](int64_t device) {
        return tensorplay::vulkan::max_memory_cached(device);
    }, "device"_a = -1);

    vulkan_mod.def("memory_stats", [](int64_t device) -> py::dict {
        py::dict out;
        for (const auto& [key, value] :
             tensorplay::vulkan::memory_stats(device)) {
            out[key.c_str()] = py::cast(value);
        }
        return out;
    }, "device"_a = -1,
       "Vulkan allocator accounting (allocated/reserved/cached bytes, peaks, "
       "allocation and reuse counters)");

    vulkan_mod.def("reset_peak_memory_stats", [](int64_t device) {
        tensorplay::vulkan::reset_peak_memory_stats(device);
    }, "device"_a = -1);

    vulkan_mod.def("reset_accumulated_memory_stats", [](int64_t device) {
        tensorplay::vulkan::reset_accumulated_memory_stats(device);
    }, "device"_a = -1);

    vulkan_mod.def("empty_cache", []() {
        tensorplay::vulkan::empty_cache();
    });

    vulkan_mod.def("synchronize", [](int64_t device) {
        tensorplay::vulkan::synchronize(static_cast<int>(device));
    }, "device"_a = -1,
       "Block until every command submitted by this thread has completed");
#else
    vulkan_mod.def("memory_allocated", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("memory_reserved", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("memory_cached", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("max_memory_allocated", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("max_memory_reserved", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("max_memory_cached", [](int64_t) { return uint64_t{0}; },
                   "device"_a = -1);
    vulkan_mod.def("memory_stats", [](int64_t) { return py::dict(); },
                   "device"_a = -1);
    vulkan_mod.def("reset_peak_memory_stats", [](int64_t) {}, "device"_a = -1);
    vulkan_mod.def("reset_accumulated_memory_stats", [](int64_t) {},
                   "device"_a = -1);
    vulkan_mod.def("empty_cache", []() {});
    vulkan_mod.def("synchronize", [](int64_t) {}, "device"_a = -1);
#endif

    py::module_ cpu = m.def_submodule("_cpu", "Host computation backend");
    cpu.def("_get_cpu_capability", []() {
        py::dict out;
#if defined(__x86_64__) || defined(_M_X64)
        out["architecture"] = "x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
        out["architecture"] = "arm64";
#elif defined(__powerpc64__) || defined(__PPC64__)
        out["architecture"] = "ppc64";
#elif defined(__s390x__)
        out["architecture"] = "s390x";
#elif defined(__riscv) && (__riscv_xlen == 64)
        out["architecture"] = "riscv64";
#else
        out["architecture"] = "unknown";
#endif
#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
        // The probe below only accepts string literals, so each feature
        // is queried at its own call site.
        out["sse"] = __builtin_cpu_supports("sse") != 0;
        out["sse2"] = __builtin_cpu_supports("sse2") != 0;
        out["sse3"] = __builtin_cpu_supports("sse3") != 0;
        out["ssse3"] = __builtin_cpu_supports("ssse3") != 0;
        out["sse4_1"] = __builtin_cpu_supports("sse4.1") != 0;
        out["sse4_2"] = __builtin_cpu_supports("sse4.2") != 0;
        out["avx"] = __builtin_cpu_supports("avx") != 0;
        out["avx2"] = __builtin_cpu_supports("avx2") != 0;
        out["avx512_f"] = __builtin_cpu_supports("avx512f") != 0;
        out["avx512_cd"] = __builtin_cpu_supports("avx512cd") != 0;
        out["avx512_dq"] = __builtin_cpu_supports("avx512dq") != 0;
        out["avx512_bw"] = __builtin_cpu_supports("avx512bw") != 0;
        out["avx512_vl"] = __builtin_cpu_supports("avx512vl") != 0;
        out["avx512_vnni"] = __builtin_cpu_supports("avx512vnni") != 0;
        out["avx512_bf16"] = __builtin_cpu_supports("avx512bf16") != 0;
        out["amx_bf16"] = __builtin_cpu_supports("amx-bf16") != 0;
        out["amx_tile"] = __builtin_cpu_supports("amx-tile") != 0;
        out["amx_int8"] = __builtin_cpu_supports("amx-int8") != 0;
        out["fma3"] = __builtin_cpu_supports("fma") != 0;
        out["aes"] = __builtin_cpu_supports("aes") != 0;
        out["sha"] = __builtin_cpu_supports("sha") != 0;
        out["f16c"] = __builtin_cpu_supports("f16c") != 0;
        out["bmi"] = __builtin_cpu_supports("bmi") != 0;
        out["bmi2"] = __builtin_cpu_supports("bmi2") != 0;
        out["popcnt"] = __builtin_cpu_supports("popcnt") != 0;
#elif defined(__aarch64__)
        out["neon"] = true;
        const bool sve_bf16 = tp_cpu_has_arm_sve_bf16();
        out["sve"] = sve_bf16;
        out["sve_bf16"] = sve_bf16;
        const int sve_bits = tp_cpu_sve_vector_length_bits();
        if (sve_bits > 0) {
            out["sve_max_length"] = sve_bits;
        }
#endif
        return out;
    });
    cpu.def("_init_amx", []() {
#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__) && \
    (defined(__GNUC__) || defined(__clang__))
        if (__builtin_cpu_supports("amx-tile") == 0) {
            return false;
        }
        constexpr unsigned long kTileCfg = 17;
        constexpr unsigned long kTileData = 18;
        constexpr int kGetPerm = 0x1022;
        constexpr int kReqPerm = 0x1023;
        if (syscall(SYS_arch_prctl, kReqPerm, kTileData) != 0) {
            return false;
        }
        unsigned long bitmask = 0;
        if (syscall(SYS_arch_prctl, kGetPerm, &bitmask) != 0) {
            return false;
        }
        return (bitmask & ((1UL << kTileCfg) | (1UL << kTileData))) != 0;
#else
        return false;
#endif
    });

    // Naming and probing the out-of-tree device slot.
    m.def("_rename_privateuse1_backend", [](const std::string& name) {
        tensorplay::register_privateuse1_backend(name);
    }, "backend_name"_a);
    m.def("_get_privateuse1_backend_name", []() {
        return tensorplay::get_privateuse1_backend(true);
    });
    m.def("_is_privateuse1_backend_registered", []() {
        return tensorplay::is_privateuse1_backend_registered();
    });
    m.def("_is_privateuse1_hooks_registered", []() {
        return tensorplay::is_privateuse1_hooks_registered();
    });
    m.def("_privateuse1_is_available", []() {
        return tensorplay::is_privateuse1_hooks_registered() &&
               tensorplay::get_privateuse1_hooks().is_available();
    });
    m.def("_privateuse1_device_count", []() -> int64_t {
        if (!tensorplay::is_privateuse1_hooks_registered()) return 0;
        return tensorplay::get_privateuse1_hooks().device_count();
    });
    m.def("_privateuse1_current_device", []() {
        return tensorplay::get_privateuse1_hooks().current_device();
    });
    m.def("_privateuse1_set_device", [](int64_t index) {
        tensorplay::get_privateuse1_hooks().set_device(index);
    }, "index"_a);
    m.def("_privateuse1_synchronize", [](int64_t index) {
        tensorplay::get_privateuse1_hooks().synchronize(index);
    }, "index"_a = -1);

    m.def("_accelerator_getAccelerator", []() -> py::object {
        if (privateuse1_is_accelerator()) {
            return py::cast(Device(DeviceType::PrivateUse1));
        }
#ifdef USE_CUDA
        return py::cast(Device(DeviceType::CUDA));
#else
        return py::none();
#endif
    });
    m.def("_accelerator_getDeviceIndex", []() -> int64_t {
        if (privateuse1_is_accelerator()) {
            return tensorplay::get_privateuse1_hooks().current_device();
        }
#ifdef USE_CUDA
        int device = 0;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaGetDevice failed: ") +
                cudaGetErrorString(err));
        }
        return device;
#else
        throw std::runtime_error("No accelerator device in this build");
#endif
    });
    m.def("_accelerator_setDeviceIndex", [](int64_t index) {
        if (index < 0) {
            return;
        }
        if (privateuse1_is_accelerator()) {
            tensorplay::get_privateuse1_hooks().set_device(index);
            return;
        }
#ifdef USE_CUDA
        cudaError_t err = cudaSetDevice(static_cast<int>(index));
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaSetDevice failed: ") +
                cudaGetErrorString(err));
        }
#else
        throw std::runtime_error("No accelerator device in this build");
#endif
    });
    m.def("_accelerator_exchangeDevice", [](int64_t index) -> int64_t {
        if (privateuse1_is_accelerator()) {
            auto& hooks = tensorplay::get_privateuse1_hooks();
            const int64_t current = hooks.current_device();
            if (index >= 0 && index != current) hooks.set_device(index);
            return current;
        }
#ifdef USE_CUDA
        int current = 0;
        cudaError_t err = cudaGetDevice(&current);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaGetDevice failed: ") +
                cudaGetErrorString(err));
        }
        if (index >= 0 && static_cast<int>(index) != current) {
            err = cudaSetDevice(static_cast<int>(index));
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("cudaSetDevice failed: ") +
                    cudaGetErrorString(err));
            }
        }
        return current;
#else
        (void)index;
        throw std::runtime_error("No accelerator device in this build");
#endif
    });
    m.def("_accelerator_maybeExchangeDevice", [](int64_t index) -> int64_t {
        if (privateuse1_is_accelerator()) {
            auto& hooks = tensorplay::get_privateuse1_hooks();
            const int64_t current = hooks.current_device();
            if (index >= 0 && index != current) hooks.set_device(index);
            return current;
        }
#ifdef USE_CUDA
        int current = 0;
        cudaError_t err = cudaGetDevice(&current);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("cudaGetDevice failed: ") +
                cudaGetErrorString(err));
        }
        if (index >= 0 && static_cast<int>(index) != current) {
            err = cudaSetDevice(static_cast<int>(index));
            if (err != cudaSuccess) {
                throw std::runtime_error(
                    std::string("cudaSetDevice failed: ") +
                    cudaGetErrorString(err));
            }
        }
        return current;
#else
        (void)index;
        return -1;
#endif
    });
    m.def(
        "_accelerator_synchronizeDevice",
        [](int64_t index) {
            if (privateuse1_is_accelerator()) {
                tensorplay::get_privateuse1_hooks().synchronize(index);
                return;
            }
#ifdef USE_CUDA
            tensorplay::cuda::CUDAGuard guard(static_cast<int>(index));
            tensorplay::cuda::checkCuda(
                cudaDeviceSynchronize(), "cudaDeviceSynchronize");
#else
            (void)index;
#endif
        },
        "device_index"_a = -1);
    m.def(
        "_accelerator_getMemoryInfo",
        [](int64_t index) -> std::pair<size_t, size_t> {
            if (privateuse1_is_accelerator()) {
                auto& hooks = tensorplay::get_privateuse1_hooks();
                return hooks.memory_info(index < 0 ? hooks.current_device() : index);
            }
#ifdef USE_CUDA
            int device = static_cast<int>(index);
            if (device < 0) {
                cudaError_t err = cudaGetDevice(&device);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("cudaGetDevice failed: ") +
                        cudaGetErrorString(err));
                }
            }
            tensorplay::cuda::CUDAGuard guard(device);
            size_t free = 0;
            size_t total = 0;
            tensorplay::cuda::checkCuda(
                cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
            return std::make_pair(free, total);
#else
            (void)index;
            throw std::runtime_error("No accelerator device in this build");
#endif
        },
        "device_index"_a = -1);
    m.def(
        "_accelerator_getDeviceCapability",
        [](int64_t index) {
            (void)index;
            py::dict out;
            py::set supported;
            supported.add(py::cast(DType::UInt8));
            supported.add(py::cast(DType::Int8));
            supported.add(py::cast(DType::Int16));
            supported.add(py::cast(DType::Int32));
            supported.add(py::cast(DType::Int64));
            supported.add(py::cast(DType::UInt16));
            supported.add(py::cast(DType::Bool));
            supported.add(py::cast(DType::Float16));
            supported.add(py::cast(DType::BFloat16));
            supported.add(py::cast(DType::Float32));
            supported.add(py::cast(DType::Float64));
            supported.add(py::cast(DType::ComplexFloat));
            supported.add(py::cast(DType::ComplexDouble));
            out["supported_dtypes"] = std::move(supported);
            return out;
        },
        "device_index"_a = -1);
}
