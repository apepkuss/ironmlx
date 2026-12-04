#include "cxx_mlx_shim/compile.h"

#if __has_include(<Metal/Metal.hpp>)
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include <algorithm>
#include <map>
#include <optional>
#include <unordered_map>
#include <unordered_set>

namespace cxx_mlx {
namespace mx = mlx::core;
namespace {
using Arrays = std::vector<mx::array>;
using Slots = std::vector<size_t>;

struct Dispatch {
  std::shared_ptr<mx::Primitive> primitive;
  Slots reads;
  Slots writes;
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
};

struct BlockPlan {
  std::vector<Dispatch> dispatches;
  Slots input_slots;
  Slots output_slots;
  std::vector<mx::Shape> output_shapes;
  std::vector<mx::Dtype> output_dtypes;
  size_t slots = 0;
};

class MetalBlock final : public mx::Primitive {
public:
  MetalBlock(mx::Stream stream, std::shared_ptr<const BlockPlan> plan)
      : Primitive(stream), plan_(std::move(plan)) {}
  const char *name() const override { return "IronQwen4MetalBlock"; }
  void eval_cpu(const Arrays &, Arrays &) override {
    throw std::runtime_error("Metal block requires a GPU stream");
  }
  void eval_gpu(const Arrays &inputs, Arrays &outputs) override {
    auto &encoder = mx::metal::get_command_encoder(stream());
    std::vector<std::optional<mx::array>> slots(plan_->slots);
    Arrays temporaries;
    temporaries.reserve(plan_->slots);
    for (size_t i = 0; i < inputs.size(); ++i)
      slots[plan_->input_slots[i]] = inputs[i];
    try {
      for (const auto &op : plan_->dispatches) {
        Arrays args;
        args.reserve(op.reads.size());
        for (auto id : op.reads)
          args.push_back(*slots[id]);
        auto results = mx::array::make_arrays(op.shapes, op.dtypes, op.primitive, args);
        // Retain before encoding: a primitive can throw after encoding a copy.
        temporaries.insert(temporaries.end(), results.begin(), results.end());
        op.primitive->eval_gpu(args, results);
        for (size_t i = 0; i < results.size(); ++i) {
          results[i].set_status(mx::array::Status::evaluated);
          slots[op.writes[i]] = results[i];
        }
        results.front().detach();
      }
      for (size_t i = 0; i < outputs.size(); ++i)
        outputs[i].copy_shared_buffer(*slots[plan_->output_slots[i]]);
    } catch (...) {
      temporaries.insert(temporaries.end(), inputs.begin(), inputs.end());
      encoder.get_command_buffer()->addCompletedHandler(
          [held = std::move(temporaries)](MTL::CommandBuffer *) {});
      throw;
    }
    // MLX excludes temporary buffers from its inter-command-encoder fences.
    // An internal view can alias any input or escaping output, including a
    // state prefix. Those buffers must stay visible to the next encoder.
    std::unordered_set<void *> visible;
    for (const auto &a : inputs)
      visible.insert(a.buffer().ptr());
    for (const auto &a : outputs)
      visible.insert(a.buffer().ptr());
    temporaries.erase(
        std::remove_if(temporaries.begin(), temporaries.end(),
                       [&](const auto &a) { return visible.count(a.buffer().ptr()) != 0; }),
        temporaries.end());
    encoder.add_temporaries(std::move(temporaries));
  }

private:
  std::shared_ptr<const BlockPlan> plan_;
};

struct BlockEntry {
  std::shared_ptr<BlockPlan> plan = std::make_shared<BlockPlan>();
  Arrays constants;
  std::optional<mx::Stream> stream;
  bool supported = true;
};

// Trace only nodes that consume a supplied activation or state. Independent
// weights and scalar expressions stay ordinary MLX inputs, including their
// stream dependencies and lifetimes.
BlockEntry trace_block(const Arrays &inputs, const Arrays &outputs) {
  BlockEntry entry;
  auto &plan = *entry.plan;
  std::unordered_map<uintptr_t, size_t> slots;
  std::unordered_map<uintptr_t, bool> dependencies;
  for (const auto &input : inputs) {
    slots[input.id()] = plan.slots;
    plan.input_slots.push_back(plan.slots++);
    dependencies[input.id()] = true;
  }
  std::function<bool(const mx::array &)> depends = [&](const mx::array &a) {
    auto known = dependencies.find(a.id());
    if (known != dependencies.end())
      return known->second;
    bool dynamic = a.has_primitive() && a.status() == mx::array::Status::unscheduled &&
                   std::any_of(a.inputs().begin(), a.inputs().end(), depends);
    dependencies.emplace(a.id(), dynamic);
    return dynamic;
  };
  std::function<size_t(const mx::array &)> record = [&](const mx::array &a) -> size_t {
    auto known = slots.find(a.id());
    if (known != slots.end())
      return known->second;
    if (!depends(a)) {
      const auto slot = plan.slots++;
      slots.emplace(a.id(), slot);
      plan.input_slots.push_back(slot);
      entry.constants.push_back(a);
      return slot;
    }
    auto primitive = a.primitive_ptr();
    const auto stream = primitive->stream();
    if (stream.device != mx::Device::gpu || (entry.stream && entry.stream->index != stream.index))
      entry.supported = false;
    entry.stream = stream;
    Dispatch dispatch{primitive, {}, {}, {}, {}};
    for (const auto &input : a.inputs())
      dispatch.reads.push_back(record(input));
    for (const auto &result : a.outputs()) {
      slots.emplace(result.id(), plan.slots);
      dispatch.writes.push_back(plan.slots++);
      dispatch.shapes.push_back(result.shape());
      dispatch.dtypes.push_back(result.dtype());
    }
    plan.dispatches.push_back(std::move(dispatch));
    return slots.at(a.id());
  };
  for (const auto &output : outputs) {
    plan.output_slots.push_back(record(output));
    plan.output_shapes.push_back(output.shape());
    plan.output_dtypes.push_back(output.dtype());
  }
  // Encode independent branches before their first dependent reduction.
  // Each emitted Metal barrier otherwise stalls every earlier dispatch.
  {
    std::vector<size_t> depth(plan.slots);
    for (const auto &op : plan.dispatches) {
      size_t level = 1;
      for (auto id : op.reads)
        level = std::max(level, depth[id] + 1);
      for (auto id : op.writes)
        depth[id] = level;
    }
    std::stable_sort(plan.dispatches.begin(), plan.dispatches.end(),
                     [&](const auto &a, const auto &b) {
                       return depth[a.writes.front()] < depth[b.writes.front()];
                     });
  }
  return entry;
}
} // namespace

struct MetalBlockCache {
  std::map<std::vector<int64_t>, BlockEntry> entries;
};

std::unique_ptr<ArrayVec> compiled_fn_invoke_metal_block(const CompiledFn &fn,
                                                         const ArrayVec &inputs) {
  std::vector<int64_t> signature{mx::default_stream(mx::default_device()).index};
  std::unordered_map<uintptr_t, size_t> aliases;
  for (const auto &input : inputs.inner) {
    signature.push_back(aliases.emplace(input.id(), aliases.size()).first->second);
    if (input.is_tracer())
      return compiled_fn_invoke(fn, inputs);
    signature.push_back(static_cast<int64_t>(input.dtype().val()));
    signature.push_back(input.ndim());
    signature.insert(signature.end(), input.shape().begin(), input.shape().end());
    signature.insert(signature.end(), input.strides().begin(), input.strides().end());
  }
  if (!fn.metal_blocks)
    fn.metal_blocks = std::make_shared<MetalBlockCache>();
  auto &entries = fn.metal_blocks->entries;
  auto found = entries.find(signature);
  if (found == entries.end()) {
    auto outputs = fn.fn(inputs.inner);
    found = entries.emplace(std::move(signature), trace_block(inputs.inner, outputs)).first;
    if (!found->second.supported || !found->second.stream)
      return std::make_unique<ArrayVec>(ArrayVec{std::move(outputs)});
  }
  const auto &entry = found->second;
  if (!entry.supported || !entry.stream)
    return compiled_fn_invoke(fn, inputs);
  auto bound = inputs.inner;
  bound.insert(bound.end(), entry.constants.begin(), entry.constants.end());
  auto op = std::make_shared<MetalBlock>(*entry.stream, entry.plan);
  auto outputs = mx::array::make_arrays(entry.plan->output_shapes, entry.plan->output_dtypes,
                                        std::move(op), std::move(bound));
  return std::make_unique<ArrayVec>(ArrayVec{std::move(outputs)});
}
} // namespace cxx_mlx
#else
namespace cxx_mlx {
std::unique_ptr<ArrayVec> compiled_fn_invoke_metal_block(const CompiledFn &fn,
                                                         const ArrayVec &inputs) {
  return compiled_fn_invoke(fn, inputs);
}
} // namespace cxx_mlx
#endif
