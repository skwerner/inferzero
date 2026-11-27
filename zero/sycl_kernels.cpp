#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/memory.hpp>
#include <exception>
#include <new>
#include <vector>

namespace esimd = sycl::ext::intel::esimd;
constexpr auto zb = sycl::backend::ext_oneapi_level_zero;

static sycl::device* sdev = nullptr;
static sycl::context* sctx = nullptr;
static sycl::queue* sq = nullptr;
static std::vector<sycl::event> held;

class ConvStateUpdate;

extern "C" int iz_sycl_init(void* ctx, void* dev, void* list) {
  try {
    auto hctx = reinterpret_cast<ur_native_handle_t>(ctx);
    auto hdev = reinterpret_cast<ur_native_handle_t>(dev);
    sycl::async_handler handler = [](sycl::exception_list) {};
    sdev = new sycl::device(sycl::detail::make_device(hdev, zb));
    sctx = new sycl::context(sycl::detail::make_context(hctx, handler, zb, true, {*sdev}));
    sycl::property_list props{sycl::property::queue::in_order{}};
    sq = new sycl::queue(sycl::detail::make_queue(
        reinterpret_cast<ur_native_handle_t>(list), 1, *sctx, sdev, true, props, handler, zb));
    return 1;
  } catch (const std::exception&) {
    return 0;
  }
}

extern "C" void iz_sycl_conv_state_update(const float* qkv, float* cstate,
                                           int C, int m, size_t gx, size_t lx) {
  if (!sq) return;
  auto ev = sq->submit([&](sycl::handler& h) {
    h.parallel_for<ConvStateUpdate>(sycl::nd_range<1>{gx, lx}, [=](sycl::nd_item<1> it) {
      const int c = (int)it.get_global_id(0);
      if (c >= C) return;
      const float old0 = cstate[c];
      const float old1 = cstate[(size_t)C + c];
      const float old2 = cstate[(size_t)2 * C + c];
      const int t0 = m - 3, t1 = m - 2, t2 = m - 1;
      const float n0 = t0 >= 0 ? qkv[(size_t)t0 * C + c] : old0 + (float)m;
      const float n1 = t1 >= 0 ? qkv[(size_t)t1 * C + c] : old1 + (float)m;
      const float n2 = t2 >= 0 ? qkv[(size_t)t2 * C + c] : old2 + (float)m;
      cstate[c] = n0;
      cstate[(size_t)C + c] = n1;
      cstate[(size_t)2 * C + c] = n2;
    });
  });
  held.push_back(ev);
}
