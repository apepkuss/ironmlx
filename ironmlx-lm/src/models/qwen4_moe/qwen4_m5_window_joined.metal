// The histories of request `request`, one of several sharing the window.
const device int *own_plan = plan + request * PLAN;
const int base = own_plan[1], frozen = own_plan[2];
constexpr int frozen_step_k = D, frozen_step_v = D, since_step_k = D, since_step_v = D;
const device bfloat *frozen_k = prefix_ks[request] + (int64_t(kv) * own_plan[4] + own_plan[3]) * D;
const device bfloat *frozen_v = prefix_vs[request] + (int64_t(kv) * own_plan[4] + own_plan[3]) * D;
const device bfloat *since_k = live_k + (int64_t(kv) * own_plan[6] + own_plan[5]) * D;
const device bfloat *since_v = live_v + (int64_t(kv) * own_plan[6] + own_plan[5]) * D;
