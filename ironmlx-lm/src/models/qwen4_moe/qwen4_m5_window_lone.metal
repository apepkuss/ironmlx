// The histories of the one request whose window this is.
const int base = offset[0], frozen = prefix_k_shape[2];
const int frozen_step_k = prefix_k_strides[2], frozen_step_v = prefix_v_strides[2];
const int since_step_k = tail_k_strides[2], since_step_v = tail_v_strides[2];
const device bfloat *frozen_k = prefix_k + kv * prefix_k_strides[1];
const device bfloat *frozen_v = prefix_v + kv * prefix_v_strides[1];
const device bfloat *since_k = tail_k + kv * tail_k_strides[1];
const device bfloat *since_v = tail_v + kv * tail_v_strides[1];
