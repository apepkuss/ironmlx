// The products of a lane's 32 columns of a state row with a key and a query,
// each summed over the four lanes that share the row: every one of them is
// left the same two sums, the key's in x and the query's in y.
inline float2 iron_gdn_products(thread float4 (&state)[8], threadgroup const bfloat *key,
                                threadgroup const bfloat *query) {
  float4 keys = 0.0f, queries = 0.0f;
  for (int i = 0; i < 8; ++i) {
    keys = metal::fma(state[i], float4(*reinterpret_cast<const threadgroup bfloat4 *>(key + 4 * i)), keys);
    queries = metal::fma(state[i], float4(*reinterpret_cast<const threadgroup bfloat4 *>(query + 4 * i)),
                         queries);
  }
  float2 sums = float2((keys.x + keys.y) + (keys.z + keys.w),
                       (queries.x + queries.y) + (queries.z + queries.w));
  sums += simd_shuffle_xor(sums, 1);
  sums += simd_shuffle_xor(sums, 2);
  return sums;
}
