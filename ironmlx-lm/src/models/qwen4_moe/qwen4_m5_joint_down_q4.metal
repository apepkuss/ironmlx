  uint k = lane * 16;
  uint off = (row + slot) * 512 + k;
  auto code = *reinterpret_cast<const device ushort4 *>(sw + off / 8);
  float dot = 0, sum = 0;
  for (uint j = 0; j < 4; ++j) {
    float4 v = float4(*reinterpret_cast<const device bfloat4 *>(shared + token * 512 + k + j * 4));
    sum += v.x + v.y + v.z + v.w;
    uint c = code[j];
    dot += v.x * (c & 15) + (v.y / 16.f) * (c & 240)
         + (v.z / 256.f) * (c & 3840) + (v.w / 4096.f) * (c & 61440);
  }
  value = float(ss[off / 64]) * dot + sum * float(sb[off / 64]);
