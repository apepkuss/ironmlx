  for (uint k = lane * 8; k < 512; k += 256) {
    auto ax = *reinterpret_cast<const device vec<bfloat, 8> *>(shared + token * 512 + k);
    uint off = (row + slot) * 512 + k;
    auto code = *reinterpret_cast<const device vec<uchar, 8> *>(
        reinterpret_cast<const device uchar *>(sw) + off);
    float dot = 0, sum = 0;
    for (uint j = 0; j < 8; ++j) {
      sum += float(ax[j]);
      dot += float(ax[j]) * float(code[j]);
    }
    value += float(ss[off / 128]) * dot + sum * float(sb[off / 128]);
  }
