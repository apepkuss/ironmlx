window.IRONMLX_BENCHMARKS = window.IRONMLX_BENCHMARKS || {};
window.IRONMLX_BENCHMARKS["qwen4-moe-b1-context"] = {
 "id": "qwen4-moe-b1-context",
 "mode": "scaling",
 "x_scale": "even",
 "panels": [
  "decode_tps",
  "ttft_s",
  "e2e_s",
  "memory_gib"
 ],
 "y_log": [
  "ttft_s",
  "e2e_s"
 ],
 "variants": [
  "greedy",
  "sample"
 ],
 "run_utc": [
  "2026-12-13T15:57:10Z",
  "2026-12-13T22:48:39Z"
 ],
 "conditions": "Qwen4-35B-A3B-oQ4e-mtp b2ba2a33, one request at a time, MTP on both, thinking off, max_tokens 256, no cross-request prefix cache; 3 rounds; IronMLX binary sha256 e635c81a7a696f75ca1d32065eb40f3968455d703ce54958e535d11ff7aae959",
 "source": {
  "suite": "qwen4-omlx086rc2-b1",
  "analysis_sha256": "c65b556baad2da617dc3a89769e2eb504135bfa9894a19443443c71e4a3eced2"
 },
 "models": [
  {
   "key": "ironmlx-greedy",
   "app": "ironmlx",
   "name": "IronMLX dev (5b7254984)",
   "series": 0,
   "variant": "greedy",
   "labels": true,
   "points": [
    {
     "prompt_tokens": 62.5,
     "length": "62",
     "rounds": 3,
     "ttft_s": {
      "median": 0.089,
      "range": [
       0.088,
       0.093
      ],
      "rounds": [
       0.089,
       0.088,
       0.093
      ]
     },
     "decode_tps": {
      "median": 206.45,
      "range": [
       204.175,
       206.725
      ],
      "rounds": [
       206.725,
       206.45,
       204.175
      ]
     },
     "e2e_s": {
      "median": 1.384,
      "range": [
       1.356,
       1.389
      ],
      "rounds": [
       1.356,
       1.389,
       1.384
      ]
     },
     "memory_gib": {
      "median": 34.253112971782684,
      "range": [
       34.25218164920807,
       34.28012132644653
      ],
      "rounds": [
       34.28012132644653,
       34.253112971782684,
       34.25218164920807
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.086,
       "range": [
        0.0854,
        0.0879
       ]
      },
      "decode_tps": {
       "median": 197.39,
       "range": [
        197.21,
        197.82
       ]
      },
      "e2e_s": {
       "median": 1.3728,
       "range": [
        1.3704,
        1.3728
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 4023.0,
     "length": "4K",
     "rounds": 3,
     "ttft_s": {
      "median": 0.869,
      "range": [
       0.868,
       0.87
      ],
      "rounds": [
       0.868,
       0.869,
       0.87
      ]
     },
     "decode_tps": {
      "median": 179.9,
      "range": [
       179.47,
       180.09
      ],
      "rounds": [
       180.09,
       179.9,
       179.47
      ]
     },
     "e2e_s": {
      "median": 2.325,
      "range": [
       2.323,
       2.33
      ],
      "rounds": [
       2.33,
       2.325,
       2.323
      ]
     },
     "memory_gib": {
      "median": 36.57955676317215,
      "range": [
       36.50784492492676,
       36.58328205347061
      ],
      "rounds": [
       36.57955676317215,
       36.58328205347061,
       36.50784492492676
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.868,
       "range": [
        0.8678,
        0.8692
       ]
      },
      "decode_tps": {
       "median": 184.72,
       "range": [
        184.39,
        184.81
       ]
      },
      "e2e_s": {
       "median": 2.2485,
       "range": [
        2.2484,
        2.2522
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 30743.0,
     "length": "30K",
     "rounds": 3,
     "ttft_s": {
      "median": 7.318,
      "range": [
       7.316,
       7.376
      ],
      "rounds": [
       7.318,
       7.316,
       7.376
      ]
     },
     "decode_tps": {
      "median": 176.87,
      "range": [
       176.715,
       177.095
      ],
      "rounds": [
       177.095,
       176.715,
       176.87
      ]
     },
     "e2e_s": {
      "median": 8.813,
      "range": [
       8.809,
       8.822
      ],
      "rounds": [
       8.809,
       8.813,
       8.822
      ]
     },
     "memory_gib": {
      "median": 37.183985114097595,
      "range": [
       37.15604543685913,
       37.25476562976837
      ],
      "rounds": [
       37.15604543685913,
       37.183985114097595,
       37.25476562976837
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 7.3675,
       "range": [
        7.3422,
        7.3892
       ]
      },
      "decode_tps": {
       "median": 168.65,
       "range": [
        168.57,
        169.03
       ]
      },
      "e2e_s": {
       "median": 8.9349,
       "range": [
        8.9307,
        9.0131
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 131095.0,
     "length": "128K",
     "rounds": 3,
     "ttft_s": {
      "median": 35.287,
      "range": [
       33.968,
       35.699
      ],
      "rounds": [
       33.968,
       35.699,
       35.287
      ]
     },
     "decode_tps": {
      "median": 151.055,
      "range": [
       149.395,
       151.38
      ],
      "rounds": [
       151.38,
       149.395,
       151.055
      ]
     },
     "e2e_s": {
      "median": 37.142,
      "range": [
       35.856,
       37.455
      ],
      "rounds": [
       35.856,
       37.455,
       37.142
      ]
     },
     "memory_gib": {
      "median": 39.93231803178787,
      "range": [
       39.85036164522171,
       39.93231803178787
      ],
      "rounds": [
       39.93231803178787,
       39.85036164522171,
       39.93231803178787
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 35.2842,
       "range": [
        33.9488,
        35.6948
       ]
      },
      "decode_tps": {
       "median": 144.9,
       "range": [
        144.24,
        145.44
       ]
      },
      "e2e_s": {
       "median": 37.0173,
       "range": [
        35.7412,
        37.3239
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 261655.0,
     "length": "256K",
     "rounds": 3,
     "ttft_s": {
      "median": 72.515,
      "range": [
       71.789,
       72.708
      ],
      "rounds": [
       72.708,
       72.515,
       71.789
      ]
     },
     "decode_tps": {
      "median": 141.565,
      "range": [
       141.38,
       142.225
      ],
      "rounds": [
       141.38,
       142.225,
       141.565
      ]
     },
     "e2e_s": {
      "median": 74.447,
      "range": [
       73.712,
       74.628
      ],
      "rounds": [
       74.628,
       74.447,
       73.712
      ]
     },
     "memory_gib": {
      "median": 43.37076097726822,
      "range": [
       43.30463707447052,
       43.37448626756668
      ],
      "rounds": [
       43.37448626756668,
       43.37076097726822,
       43.30463707447052
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 72.5774,
       "range": [
        71.8632,
        72.7625
       ]
      },
      "decode_tps": {
       "median": 139.79,
       "range": [
        138.3,
        140.05
       ]
      },
      "e2e_s": {
       "median": 74.598,
       "range": [
        73.7401,
        74.7784
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 1047575,
     "length": "1M",
     "rounds": 3,
     "ttft_s": {
      "median": 397.867,
      "range": [
       397.328,
       400.507
      ],
      "rounds": [
       397.867,
       400.507,
       397.328
      ]
     },
     "decode_tps": {
      "median": 114.91,
      "range": [
       114.79,
       114.98
      ],
      "rounds": [
       114.79,
       114.91,
       114.98
      ]
     },
     "e2e_s": {
      "median": 400.089,
      "range": [
       399.546,
       402.727
      ],
      "rounds": [
       400.089,
       402.727,
       399.546
      ]
     },
     "memory_gib": {
      "median": 65.92925637960434,
      "range": [
       65.33600389957428,
       66.20585918426514
      ],
      "rounds": [
       65.92925637960434,
       65.33600389957428,
       66.20585918426514
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 396.8441,
       "range": [
        396.00025000000005,
        399.07685000000004
       ]
      },
      "decode_tps": {
       "median": 116.035,
       "range": [
        115.98,
        116.235
       ]
      },
      "e2e_s": {
       "median": 399.043,
       "range": [
        398.19444999999996,
        401.27475000000004
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    }
   ]
  },
  {
   "key": "ironmlx-sample",
   "app": "ironmlx",
   "name": "IronMLX dev (5b7254984)",
   "series": 0,
   "variant": "sample",
   "labels": false,
   "points": [
    {
     "prompt_tokens": 62.5,
     "length": "62",
     "rounds": 3,
     "ttft_s": {
      "median": 0.092,
      "range": [
       0.088,
       0.094
      ],
      "rounds": [
       0.092,
       0.094,
       0.088
      ]
     },
     "decode_tps": {
      "median": 194.75,
      "range": [
       190.235,
       195.19
      ],
      "rounds": [
       195.19,
       190.235,
       194.75
      ]
     },
     "e2e_s": {
      "median": 1.424,
      "range": [
       1.42,
       1.44
      ],
      "rounds": [
       1.424,
       1.44,
       1.42
      ]
     },
     "memory_gib": {
      "median": 34.360215067863464,
      "range": [
       34.35928374528885,
       34.363940358161926
      ],
      "rounds": [
       34.360215067863464,
       34.363940358161926,
       34.35928374528885
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.0909,
       "range": [
        0.0858,
        0.0912
       ]
      },
      "decode_tps": {
       "median": 193.9,
       "range": [
        193.7,
        194.03
       ]
      },
      "e2e_s": {
       "median": 1.4313,
       "range": [
        1.4292,
        1.4399
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 4023.0,
     "length": "4K",
     "rounds": 3,
     "ttft_s": {
      "median": 0.869,
      "range": [
       0.868,
       0.87
      ],
      "rounds": [
       0.868,
       0.869,
       0.87
      ]
     },
     "decode_tps": {
      "median": 177.14,
      "range": [
       171.945,
       177.465
      ],
      "rounds": [
       177.465,
       171.945,
       177.14
      ]
     },
     "e2e_s": {
      "median": 2.31,
      "range": [
       2.307,
       2.442
      ],
      "rounds": [
       2.307,
       2.442,
       2.31
      ]
     },
     "memory_gib": {
      "median": 36.640092730522156,
      "range": [
       36.617740988731384,
       36.64102405309677
      ],
      "rounds": [
       36.640092730522156,
       36.617740988731384,
       36.64102405309677
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.8676,
       "range": [
        0.8673,
        0.8708
       ]
      },
      "decode_tps": {
       "median": 172.57,
       "range": [
        172.19,
        172.79
       ]
      },
      "e2e_s": {
       "median": 2.3468,
       "range": [
        2.3432,
        2.3486
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 30743.0,
     "length": "30K",
     "rounds": 3,
     "ttft_s": {
      "median": 7.319,
      "range": [
       7.317,
       7.337
      ],
      "rounds": [
       7.317,
       7.337,
       7.319
      ]
     },
     "decode_tps": {
      "median": 167.93,
      "range": [
       163.72,
       168.095
      ],
      "rounds": [
       168.095,
       163.72,
       167.93
      ]
     },
     "e2e_s": {
      "median": 8.913,
      "range": [
       8.893,
       8.922
      ],
      "rounds": [
       8.913,
       8.922,
       8.893
      ]
     },
     "memory_gib": {
      "median": 37.2566282749176,
      "range": [
       37.25569695234299,
       37.268735468387604
      ],
      "rounds": [
       37.2566282749176,
       37.25569695234299,
       37.268735468387604
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 7.3808,
       "range": [
        7.3724,
        7.4043
       ]
      },
      "decode_tps": {
       "median": 161.92,
       "range": [
        161.85,
        162.17
       ]
      },
      "e2e_s": {
       "median": 8.9533,
       "range": [
        8.9474,
        9.0186
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 131095.0,
     "length": "128K",
     "rounds": 3,
     "ttft_s": {
      "median": 35.279,
      "range": [
       34.489,
       35.301
      ],
      "rounds": [
       34.489,
       35.301,
       35.279
      ]
     },
     "decode_tps": {
      "median": 139.98,
      "range": [
       139.86,
       140.515
      ],
      "rounds": [
       140.515,
       139.86,
       139.98
      ]
     },
     "e2e_s": {
      "median": 37.096,
      "range": [
       36.407,
       37.125
      ],
      "rounds": [
       36.407,
       37.096,
       37.125
      ]
     },
     "memory_gib": {
      "median": 39.94163125753403,
      "range": [
       39.9099662899971,
       39.94256258010864
      ],
      "rounds": [
       39.9099662899971,
       39.94256258010864,
       39.94163125753403
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 35.2249,
       "range": [
        34.4591,
        35.2729
       ]
      },
      "decode_tps": {
       "median": 132.72,
       "range": [
        132.71,
        133.03
       ]
      },
      "e2e_s": {
       "median": 37.0167,
       "range": [
        36.3794,
        37.0995
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 261655.0,
     "length": "256K",
     "rounds": 3,
     "ttft_s": {
      "median": 71.782,
      "range": [
       71.295,
       72.86
      ],
      "rounds": [
       71.782,
       72.86,
       71.295
      ]
     },
     "decode_tps": {
      "median": 134.585,
      "range": [
       130.135,
       135.055
      ],
      "rounds": [
       134.585,
       130.135,
       135.055
      ]
     },
     "e2e_s": {
      "median": 73.783,
      "range": [
       73.413,
       74.986
      ],
      "rounds": [
       73.783,
       74.986,
       73.413
      ]
     },
     "memory_gib": {
      "median": 43.322332203388214,
      "range": [
       43.16680133342743,
       43.38286817073822
      ],
      "rounds": [
       43.38286817073822,
       43.16680133342743,
       43.322332203388214
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 71.9322,
       "range": [
        71.3545,
        72.8696
       ]
      },
      "decode_tps": {
       "median": 128.78,
       "range": [
        128.72,
        129.29
       ]
      },
      "e2e_s": {
       "median": 73.9115,
       "range": [
        73.6181,
        75.1417
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 1047575,
     "length": "1M",
     "rounds": 3,
     "ttft_s": {
      "median": 399.02,
      "range": [
       396.953,
       400.706
      ],
      "rounds": [
       400.706,
       399.02,
       396.953
      ]
     },
     "decode_tps": {
      "median": 110.56,
      "range": [
       100.0,
       110.91
      ],
      "rounds": [
       110.91,
       100.0,
       110.56
      ]
     },
     "e2e_s": {
      "median": 401.286,
      "range": [
       399.218,
       402.973
      ],
      "rounds": [
       402.973,
       401.286,
       399.218
      ]
     },
     "memory_gib": {
      "median": 65.23821502923965,
      "range": [
       65.23169577121735,
       65.30620157718658
      ],
      "rounds": [
       65.23821502923965,
       65.23169577121735,
       65.30620157718658
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 397.5263,
       "range": [
        396.17695000000003,
        398.89045
       ]
      },
      "decode_tps": {
       "median": 106.285,
       "range": [
        106.25,
        106.37
       ]
      },
      "e2e_s": {
       "median": 399.9347,
       "range": [
        398.58475,
        401.29555
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    }
   ]
  },
  {
   "key": "omlx-greedy",
   "app": "omlx",
   "name": "oMLX 0.8.6rc2",
   "series": 1,
   "variant": "greedy",
   "labels": true,
   "points": [
    {
     "prompt_tokens": 62.5,
     "length": "62",
     "rounds": 3,
     "ttft_s": {
      "median": 0.108,
      "range": [
       0.104,
       0.109
      ],
      "rounds": [
       0.109,
       0.108,
       0.104
      ]
     },
     "decode_tps": {
      "median": 187.305,
      "range": [
       186.48,
       188.105
      ],
      "rounds": [
       186.48,
       188.105,
       187.305
      ]
     },
     "e2e_s": {
      "median": 1.482,
      "range": [
       1.452,
       1.546
      ],
      "rounds": [
       1.546,
       1.452,
       1.482
      ]
     },
     "memory_gib": {
      "median": 34.302473068237305,
      "range": [
       34.26801413297653,
       34.31551158428192
      ],
      "rounds": [
       34.31551158428192,
       34.302473068237305,
       34.26801413297653
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.0873,
       "range": [
        0.0856,
        0.0901
       ]
      },
      "decode_tps": {
       "median": 198.13,
       "range": [
        197.33,
        199.01
       ]
      },
      "e2e_s": {
       "median": 1.3931,
       "range": [
        1.3839,
        1.5424
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 4023.0,
     "length": "4K",
     "rounds": 3,
     "ttft_s": {
      "median": 0.675,
      "range": [
       0.674,
       0.68
      ],
      "rounds": [
       0.68,
       0.675,
       0.674
      ]
     },
     "decode_tps": {
      "median": 163.675,
      "range": [
       157.98,
       164.455
      ],
      "rounds": [
       157.98,
       164.455,
       163.675
      ]
     },
     "e2e_s": {
      "median": 2.237,
      "range": [
       2.231,
       2.293
      ],
      "rounds": [
       2.293,
       2.231,
       2.237
      ]
     },
     "memory_gib": {
      "median": 35.91272979974747,
      "range": [
       35.771168768405914,
       35.91552376747131
      ],
      "rounds": [
       35.771168768405914,
       35.91552376747131,
       35.91272979974747
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.6742,
       "range": [
        0.6742,
        0.6794
       ]
      },
      "decode_tps": {
       "median": 171.71,
       "range": [
        161.63,
        173.51
       ]
      },
      "e2e_s": {
       "median": 2.1601,
       "range": [
        2.147,
        2.2597
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 30743.0,
     "length": "30K",
     "rounds": 3,
     "ttft_s": {
      "median": 5.848,
      "range": [
       5.83,
       5.968
      ],
      "rounds": [
       5.968,
       5.848,
       5.83
      ]
     },
     "decode_tps": {
      "median": 160.93,
      "range": [
       159.705,
       162.06
      ],
      "rounds": [
       159.705,
       162.06,
       160.93
      ]
     },
     "e2e_s": {
      "median": 7.472,
      "range": [
       7.424,
       7.604
      ],
      "rounds": [
       7.604,
       7.472,
       7.424
      ]
     },
     "memory_gib": {
      "median": 37.62636333703995,
      "range": [
       37.622638046741486,
       37.62822598218918
      ],
      "rounds": [
       37.622638046741486,
       37.62822598218918,
       37.62636333703995
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 5.8653,
       "range": [
        5.8473,
        5.9596
       ]
      },
      "decode_tps": {
       "median": 159.86,
       "range": [
        159.54,
        162.18
       ]
      },
      "e2e_s": {
       "median": 7.5382,
       "range": [
        7.4637,
        7.6335
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 131095.0,
     "length": "128K",
     "rounds": 3,
     "ttft_s": {
      "median": 27.106,
      "range": [
       25.536,
       27.883
      ],
      "rounds": [
       25.536,
       27.883,
       27.106
      ]
     },
     "decode_tps": {
      "median": 127.155,
      "range": [
       127.035,
       127.625
      ],
      "rounds": [
       127.625,
       127.155,
       127.035
      ]
     },
     "e2e_s": {
      "median": 29.254,
      "range": [
       27.74,
       29.896
      ],
      "rounds": [
       27.74,
       29.896,
       29.254
      ]
     },
     "memory_gib": {
      "median": 41.048042476177216,
      "range": [
       41.046179831027985,
       41.05083644390106
      ],
      "rounds": [
       41.046179831027985,
       41.05083644390106,
       41.048042476177216
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 27.0823,
       "range": [
        25.529,
        27.8717
       ]
      },
      "decode_tps": {
       "median": 125.21,
       "range": [
        124.9,
        126.37
       ]
      },
      "e2e_s": {
       "median": 29.172,
       "range": [
        27.7372,
        29.9094
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      1,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 261655.0,
     "length": "256K",
     "rounds": 3,
     "ttft_s": {
      "median": 58.053,
      "range": [
       57.184,
       58.166
      ],
      "rounds": [
       58.166,
       58.053,
       57.184
      ]
     },
     "decode_tps": {
      "median": 109.48,
      "range": [
       105.005,
       110.34
      ],
      "rounds": [
       109.48,
       105.005,
       110.34
      ]
     },
     "e2e_s": {
      "median": 60.383,
      "range": [
       59.458,
       60.436
      ],
      "rounds": [
       60.436,
       60.383,
       59.458
      ]
     },
     "memory_gib": {
      "median": 45.27997225522995,
      "range": [
       45.2771782875061,
       45.27997225522995
      ],
      "rounds": [
       45.2771782875061,
       45.27997225522995,
       45.27997225522995
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 58.3893,
       "range": [
        57.2402,
        58.439
       ]
      },
      "decode_tps": {
       "median": 106.25,
       "range": [
        106.12,
        106.91
       ]
      },
      "e2e_s": {
       "median": 60.7774,
       "range": [
        59.516,
        60.8411
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 1,
      "code-3": 1,
      "knowledge-1": 1,
      "knowledge-2": 1,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 1047575,
     "length": "1M",
     "rounds": 3,
     "ttft_s": {
      "median": 324.545,
      "range": [
       324.441,
       324.602
      ],
      "rounds": [
       324.545,
       324.602,
       324.441
      ]
     },
     "decode_tps": {
      "median": 57.12,
      "range": [
       55.14,
       59.11
      ],
      "rounds": [
       57.12,
       59.11,
       55.14
      ]
     },
     "e2e_s": {
      "median": 329.015,
      "range": [
       328.796,
       329.071
      ],
      "rounds": [
       329.015,
       328.796,
       329.071
      ]
     },
     "memory_gib": {
      "median": 67.40447133779526,
      "range": [
       67.35045462846756,
       67.41005927324295
      ],
      "rounds": [
       67.40447133779526,
       67.41005927324295,
       67.35045462846756
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 323.2042,
       "range": [
        322.71945,
        323.25
       ]
      },
      "decode_tps": {
       "median": 58.65,
       "range": [
        58.455,
        60.0
       ]
      },
      "e2e_s": {
       "median": 327.4603,
       "range": [
        327.10130000000004,
        327.6062
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 3,
      "code-2": 3,
      "code-3": 3
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    }
   ]
  },
  {
   "key": "omlx-sample",
   "app": "omlx",
   "name": "oMLX 0.8.6rc2",
   "series": 1,
   "variant": "sample",
   "labels": false,
   "points": [
    {
     "prompt_tokens": 62.5,
     "length": "62",
     "rounds": 3,
     "ttft_s": {
      "median": 0.105,
      "range": [
       0.095,
       0.111
      ],
      "rounds": [
       0.111,
       0.095,
       0.105
      ]
     },
     "decode_tps": {
      "median": 176.655,
      "range": [
       169.315,
       184.685
      ],
      "rounds": [
       169.315,
       184.685,
       176.655
      ]
     },
     "e2e_s": {
      "median": 1.549,
      "range": [
       1.548,
       1.598
      ],
      "rounds": [
       1.598,
       1.549,
       1.548
      ]
     },
     "memory_gib": {
      "median": 34.33600068092346,
      "range": [
       34.332275390625,
       34.351833164691925
      ],
      "rounds": [
       34.332275390625,
       34.33600068092346,
       34.351833164691925
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.093,
       "range": [
        0.0869,
        0.0933
       ]
      },
      "decode_tps": {
       "median": 180.61,
       "range": [
        172.55,
        195.32
       ]
      },
      "e2e_s": {
       "median": 1.4952,
       "range": [
        1.3892,
        1.5654
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 2,
      "code-2": 3,
      "code-3": 3,
      "knowledge-1": 3,
      "knowledge-2": 3,
      "knowledge-3": 2
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 4023.0,
     "length": "4K",
     "rounds": 3,
     "ttft_s": {
      "median": 0.677,
      "range": [
       0.675,
       0.677
      ],
      "rounds": [
       0.675,
       0.677,
       0.677
      ]
     },
     "decode_tps": {
      "median": 160.73,
      "range": [
       159.335,
       181.415
      ],
      "rounds": [
       160.73,
       181.415,
       159.335
      ]
     },
     "e2e_s": {
      "median": 2.264,
      "range": [
       2.082,
       2.278
      ],
      "rounds": [
       2.264,
       2.082,
       2.278
      ]
     },
     "memory_gib": {
      "median": 35.907141864299774,
      "range": [
       35.90341657400131,
       35.919249057769775
      ],
      "rounds": [
       35.919249057769775,
       35.907141864299774,
       35.90341657400131
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 0.6746,
       "range": [
        0.6743,
        0.6762
       ]
      },
      "decode_tps": {
       "median": 170.47,
       "range": [
        165.99,
        176.89
       ]
      },
      "e2e_s": {
       "median": 2.1691,
       "range": [
        2.1171,
        2.2164
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 3,
      "code-3": 2,
      "knowledge-1": 3,
      "knowledge-2": 3,
      "knowledge-3": 3
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 30743.0,
     "length": "30K",
     "rounds": 3,
     "ttft_s": {
      "median": 5.856,
      "range": [
       5.742,
       5.861
      ],
      "rounds": [
       5.856,
       5.742,
       5.861
      ]
     },
     "decode_tps": {
      "median": 169.625,
      "range": [
       167.475,
       172.075
      ],
      "rounds": [
       167.475,
       172.075,
       169.625
      ]
     },
     "e2e_s": {
      "median": 7.393,
      "range": [
       7.278,
       7.409
      ],
      "rounds": [
       7.393,
       7.278,
       7.409
      ]
     },
     "memory_gib": {
      "median": 37.63381391763687,
      "range": [
       37.629157304763794,
       37.63381391763687
      ],
      "rounds": [
       37.63381391763687,
       37.629157304763794,
       37.63381391763687
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 5.8302,
       "range": [
        5.8298,
        5.8657
       ]
      },
      "decode_tps": {
       "median": 174.65,
       "range": [
        168.43,
        177.03
       ]
      },
      "e2e_s": {
       "median": 7.3523,
       "range": [
        7.3122,
        7.4218
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 3,
      "code-2": 3,
      "code-3": 3,
      "knowledge-1": 3,
      "knowledge-2": 1,
      "knowledge-3": 3
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      0,
      0,
      0
     ]
    },
    {
     "prompt_tokens": 131095.0,
     "length": "128K",
     "rounds": 3,
     "ttft_s": {
      "median": 27.301,
      "range": [
       27.088,
       27.41
      ],
      "rounds": [
       27.088,
       27.41,
       27.301
      ]
     },
     "decode_tps": {
      "median": 122.49,
      "range": [
       121.38,
       122.85
      ],
      "rounds": [
       122.49,
       121.38,
       122.85
      ]
     },
     "e2e_s": {
      "median": 29.515,
      "range": [
       29.3,
       29.607
      ],
      "rounds": [
       29.3,
       29.607,
       29.515
      ]
     },
     "memory_gib": {
      "median": 41.05549305677414,
      "range": [
       41.04990512132645,
       41.056424379348755
      ],
      "rounds": [
       41.05549305677414,
       41.04990512132645,
       41.056424379348755
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 27.2657,
       "range": [
        27.0463,
        27.3502
       ]
      },
      "decode_tps": {
       "median": 119.63,
       "range": [
        118.42,
        119.68
       ]
      },
      "e2e_s": {
       "median": 29.4673,
       "range": [
        29.284,
        29.6016
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 3,
      "code-3": 1,
      "knowledge-1": 2,
      "knowledge-2": 2,
      "knowledge-3": 1
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 261655.0,
     "length": "256K",
     "rounds": 3,
     "ttft_s": {
      "median": 58.019,
      "range": [
       57.293,
       58.876
      ],
      "rounds": [
       58.019,
       58.876,
       57.293
      ]
     },
     "decode_tps": {
      "median": 110.845,
      "range": [
       106.415,
       114.655
      ],
      "rounds": [
       106.415,
       114.655,
       110.845
      ]
     },
     "e2e_s": {
      "median": 60.176,
      "range": [
       59.662,
       61.044
      ],
      "rounds": [
       60.176,
       61.044,
       59.662
      ]
     },
     "memory_gib": {
      "median": 45.279040932655334,
      "range": [
       45.27810961008072,
       45.27997225522995
      ],
      "rounds": [
       45.279040932655334,
       45.27810961008072,
       45.27997225522995
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 58.2174,
       "range": [
        57.4211,
        58.8892
       ]
      },
      "decode_tps": {
       "median": 112.89,
       "range": [
        112.88,
        116.92
       ]
      },
      "e2e_s": {
       "median": 60.4787,
       "range": [
        59.977,
        61.1502
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 1,
      "code-2": 3,
      "code-3": 3,
      "knowledge-1": 2,
      "knowledge-2": 2,
      "knowledge-3": 2
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    },
    {
     "prompt_tokens": 1047575,
     "length": "1M",
     "rounds": 3,
     "ttft_s": {
      "median": 323.781,
      "range": [
       323.043,
       325.215
      ],
      "rounds": [
       325.215,
       323.043,
       323.781
      ]
     },
     "decode_tps": {
      "median": 56.24,
      "range": [
       55.74,
       61.9
      ],
      "rounds": [
       56.24,
       55.74,
       61.9
      ]
     },
     "e2e_s": {
      "median": 327.918,
      "range": [
       327.906,
       329.754
      ],
      "rounds": [
       329.754,
       327.918,
       327.906
      ]
     },
     "memory_gib": {
      "median": 67.42775440216064,
      "range": [
       67.42030382156372,
       67.46966391801834
      ],
      "rounds": [
       67.46966391801834,
       67.42775440216064,
       67.42030382156372
      ]
     },
     "steady": {
      "ttft_s": {
       "median": 322.2967,
       "range": [
        321.9597,
        323.26495
       ]
      },
      "decode_tps": {
       "median": 58.51,
       "range": [
        58.245000000000005,
        62.55
       ]
      },
      "e2e_s": {
       "median": 326.3881,
       "range": [
        326.37919999999997,
        327.63520000000005
       ]
      }
     },
     "distinct_outputs": {
      "code-1": 3,
      "code-2": 3,
      "code-3": 3
     },
     "output_tokens": [
      256
     ],
     "thermal_max": [
      2,
      2,
      2
     ]
    }
   ]
  }
 ]
};
