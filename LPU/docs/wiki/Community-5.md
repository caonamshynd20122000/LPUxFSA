# Community-5
*106 nodes*

## Key Nodes
- **conv.cc** (degree 22) — `sw/opt/litert-micro/conv.cc`
- **depthwise_conv.h** (degree 17) — `sw/opt/litert-micro/depthwise_conv.h`
- **utils.h** (degree 13) — `sw/utils/utils.h`
- **conv_test.py** (degree 12) — `sw/opt/litert-micro/test/conv_test.py`
- **max_pool_test.cc** (degree 9) — `sw/opt/litert-micro/test/max_pool_test.cc`
- **fully_connected.cc** (degree 8) — `sw/opt/litert-micro/fully_connected.cc`
- **pooling.cc** (degree 8) — `sw/opt/litert-micro/pooling.cc`
- **logistic.h** (degree 8) — `sw/opt/litert-micro/logistic.h`
- **rvv_opt.h** (degree 6) — `sw/opt/rvv_opt.h`
- **ConvPerChannel()** (degree 6) — `sw/opt/litert-micro/conv.cc`
- **logistic_test.cc** (degree 6) — `tests/cocotb/tutorial/tfmicro/logistic_test.cc`
- **pooling_test.cc** (degree 6) — `tests/cocotb/tutorial/tfmicro/pooling_test.cc`
- **conv2d_test.cc** (degree 6) — `tests/cocotb/tutorial/tfmicro/conv2d_test.cc`
- **fully_connected_test.cc** (degree 6) — `tests/cocotb/tutorial/tfmicro/fully_connected_test.cc`
- **run_full_mobilenet_v1.cc** (degree 6) — `tests/npusim_examples/run_full_mobilenet_v1.cc`

## Connections from top node: conv.cc
- `imports` [EXTRACTED] → **rvv_opt.h** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `imports` [EXTRACTED] → **accumulator_util.h** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `imports` [EXTRACTED] → **memory_util.h** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `imports` [EXTRACTED] → **conv.cc** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `contains` [EXTRACTED] → **litert_micro()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.h`
- `contains` [EXTRACTED] → **PadInput()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `contains` [EXTRACTED] → **Conv2D_4x4()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `contains` [EXTRACTED] → **Conv_4_4_16_StrideN()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `contains` [EXTRACTED] → **Conv_4_4_48_Stride1()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
- `contains` [EXTRACTED] → **Conv_4_4_16()** ([[Community-5]]) @ `sw/opt/litert-micro/conv.cc`
