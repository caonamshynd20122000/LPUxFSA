# Community-13
*52 nodes*

## Key Nodes
- **systolic_driver.h** (degree 22) — `sw/systolic/systolic_driver.h`
- **gpt2_linear.c** (degree 13) — `sw/systolic/gpt2_linear.c`
- **vector_kernels.h** (degree 12) — `sw/opt/vector_kernels.h`
- **mmio_write32()** (degree 10) — `sw/systolic/systolic_driver.h`
- **systolic_driver_test.c** (degree 7) — `sw/systolic/systolic_driver_test.c`
- **systolic_matmul_32x32()** (degree 7) — `sw/systolic/systolic_driver.h`
- **vk__clamp32()** (degree 5) — `sw/opt/vector_kernels.h`
- **vector_kernels_init_luts()** (degree 4) — `sw/opt/vector_kernels.h`
- **test_matmul_32x32()** (degree 4) — `sw/systolic/systolic_driver_test.c`
- **test_fc_tiled()** (degree 4) — `sw/systolic/systolic_driver_test.c`
- **run_layer()** (degree 4) — `sw/systolic/gpt2_linear.c`
- **mmio_read32()** (degree 4) — `sw/systolic/systolic_driver.h`
- **systolic_poll_done()** (degree 4) — `sw/systolic/systolic_driver.h`
- **layer_norm_int8()** (degree 3) — `sw/opt/vector_kernels.h`
- **verify_flat()** (degree 3) — `sw/systolic/systolic_driver_test.c`

## Connections from top node: systolic_driver.h
- `imports` [EXTRACTED] → **systolic_driver_test.c** ([[Community-13]]) @ `sw/systolic/systolic_driver_test.c`
- `imports` [EXTRACTED] → **weight_loader.h** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `imports` [EXTRACTED] → **gpt2_linear.c** ([[Community-13]]) @ `sw/systolic/gpt2_linear.c`
- `contains` [EXTRACTED] → **mmio_write32()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **mmio_read32()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **systolic_sw_reset()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **systolic_enable_irq()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **systolic_disable_irq()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **systolic_plic_init()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
- `contains` [EXTRACTED] → **systolic_wait_irq()** ([[Community-13]]) @ `sw/systolic/systolic_driver.h`
