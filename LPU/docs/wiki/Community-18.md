# Community-18
*42 nodes*

## Key Nodes
- **weight_loader.h** (degree 18) — `sw/systolic/weight_loader.h`
- **gpt2_linear_wl.c** (degree 12) — `sw/systolic/gpt2_linear_wl.c`
- **gpt2_linear_dma.c** (degree 12) — `sw/systolic/gpt2_linear_dma.c`
- **wl__fill_weight_sram()** (degree 6) — `sw/systolic/weight_loader.h`
- **systolic_wl_fc()** (degree 6) — `sw/systolic/weight_loader.h`
- **run_test()** (degree 5) — `sw/systolic/gpt2_linear_wl.c`
- **run_test()** (degree 5) — `sw/systolic/gpt2_linear_dma.c`
- **weight_tile_wait()** (degree 4) — `sw/systolic/weight_loader.h`
- **wl__dma_fire()** (degree 4) — `sw/systolic/weight_loader.h`
- **wl__dma_load_inputs_systolic()** (degree 4) — `sw/systolic/weight_loader.h`
- **wl__dma_read_results_systolic()** (degree 4) — `sw/systolic/weight_loader.h`
- **weight_loader_test.c** (degree 4) — `sw/systolic/weight_loader_test.c`
- **wl__copy_words()** (degree 3) — `sw/systolic/weight_loader.h`
- **weight_tile_prefetch()** (degree 3) — `sw/systolic/weight_loader.h`
- **main()** (degree 3) — `sw/systolic/weight_loader_test.c`

## Connections from top node: weight_loader.h
- `imports` [EXTRACTED] → **systolic_driver.h** ([[Community-13]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **wl__copy_words()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **weight_loader_init()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **weight_loader_enable_irq()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **weight_tile_prefetch()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **weight_tile_wait()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **wl_pack_tiled()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **wl__pack_input()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **wl__accumulate()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
- `contains` [EXTRACTED] → **wl__dma_fire()** ([[Community-18]]) @ `sw/systolic/weight_loader.h`
