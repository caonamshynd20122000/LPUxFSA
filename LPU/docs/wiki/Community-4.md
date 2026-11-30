# Community-4
*108 nodes*

## Key Nodes
- **LCD_Driver.h** (degree 23) — `third_party/waveshare_display/LCD_Driver.h`
- **uart.c** (degree 19) — `fpga/sw/uart.c`
- **gpio.c** (degree 17) — `fpga/sw/gpio.c`
- **spi.h** (degree 16) — `fpga/sw/spi.h`
- **display_renderer.h** (degree 12) — `fpga/sw/display_renderer.h`
- **spi_flash_test.cc** (degree 10) — `fpga/sw/spi_flash_test.cc`
- **dma.c** (degree 9) — `fpga/sw/dma.c`
- **i2c.h** (degree 8) — `fpga/sw/i2c.h`
- **display_hal.c** (degree 7) — `fpga/sw/display_hal.c`
- **main()** (degree 7) — `fpga/sw/spi_flash_test.cc`
- **LCD_SetWindow()** (degree 7) — `third_party/waveshare_display/LCD_Driver.cpp`
- **fonts.h** (degree 6) — `third_party/waveshare_display/fonts.h`
- **i2c_camera_test.cc** (degree 5) — `fpga/sw/i2c_camera_test.cc`
- **poll_status()** (degree 5) — `fpga/sw/spi_flash_test.cc`
- **isp_cam_test.c** (degree 4) — `fpga/sw/isp_cam_test.c`

## Connections from top node: LCD_Driver.h
- `imports` [EXTRACTED] → **display_renderer.h** ([[Community-4]]) @ `fpga/sw/display_renderer.h`
- `imports` [EXTRACTED] → **display_test.cc** ([[Community-4]]) @ `fpga/sw/display_test.cc`
- `imports` [EXTRACTED] → **LCD_Driver.h** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_Reset()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_Write_Command()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_WriteData_Byte()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_WriteData_Word()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_Init()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_SetWindow()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
- `contains` [EXTRACTED] → **LCD_SetCursor()** ([[Community-4]]) @ `third_party/waveshare_display/LCD_Driver.cpp`
