# Block the broken cocotb_tools.pytest entrypoint from crashing collection.
import sys
import types

mod = types.ModuleType("cocotb_tools.pytest")
sys.modules.setdefault("cocotb_tools.pytest", mod)
