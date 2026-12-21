SIM ?= icarus
TOPLEVEL_LANG = verilog
VERILOG_SOURCES = $(PWD)/../../rtl/shift_reg.sv
COCOTB_TOPLEVEL = shift_reg
COCOTB_TEST_MODULES = test_shift_reg
DEPTH ?= 4
export DEPTH
COMPILE_ARGS += -g2012 -Pshift_reg.DEPTH=$(DEPTH)
include $(shell cocotb-config --makefiles)/Makefile.sim
